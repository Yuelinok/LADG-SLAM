"""Reversible spatial paging for Gaussian maps and CPU-map frontend snapshots.

Only prepare() changes the packed render/optimizer rows. Call it at a graph
boundary, never between forward and backward. Cold chunks own their training
state; speculative CUDA copies never own it and may be discarded freely.
"""

import copy
import time
import types
from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.transform import Rotation


PARAMETERS = {
    "xyz": "_xyz",
    "f_dc": "_features_dc",
    "f_rest": "_features_rest",
    "opacity": "_opacity",
    "scaling": "_scaling",
    "rotation": "_rotation",
    "dynamic_local": "_dynamic_local_delta",
}
ROW_ATTRS = tuple(PARAMETERS.values()) + (
    "_base_rgb",
    "filter_3D",
    "xyz_gradient_accum",
    "denom",
    "max_radii2D",
    "unique_kfIDs",
    "n_obs",
    "dygs",
    "densified_once",
    "surface_merged_once",
    "dynamic_obj_ids",
    "dynamic_obj_local_xyz",
    "_chunk_point_ids",
    "_online_sky_scale",
    "_monocular_depth_seed",
)
CPU_ATTRS = {
    "unique_kfIDs",
    "n_obs",
    "dygs",
    "densified_once",
    "surface_merged_once",
    "dynamic_obj_ids",
    "dynamic_obj_local_xyz",
    "_chunk_point_ids",
    "_monocular_depth_seed",
}
DYNAMIC_KEY = (-(2**60),) * 3


def enabled(config):
    return bool(
        (config or {}).get("Training", {}).get("use_gaussian_chunk_cache", False)
    )


def _seed_cpu_tensors(value, memo, seen):
    """Seed deepcopy with CPU tensors before it can allocate CUDA clones."""
    if id(value) in memo or id(value) in seen:
        return
    seen.add(id(value))
    if torch.is_tensor(value):
        copied = value.detach().to(device="cpu", copy=True)
        if isinstance(value, torch.nn.Parameter):
            copied = torch.nn.Parameter(copied, requires_grad=value.requires_grad)
        memo[id(value)] = copied
    elif isinstance(value, dict):
        for child in value.values():
            _seed_cpu_tensors(child, memo, seen)
    elif isinstance(value, (list, tuple, set)):
        for child in value:
            _seed_cpu_tensors(child, memo, seen)
    elif isinstance(value, types.MethodType):
        _seed_cpu_tensors(value.__self__, memo, seen)
    elif hasattr(value, "__dict__") and not isinstance(
        value, (type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType)
    ):
        for child in vars(value).values():
            _seed_cpu_tensors(child, memo, seen)


def ensure_point_ids(model):
    count = len(model._xyz)
    ids = getattr(model, "_chunk_point_ids", None)
    if ids is None:
        ids = torch.empty(0, dtype=torch.int64)
    if len(ids) > count:
        raise RuntimeError("Chunk point IDs lost alignment during a topology update")
    next_id = int(getattr(model, "_chunk_next_id", 0))
    if len(ids) < count:
        added = count - len(ids)
        ids = torch.cat((ids.cpu(), torch.arange(next_id, next_id + added)))
        next_id += added
    model._chunk_point_ids = ids.cpu()
    model._chunk_next_id = next_id


@dataclass
class View:
    w2c: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    uid: int = -1

    @classmethod
    def from_camera(cls, camera):
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = camera.R.detach().cpu().numpy()
        matrix[:3, 3] = camera.T.detach().cpu().numpy().reshape(3)
        return cls(
            matrix,
            float(camera.fx),
            float(camera.fy),
            float(camera.cx),
            float(camera.cy),
            int(camera.image_width),
            int(camera.image_height),
            int(getattr(camera, "uid", -1)),
        )

    def planes(self, margin=0.1, slab=False, far=0.0):
        # Positive halfspaces, column-vector world-to-camera convention.
        planes = [[0.0, 0.0, 1.0, 0.0]]
        if not slab:
            mx, my = self.width * margin + 2.0, self.height * margin + 2.0
            planes.extend(
                [
                    [self.fx, 0.0, self.cx + mx, 0.0],
                    [-self.fx, 0.0, self.width + mx - self.cx, 0.0],
                    [0.0, self.fy, self.cy + my, 0.0],
                    [0.0, -self.fy, self.height + my - self.cy, 0.0],
                ]
            )
        if far > 0:
            planes.append([0.0, 0.0, -1.0, far])
        return np.asarray(planes) @ self.w2c


def intersect_boxes(lo, hi, planes):
    """Conservative AABB/halfspace test, including boxes crossing the near plane."""
    center, extent = (lo + hi) * 0.5, (hi - lo) * 0.5
    support = center @ planes[:, :3].T + planes[:, 3]
    support += extent @ np.abs(planes[:, :3]).T
    return (support >= 0).all(axis=1)


class MotionPredictor:
    def __init__(self):
        self.previous = None
        self.current = None

    def predict(self, camera, frames, samples=3):
        view = View.from_camera(camera)
        # Repeated tracking iterations must not turn pose refinement into velocity.
        if self.current is None or view.uid > self.current.uid:
            self.previous, self.current = self.current, view
        elif view.uid == self.current.uid:
            self.current = view
        if self.previous is None or view.uid != self.current.uid:
            return []
        delta_frames = self.current.uid - self.previous.uid
        if delta_frames <= 0 or frames <= 0:
            return []
        old = np.linalg.inv(self.previous.w2c)
        cur = np.linalg.inv(view.w2c)
        velocity = (cur[:3, 3] - old[:3, 3]) / delta_frames
        angular = Rotation.from_matrix(old[:3, :3].T @ cur[:3, :3]).as_rotvec()
        angular /= delta_frames
        result = []
        for horizon in np.linspace(float(frames) / samples, frames, samples):
            predicted = cur.copy()
            predicted[:3, 3] += velocity * horizon
            predicted[:3, :3] = (
                cur[:3, :3] @ Rotation.from_rotvec(angular * horizon).as_matrix()
            )
            result.append(
                View(
                    np.linalg.inv(predicted),
                    view.fx,
                    view.fy,
                    view.cx,
                    view.cy,
                    view.width,
                    view.height,
                    view.uid,
                )
            )
        return result


def _bytes(payload):
    return sum(
        v.numel() * v.element_size() for v in payload.values() if torch.is_tensor(v)
    )


class GaussianChunkCache:
    def __init__(self, model, config, role="backend", training=True):
        self.model, self.config, self.role, self.training = (
            model,
            config,
            role,
            training,
        )
        self.cfg = config.get("Training", {})
        self.size = float(self.cfg.get("gaussian_chunk_size_m", 8.0))
        if self.size <= 0:
            raise ValueError("gaussian_chunk_size_m must be positive")
        self.device = model._xyz.device
        self.cold = {}
        self.cold_bounds = {}
        self.bounds = {}
        self.rows = {}
        self.versions = {}
        self.last_used = {}
        self.pending = {}
        self.clock = 0
        self.row_generation = 0
        self.index_dirty = False
        self._snapshot_sorted_ids = None
        self._snapshot_order = None
        self._snapshot_indices = None
        self._snapshot_indices_generation = -1
        self.predictor = MotionPredictor()
        self.stream = None
        self._budget_info = {}
        self.stats = {
            k: 0
            for k in (
                "required",
                "miss",
                "prefetch_hit",
                "prefetch_issued",
                "prefetch_discard",
                "loaded_points",
                "evicted_points",
                "h2d_bytes",
                "d2h_bytes",
                "fastpath_calls",
                "index_refreshes",
                "budget_retries",
                "allocator_flushes",
            )
        }
        self.stats.update(
            prepare_ms=0.0,
            wait_ms=0.0,
            index_ms=0.0,
            build_ms=0.0,
            row_index_ms=0.0,
            pack_ms=0.0,
            id_sort_ms=0.0,
        )
        ensure_point_ids(model)
        model._chunk_cache = self
        self.refresh()

    def _optimizers(self):
        return [
            v
            for v in (
                getattr(self.model, "xyz_optimizer", None),
                getattr(self.model, "optimizer", None),
            )
            if v is not None
        ]

    def _schema(self):
        return {
            name: getattr(self.model, name)
            for name in ROW_ATTRS
            if torch.is_tensor(getattr(self.model, name, None))
            and getattr(self.model, name).ndim > 0
            and len(getattr(self.model, name)) == len(self.model._xyz)
        }

    def refresh(self):
        """Reindex changed resident geometry; cold boxes remain valid on CPU."""
        started = time.perf_counter()
        self.index_dirty = False
        self.stats["index_refreshes"] += 1
        ensure_point_ids(self.model)
        self.rows = {}
        self.bounds = dict(self.cold_bounds)
        if not len(self.model._xyz):
            self.stats["index_ms"] += (time.perf_counter() - started) * 1000
            return
        xyz = self.model._xyz.detach().cpu().numpy()
        scale = self.model._scaling.detach().exp().amax(dim=1).cpu().numpy()
        filt = getattr(self.model, "filter_3D", None)
        if filt is not None and filt.numel() == len(xyz):
            scale = np.hypot(scale, filt.detach().cpu().numpy().reshape(-1))
        radius = np.maximum(0.0, scale) * max(
            3.0, float(self.cfg.get("gaussian_chunk_sigma", 6.0))
        )
        radius += float(self.cfg.get("gaussian_chunk_bbox_margin_m", 0.5))
        finite = np.isfinite(xyz).all(axis=1) & np.isfinite(radius)
        cells = np.floor(np.where(np.isfinite(xyz), xyz, 0.0) / self.size).astype(
            np.int64
        )
        dynamic = ~finite
        for attr in ("dygs", "dynamic_obj_ids"):
            value = getattr(self.model, attr, None)
            if value is not None and len(value) == len(xyz):
                array = value.detach().cpu().numpy()
                dynamic |= array.astype(bool) if attr == "dygs" else array >= 0
        cells[dynamic] = DYNAMIC_KEY
        # lexsort groups integer cells without the structured-array comparisons
        # of np.unique(axis=0). Within a cell the original row order is stable.
        order = np.lexsort((cells[:, 2], cells[:, 1], cells[:, 0]))
        sorted_cells = cells[order]
        starts = np.r_[
            0, np.flatnonzero(np.any(sorted_cells[1:] != sorted_cells[:-1], axis=1)) + 1
        ]
        ends = np.r_[starts[1:], len(order)]
        keys = sorted_cells[starts]
        lows = np.minimum.reduceat(
            np.nan_to_num(xyz - radius[:, None], nan=0.0, posinf=0.0, neginf=0.0)[
                order
            ],
            starts,
            axis=0,
        )
        highs = np.maximum.reduceat(
            np.nan_to_num(xyz + radius[:, None], nan=0.0, posinf=0.0, neginf=0.0)[
                order
            ],
            starts,
            axis=0,
        )
        for key_array, start, end, low, high in zip(keys, starts, ends, lows, highs):
            key = tuple(key_array.tolist())
            self.rows[key] = torch.from_numpy(order[start:end])
            if key in self.bounds:
                low = np.minimum(low, self.bounds[key][0])
                high = np.maximum(high, self.bounds[key][1])
            self.bounds[key] = (low, high)
            self.versions[key] = self.versions.get(key, 0) + 1
        self.stats["index_ms"] += (time.perf_counter() - started) * 1000

    def _bounds(self, payload):
        xyz = payload["_xyz"].numpy()
        radius = payload["_scaling"].exp().amax(dim=1).numpy()
        if "filter_3D" in payload:
            radius = np.hypot(radius, payload["filter_3D"].numpy().reshape(-1))
        radius *= max(3.0, float(self.cfg.get("gaussian_chunk_sigma", 6.0)))
        radius += float(self.cfg.get("gaussian_chunk_bbox_margin_m", 0.5))
        low = np.nan_to_num(xyz - radius[:, None], nan=0.0, posinf=0.0, neginf=0.0)
        high = np.nan_to_num(xyz + radius[:, None], nan=0.0, posinf=0.0, neginf=0.0)
        return low.min(axis=0), high.max(axis=0)

    def _store_cold(self, key, payload):
        self.cold[key] = payload
        self.cold_bounds[key] = self._bounds(payload)
        self.versions[key] = self.versions.get(key, 0) + 1

    def prune_cold(self, mask_builder):
        """Apply permanent pruning to cold parameters AND matching row states."""
        removed = 0
        for key, payload in list(self.cold.items()):
            mask = mask_builder(payload).detach().cpu().bool()
            if len(mask) != len(payload["_xyz"]):
                raise RuntimeError("Invalid cold chunk prune mask")
            if not mask.any():
                continue
            self._discard_pending(key)
            removed += int(mask.sum())
            if mask.all():
                del self.cold[key]
                del self.cold_bounds[key]
            else:
                self._store_cold(key, {n: v[~mask] for n, v in payload.items()})
        return removed

    def query(self, views, slabs=(), neighbors=False):
        if self.index_dirty:
            self.refresh()
        keys = list(self.bounds)
        if not keys:
            return set()
        low = np.asarray([self.bounds[k][0] for k in keys])
        high = np.asarray([self.bounds[k][1] for k in keys])
        if neighbors:
            padding = self.size * max(
                0, int(self.cfg.get("gaussian_chunk_prefetch_neighbor_rings", 1))
            )
            low, high = low - padding, high + padding
        chosen = np.zeros(len(keys), dtype=bool)
        for view in views:
            view = view if isinstance(view, View) else View.from_camera(view)
            chosen |= intersect_boxes(
                low,
                high,
                view.planes(
                    margin=float(self.cfg.get("gaussian_chunk_frustum_margin", 0.1))
                ),
            )
        # Stochastic LiDAR candidates use the entire camera-z slab, including
        # off-image Gaussians. Preserve that candidate population, not just rays.
        for camera, far in slabs:
            chosen |= intersect_boxes(
                low, high, View.from_camera(camera).planes(slab=True, far=far)
            )
        result = {keys[i] for i in np.flatnonzero(chosen)}
        if DYNAMIC_KEY in self.bounds:
            result.add(DYNAMIC_KEY)
        return result

    def _capture(self, indices):
        payload = {
            name: value.detach().index_select(0, indices.to(value.device)).cpu().clone()
            for name, value in self._schema().items()
        }
        if self.training:
            for optimizer in self._optimizers():
                for group in optimizer.param_groups:
                    param = group["params"][0]
                    for name, value in optimizer.state.get(param, {}).items():
                        if torch.is_tensor(value) and value.ndim > 0 and len(value) == len(param):
                            payload["optim/" + group["name"] + "/" + name] = (
                                value.detach()
                                .index_select(0, indices.to(value.device))
                                .cpu()
                                .clone()
                            )
        return payload

    def _merge_payloads(self, payloads):
        names = set().union(*(p.keys() for p in payloads))
        result = {}
        for name in names:
            example = next(p[name] for p in payloads if name in p)
            values = [
                p[name]
                if name in p
                else torch.zeros(
                    (len(p["_xyz"]),) + example.shape[1:],
                    dtype=example.dtype,
                    device=example.device,
                )
                for p in payloads
            ]
            result[name] = torch.cat(values, dim=0)
        return result

    def _discard_pending(self, key):
        entry = self.pending.pop(key, None)
        if entry is not None:
            event, _, _ = entry
            if event is not None:
                event.synchronize()
            self.stats["prefetch_discard"] += 1

    def _replace(self, keep, incoming):
        """Rebind optimizer Parameters once, preserving scalar clocks and row state."""
        model = self.model
        if self.training:
            for optimizer in self._optimizers():
                if any(
                    p.grad is not None
                    for group in optimizer.param_groups
                    for p in group["params"]
                ):
                    raise RuntimeError(
                        "Chunk paging attempted with live Gaussian gradients"
                    )
        attrs = self._schema()
        old_count = len(model._xyz)
        count_in = len(incoming.get("_xyz", ()))
        for name, old in attrs.items():
            destination = old.device
            local_keep = keep.to(destination)
            pieces = [old.detach().index_select(0, local_keep)]
            if count_in:
                pieces.append(incoming[name].to(destination, non_blocking=True))
            value = torch.cat(pieces, dim=0)
            if name in PARAMETERS.values() and self.training:
                value = torch.nn.Parameter(value, requires_grad=old.requires_grad)
            setattr(model, name, value)
        for optimizer in self._optimizers():
            for group in optimizer.param_groups:
                old = group["params"][0]
                new = getattr(model, PARAMETERS[group["name"]])
                state = optimizer.state.pop(old, {})
                for name, value in list(state.items()):
                    if torch.is_tensor(value) and value.ndim > 0 and len(value) == len(old):
                        tail = incoming.get("optim/" + group["name"] + "/" + name)
                        if tail is None:
                            tail = torch.zeros(
                                (count_in,) + value.shape[1:],
                                dtype=value.dtype,
                                device=value.device,
                            )
                        state[name] = torch.cat(
                            (
                                value.index_select(0, keep.to(value.device)),
                                tail.to(value.device, non_blocking=True),
                            ),
                            dim=0,
                        )
                group["params"][0] = new
                if state:
                    optimizer.state[new] = state
            if hasattr(optimizer, "clear_visibility"):
                optimizer.clear_visibility()
        assert len(model._xyz) == len(keep) + count_in, (old_count, len(keep), count_in)
        self.row_generation += 1

    def _active_bytes(self):
        total = sum(
            v.numel() * v.element_size()
            for k, v in self._schema().items()
            if k not in CPU_ATTRS
        )
        for optimizer in self._optimizers():
            for state in optimizer.state.values():
                total += sum(
                    v.numel() * v.element_size()
                    for v in state.values()
                    if torch.is_tensor(v)
                )
        # Include not-yet-allocated Adam moments and gradients in admission.
        params = sum(
            getattr(self.model, n).numel() * getattr(self.model, n).element_size()
            for n in PARAMETERS.values()
        )
        if self.training:
            total = max(
                total,
                sum(
                    v.numel() * v.element_size()
                    for k, v in self._schema().items()
                    if k not in CPU_ATTRS
                )
                + 2 * params,
            )
            total += params
        return total

    def _resident_cuda_bytes(self):
        """Live device payload that paging can replace, excluding CPU metadata."""
        resident = sum(
            v.numel() * v.element_size() for v in self._schema().values() if v.is_cuda
        )
        for optimizer in self._optimizers():
            for state in optimizer.state.values():
                resident += sum(
                    v.numel() * v.element_size()
                    for v in state.values()
                    if torch.is_tensor(v) and v.is_cuda
                )
        resident += sum(
            v.numel() * v.element_size()
            for _, payload, _ in self.pending.values()
            for v in payload.values()
            if v.is_cuda
        )
        return resident

    def _budget(self):
        gib = 1024**3
        configured = float(self.cfg.get("gaussian_chunk_gpu_budget_gb", 0.0)) * gib
        if self.device.type != "cuda":
            return configured if configured > 0 else float("inf")
        free, total = torch.cuda.mem_get_info(self.device)
        stats = torch.cuda.memory_stats(self.device)
        reserved = stats.get("reserved_bytes.all.current", 0)
        allocated = stats.get("allocated_bytes.all.current", 0)
        # active_bytes also includes blocks awaiting another CUDA stream. They
        # must not be counted as immediately reusable merely because a tensor
        # was deleted. All counters here belong to THIS process/device only.
        active = max(allocated, stats.get("active_bytes.all.current", allocated))
        reusable = max(0, reserved - active)
        resident = self._resident_cuda_bytes()
        reserve = float(self.cfg.get("gaussian_chunk_render_reserve_gb", 1.5)) * gib
        # Driver free bytes exclude PyTorch's unused cache. That cache can
        # service allocations without cudaMalloc and must be counted once.
        # Repacking headroom and the renderer reserve remain unchanged.
        available = max(0.0, (free + reusable + resident - reserve) / 2.0)
        ceiling = (
            configured
            if configured > 0
            else total * float(self.cfg.get("gaussian_chunk_gpu_budget_fraction", 0.55))
        )
        self._budget_info = dict(
            allocator_reusable_gb=reusable / gib,
            allocator_active_gb=active / gib,
            allocator_inactive_split_gb=stats.get("inactive_split_bytes.all.current", 0)
            / gib,
            budget_owned_gb=resident / gib,
            budget_available_gb=available / gib,
            budget_ceiling_gb=ceiling / gib,
        )
        return min(available, ceiling)

    def _recheck_required_budget(self, needed):
        """One bounded pressure recovery, never a per-iteration cache flush."""
        self.stats["budget_retries"] += 1
        budget = self._budget()
        # The first reading preceded CPU indexing; another process may have
        # released memory meanwhile. An explicit configured cap is still hard.
        if (
            needed <= budget
            or self.device.type != "cuda"
            or needed
            > self._budget_info.get("budget_ceiling_gb", float("inf")) * 1024**3
        ):
            return budget
        for key in list(self.pending):
            self._discard_pending(key)
        with torch.cuda.device(self.device):
            torch.cuda.empty_cache()
        self.stats["allocator_flushes"] += 1
        recovered = self._budget()
        self.log(
            force=True,
            extra=f"budget_recheck required_gb={needed / 1024**3:.3f} "
            f"before_gb={budget / 1024**3:.3f} after_gb={recovered / 1024**3:.3f}",
        )
        return recovered

    @staticmethod
    def remap_visibility(visibility, old_ids, new_ids):
        if visibility is None:
            return
        # CPU snapshots always start with the active rows in their existing
        # order. Do not sort a million IDs and gather every historical mask
        # merely to send an unchanged map (or append cold rows) over IPC.
        if len(old_ids) <= len(new_ids) and torch.equal(
            old_ids, new_ids[: len(old_ids)]
        ):
            for frame, mask in list(visibility.items()):
                if mask is None or mask.numel() != len(old_ids):
                    visibility.pop(frame, None)
                elif len(new_ids) > len(old_ids):
                    visibility[frame] = torch.cat(
                        (mask, mask.new_zeros(len(new_ids) - len(old_ids)))
                    )
            return
        order = torch.argsort(old_ids)
        sorted_ids = old_ids[order]
        if not len(sorted_ids):
            visibility.clear()
            return
        positions = torch.searchsorted(sorted_ids, new_ids)
        valid = positions < len(sorted_ids)
        positions = positions.clamp(max=len(sorted_ids) - 1)
        valid &= sorted_ids[positions] == new_ids
        for frame, mask in list(visibility.items()):
            if mask is None or mask.numel() != len(old_ids):
                visibility.pop(frame, None)
                continue
            mapped = torch.zeros(len(new_ids), dtype=mask.dtype, device=mask.device)
            mapped[valid.to(mask.device)] = mask[
                order[positions[valid]].to(mask.device)
            ]
            visibility[frame] = mapped

    @torch.no_grad()
    def prepare(
        self, views, visibility=None, slabs=(), future_views=(), motion_camera=None
    ):
        started = time.perf_counter()
        self.clock += 1
        budget = self._budget()
        active_bytes = self._active_bytes()
        if self.training and not self.cold and active_bytes <= budget:
            # The complete map is resident, so every view/constraint is already
            # satisfied. Spatial indexing and GPU->CPU geometry copies cannot
            # change this decision. Rebuild lazily BEFORE the first eviction.
            ensure_point_ids(self.model)
            self.index_dirty = True
            self.stats["fastpath_calls"] += 1
            return self._finish_prepare(
                started, f"mode=full_resident budget_gb={budget / 1024**3:.3f}"
            )
        if self.training:
            self.refresh()
        required = self.query(views, slabs)
        future = list(future_views)
        if self.cfg.get("gaussian_chunk_prefetch", True) and motion_camera is not None:
            future.extend(
                self.predictor.predict(
                    motion_camera,
                    int(self.cfg.get("gaussian_chunk_prefetch_frames", 5)),
                )
            )
        soft = (
            self.query(future, neighbors=True) - required
            if self.cfg.get("gaussian_chunk_prefetch", True)
            else set()
        )
        missing = required & self.cold.keys()
        self.stats["required"] += len(required)
        self.stats["miss"] += len(missing)
        per_row = active_bytes / max(1, len(self.model._xyz))
        if not len(self.model._xyz) and self.cold:
            example = next(iter(self.cold.values()))
            per_row = (
                _bytes(example)
                / max(1, len(example["_xyz"]))
                * (2.0 if self.training else 1.0)
            )
        costs = {
            k: (len(self.rows.get(k, ())) + len(self.cold.get(k, {}).get("_xyz", ())))
            * per_row
            for k in self.bounds
        }
        needed = sum(costs[k] for k in required)
        if needed > budget:
            budget = self._recheck_required_budget(needed)
        if needed > budget:
            self.log(
                force=True,
                extra=f"budget_exceeded required_gb={needed / 1024**3:.3f} budget_gb={budget / 1024**3:.3f}",
            )
            raise RuntimeError(
                f"Chunk cache {self.role}: required working set {needed / 1024**3:.3f} GiB exceeds safe budget {budget / 1024**3:.3f} GiB; no required chunk was dropped. Reduce simultaneous views or adjust chunk/budget settings."
            )
        keep_keys, used = set(required), needed
        prefetch_reserve = (
            min(
                budget * 0.15,
                float(self.cfg.get("gaussian_chunk_prefetch_budget_mb", 256.0))
                * 1024**2,
            )
            if soft & self.cold.keys()
            else 0.0
        )
        candidates = sorted(
            self.rows.keys() - required,
            key=lambda k: (k in soft, self.last_used.get(k, -1)),
            reverse=True,
        )
        for key in candidates:
            if used + costs[key] <= budget - prefetch_reserve:
                keep_keys.add(key)
                used += costs[key]
        evicted = self.rows.keys() - keep_keys
        for key in list(self.pending):
            if key not in required and key not in soft:
                self._discard_pending(key)
        old_ids = self.model._chunk_point_ids.clone()
        for key in evicted:
            self._discard_pending(key)
            payload = self._capture(self.rows[key])
            self.stats["evicted_points"] += len(payload["_xyz"])
            self.stats["d2h_bytes"] += _bytes(payload)
            if key in self.cold:
                payload = self._merge_payloads([self.cold[key], payload])
            self._store_cold(key, payload)
        if evicted or missing:
            keep = torch.ones(len(self.model._xyz), dtype=torch.bool)
            for key in evicted:
                keep[self.rows[key]] = False
            # Evict first so demand loading doesn't peak at old + incoming map.
            if evicted:
                self._replace(torch.nonzero(keep).view(-1), {})
            incoming = []
            for key in sorted(missing):
                entry = self.pending.pop(key, None)
                if entry is not None:
                    event, payload, _ = entry
                    begin = time.perf_counter()
                    if event is not None:
                        # Demand is a graph boundary: measure the actual wait,
                        # not merely the CPU cost of enqueueing wait_event().
                        event.synchronize()
                        for value in payload.values():
                            if value.is_cuda:
                                value.record_stream(
                                    torch.cuda.current_stream(self.device)
                                )
                    self.stats["wait_ms"] += (time.perf_counter() - begin) * 1000
                    self.stats["prefetch_hit"] += 1
                else:
                    payload = self.cold[key]
                    self.stats["h2d_bytes"] += _bytes(payload)
                incoming.append(payload)
                self.stats["loaded_points"] += len(payload["_xyz"])
            if incoming:
                # Move each payload consistently before concatenation; pending
                # CUDA payloads and synchronous CPU misses can occur together.
                moved = [
                    {
                        n: v.to(
                            "cpu" if n in CPU_ATTRS else self.device, non_blocking=True
                        )
                        for n, v in p.items()
                    }
                    for p in incoming
                ]
                self._replace(
                    torch.arange(len(self.model._xyz)), self._merge_payloads(moved)
                )
                for key in missing:
                    self.cold.pop(key)
                    self.cold_bounds.pop(key)
            self.remap_visibility(visibility, old_ids, self.model._chunk_point_ids)
            self.refresh()
        for key in required:
            self.last_used[key] = self.clock
        # The hard set has been fully recalled before any render is allowed.
        assert not (required & self.cold.keys()), "Required chunk remained on CPU"
        self._prefetch(soft, max(0.0, budget - self._active_bytes()), per_row)
        return self._finish_prepare(
            started,
            f"mode=paging views={','.join(str(getattr(v, 'uid', -1)) for v in views)} hard={len(required)} soft={len(soft)} budget_gb={budget / 1024**3:.3f}",
        )

    def _finish_prepare(self, started, extra):
        elapsed = (time.perf_counter() - started) * 1000
        self.stats["prepare_ms"] += elapsed
        self.log(extra=f"last_prepare_ms={elapsed:.3f} {extra}")
        return self.model

    def _prefetch(self, soft, available, per_row):
        maximum = (
            float(self.cfg.get("gaussian_chunk_prefetch_budget_mb", 256.0)) * 1024**2
        )
        capacity = min(available, maximum)
        used = sum(len(e[1]["_xyz"]) * per_row for e in self.pending.values())
        for key in list(self.pending):
            if used > capacity:
                used -= len(self.pending[key][1]["_xyz"]) * per_row
                self._discard_pending(key)
        for key in sorted(soft & self.cold.keys()):
            if key in self.pending:
                continue
            source = self.cold[key]
            cost = len(source["_xyz"]) * per_row
            if used + cost > capacity:
                continue
            if self.device.type == "cuda":
                if self.stream is None:
                    self.stream = torch.cuda.Stream(device=self.device)
                # Only the bounded transfer staging buffers are page-locked.
                pinned = {
                    n: v if n in CPU_ATTRS else v.pin_memory()
                    for n, v in source.items()
                }
                with torch.cuda.stream(self.stream):
                    payload = {
                        n: v if n in CPU_ATTRS else v.to(self.device, non_blocking=True)
                        for n, v in pinned.items()
                    }
                    event = torch.cuda.Event()
                    event.record(self.stream)
                self.pending[key] = (event, payload, pinned)
            else:
                self.pending[key] = (None, source, source)
            self.stats["prefetch_issued"] += 1
            self.stats["h2d_bytes"] += _bytes(source)
            used += cost

    def log(self, force=False, extra=""):
        every = max(1, int(self.cfg.get("gaussian_chunk_log_every", 20)))
        if not force and self.clock % every:
            return
        from utils.logging_utils import Log

        values = " ".join(
            f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in self.stats.items()
        )
        memory = ""
        if self.device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(self.device)
            memory = (
                f" gpu_allocated_gb={torch.cuda.memory_allocated(self.device) / 1024**3:.3f}"
                f" gpu_reserved_gb={torch.cuda.memory_reserved(self.device) / 1024**3:.3f}"
                f" gpu_free_gb={free / 1024**3:.3f}"
            )
            memory += "".join(
                f" {name}={value:.3f}" for name, value in self._budget_info.items()
            )
        Log(
            f"ChunkCache role={self.role} calls={self.clock} resident_points={len(self.model._xyz)} "
            f"cpu_points={sum(len(p['_xyz']) for p in self.cold.values())} "
            f"resident_chunks={-1 if self.index_dirty else len(self.rows)} index_dirty={int(self.index_dirty)} cpu_chunks={len(self.cold)} "
            f"pending_chunks={len(self.pending)} cpu_storage_gb={sum(_bytes(p) for p in self.cold.values()) / 1024**3:.3f} "
            f"demand_miss={self.stats['miss'] - self.stats['prefetch_hit']} {values}{memory} {extra}",
            tag="ChunkCache",
        )

    def snapshot_cpu(self):
        """Full inference snapshot without copying live CUDA optimizer state."""
        result = copy.copy(self.model)
        # Bound attributes such as covariance_activation hold __self__. A
        # separate deepcopy for each attr recursively clones the entire model,
        # its CUDA optimizer and its cache (including an unpicklable Stream).
        # Map the owning model to the snapshot BEFORE copying any attributes.
        memo = {id(self.model): result, id(self): None}
        excluded = {
            "_chunk_cache",
            "optimizer",
            "xyz_optimizer",
            "dynamic_residual_optimizer",
        }
        schema = self._schema()
        for name, value in self.model.__dict__.items():
            if name in excluded:
                setattr(result, name, None)
                if value is not None:
                    memo[id(value)] = None
            elif name in schema:
                pieces = [value.detach().cpu()]
                pieces.extend(p[name] for _, p in sorted(self.cold.items()))
                setattr(result, name, torch.cat(pieces, dim=0))
                memo[id(value)] = getattr(result, name)
            elif torch.is_tensor(value):
                _seed_cpu_tensors(value, memo, set())
                setattr(result, name, memo[id(value)])
        seen = set()
        for name, value in self.model.__dict__.items():
            if (
                name not in excluded
                and name not in schema
                and not torch.is_tensor(value)
            ):
                # Nested metadata and dynamic MLP parameters also go directly
                # to CPU. A shared memo preserves aliases and owner references.
                _seed_cpu_tensors(value, memo, seen)
                setattr(result, name, copy.deepcopy(value, memo))
        return result

    @classmethod
    def for_inference(cls, cpu_model, config, device, role="frontend"):
        started = time.perf_counter()
        ensure_point_ids(cpu_model)
        model = copy.copy(cpu_model)
        for name, value in vars(cpu_model).items():
            if isinstance(value, types.MethodType) and value.__self__ is cpu_model:
                setattr(model, name, types.MethodType(value.__func__, model))
        model._chunk_cache = None
        model.optimizer = model.xyz_optimizer = model.dynamic_residual_optimizer = None
        model._xyz = cpu_model._xyz.detach().cpu()
        cache = cls(model, config, role=role, training=False)
        packed_started = time.perf_counter()
        schema = cache._schema()
        # Pack each field once, then expose contiguous per-chunk slices. The
        # old path gathered/cloned every field AND recomputed each bbox again.
        # Source snapshot remains immutable and complete for scan-to-map.
        order = (
            torch.cat(list(cache.rows.values()))
            if cache.rows
            else torch.empty(0, dtype=torch.long)
        )
        packed = {
            name: value.detach().cpu().index_select(0, order)
            for name, value in schema.items()
        }
        offset = 0
        for key, indices in cache.rows.items():
            end = offset + len(indices)
            cache.cold[key] = {
                name: value[offset:end] for name, value in packed.items()
            }
            cache.cold_bounds[key] = cache.bounds[key]
            offset = end
        cache.stats["pack_ms"] = (time.perf_counter() - packed_started) * 1000
        for name, value in cache._schema().items():
            setattr(model, name, value[:0].to("cpu" if name in CPU_ATTRS else device))
        cache.device = model._xyz.device
        mlp = getattr(cpu_model, "dynamic_residual_mlp", None)
        if mlp is not None:
            model.dynamic_residual_mlp = copy.deepcopy(mlp).to(device)
        cache.refresh()
        sort_started = time.perf_counter()
        ids = cpu_model._chunk_point_ids.cpu()
        # Most snapshots retain increasing stable IDs; sorting millions of
        # already ordered IDs adds no information. Handle repacked IDs as well.
        id_array = ids.numpy()
        if len(ids) < 2 or np.all(id_array[1:] > id_array[:-1]):
            cache._snapshot_sorted_ids = ids
            cache._snapshot_order = torch.arange(len(ids))
        else:
            id_order = np.argsort(id_array, kind="stable")
            cache._snapshot_order = torch.from_numpy(id_order)
            cache._snapshot_sorted_ids = ids[cache._snapshot_order]
        cache.stats["id_sort_ms"] = (time.perf_counter() - sort_started) * 1000
        cache.stats["build_ms"] = (time.perf_counter() - started) * 1000
        return cache

    def snapshot_row_indices(self):
        """Map render rows to the immutable source snapshot once per row change."""
        if self._snapshot_sorted_ids is None:
            raise RuntimeError("snapshot_row_indices requires an inference snapshot")
        if self._snapshot_indices_generation != self.row_generation:
            started = time.perf_counter()
            ids = self.model._chunk_point_ids.cpu()
            positions = torch.searchsorted(self._snapshot_sorted_ids, ids)
            if len(ids) and (
                int(positions.max()) >= len(self._snapshot_sorted_ids)
                or not torch.equal(self._snapshot_sorted_ids[positions], ids)
            ):
                raise RuntimeError(
                    "Resident Gaussian ID is absent from the source snapshot"
                )
            self._snapshot_indices = self._snapshot_order[positions]
            self._snapshot_indices_generation = self.row_generation
            self.stats["row_index_ms"] += (time.perf_counter() - started) * 1000
        return self._snapshot_indices

    def close(self):
        for key in list(self.pending):
            self._discard_pending(key)
        self.model._chunk_cache = None
