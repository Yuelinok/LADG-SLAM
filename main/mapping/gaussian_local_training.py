"""Packed training batches, independent of GPU map residency.

No topology changes are allowed while rows are packed. Parameters, Adam clocks,
moments and densification statistics are committed before insertion/pruning.
The original Parameter objects survive, and never acquire full-map gradients.
"""

import copy
import weakref
from contextlib import contextmanager

import torch

from main.mapping.gaussian_chunk_cache import PARAMETERS, ROW_ATTRS
from main.runtime.stage_timing import stage


class LocalTrainingIndex:
    """Conservative AABBs over contiguous row blocks, rebuilt on topology change.

Insertion-order rows usually share space. Even when a block spans distant
areas this only admits extra candidates; the exact sphere test runs afterwards.
Updating complete affected blocks after each optimizer step keeps bounds valid
without copying geometry to CPU or sorting the whole map on every iteration.
"""
    def __init__(self, training):
        self.training = training
        self.block_size = max(32, int(training.get("mapping_local_block_size", 256)))
        self.count = -1
        self.parameter = lambda: None
        self.rebuilds = 0
        self.append_updates = 0
        self.updates = 0

    @torch.no_grad()
    def appended(self, model, previous_count):
        """Explicit append-only notification; never infer this from row count.

        Prune/reorder/clone-split must still invalidate the whole index. The
        caller guarantees the existing prefix was unchanged by insertion.
        """
        count = len(model._xyz)
        if self.count != previous_count or count <= previous_count:
            return
        blocks = (count + self.block_size - 1) // self.block_size
        for name in ("low", "high", "always", "dynamic", "max_kf"):
            old = getattr(self, name)
            value = old.new_empty((blocks,) + old.shape[1:])
            value[:len(old)].copy_(old)
            setattr(self, name, value)
        self.count, self.parameter = count, weakref.ref(model._xyz)
        self.append_updates += 1
        self.update(model, torch.arange(previous_count, count, device=model._xyz.device))

    @torch.no_grad()
    def update(self, model, indices=None, *, geometry_only=False):
        self.updates += 1
        count, device = len(model._xyz), model._xyz.device
        if count != self.count or self.parameter() is not model._xyz:
            self.count = count
            self.parameter = weakref.ref(model._xyz)
            blocks = (count + self.block_size - 1) // self.block_size
            self.low = model._xyz.new_empty(blocks, 3)
            self.high = model._xyz.new_empty(blocks, 3)
            self.always = torch.empty(blocks, dtype=torch.bool, device=device)
            self.dynamic = torch.empty(blocks, dtype=torch.bool, device=device)
            self.max_kf = torch.empty(blocks, dtype=torch.int64, device=device)
            ids = torch.arange(blocks, device=device)
            self.rebuilds += 1
            geometry_only = False
        elif indices is None:
            ids = torch.arange(len(self.low), device=device)
        else:
            ids = torch.unique(indices // self.block_size)
        # Bound indexing scratch space even on a multi-million point rebuild.
        batch = max(1, 262144 // self.block_size)
        for start in range(0, len(ids), batch):
            blocks = ids[start:start + batch]
            rows = blocks[:, None] * self.block_size + torch.arange(self.block_size, device=device)
            rows = rows.clamp_max(count - 1)
            xyz = model._xyz.detach()[rows]
            scale = model._scaling.detach()[rows].exp().amax(dim=-1)
            filt = getattr(model, "filter_3D", None)
            if torch.is_tensor(filt) and len(filt) == count:
                scale = torch.sqrt(scale.square() + filt[rows].reshape_as(scale).square())
            radius = scale * max(3., float(self.training.get("mapping_local_sigma", 6.)))
            invalid = ~torch.isfinite(xyz).all(dim=-1) | ~torch.isfinite(radius)
            low, high = xyz - radius[..., None], xyz + radius[..., None]
            self.low[blocks] = torch.nan_to_num(low).amin(dim=1)
            self.high[blocks] = torch.nan_to_num(high).amax(dim=1)
            if not geometry_only:
                dynamic = getattr(model, "dygs", None)
                self.dynamic[blocks] = (dynamic[rows.to(dynamic.device)].to(device=device).any(dim=1)
                    if torch.is_tensor(dynamic) and dynamic.numel() == count else False)
                kf = getattr(model, "unique_kfIDs", None)
                self.max_kf[blocks] = (kf[rows.to(kf.device)].to(device=device, dtype=torch.int64).amax(dim=1)
                                       if torch.is_tensor(kf) and kf.numel() == count else 2**62)
            self.always[blocks] = invalid.any(dim=1) | self.dynamic[blocks]

    @torch.no_grad()
    def candidates(self, model, planes, stochastic_view, recent_floor, *, return_blocks=False):
        if self.count != len(model._xyz) or self.parameter() is not model._xyz:
            self.update(model)
        center, extent = (self.low + self.high) * 0.5, (self.high - self.low) * 0.5
        chosen = self.always.clone()
        for normals, offsets in planes:
            chosen |= (center @ normals.T + offsets + extent @ normals.abs().T >= 0).all(dim=1)
        if stochastic_view is not None:
            view = stochastic_view
            normal = view.R.detach().to(center)[2]
            z = center @ normal + view.T.detach().to(center).reshape(3)[2]
            support = extent @ normal.abs()
            slab = z + support > 0.1
            far = float(self.training.get("lidar_stochastic_max_depth", 80.))
            if far > 0:
                slab &= z - support < far
            if recent_floor is not None:
                slab &= self.max_kf >= recent_floor
            chosen |= slab
        blocks = torch.nonzero(chosen, as_tuple=False).flatten()
        if return_blocks:
            return blocks
        return self.expand_blocks(blocks)

    def expand_blocks(self, blocks):
        rows = (blocks[:, None] * self.block_size + torch.arange(self.block_size, device=blocks.device)).flatten()
        return rows[rows < self.count]


@torch.no_grad()
def select_training_rows(model, viewpoint, training, free_view=None, stochastic_view=None,
                         current_window=None, index=None, *, return_blocks=False):
    """Conservative sphere/frustum selection plus the LiDAR candidate population.

    Selection scans candidate blocks in bounded batches; it does not copy geometry
    to CPU or depend on cached visibility. Include every dynamic/nonfinite row. The
stochastic constraint samples an entire z slab, including off-image points.
"""
    xyz = model._xyz.detach()
    count = len(xyz)
    sigma = max(3.0, float(training.get("mapping_local_sigma", 6.0)))
    margin = max(0.0, float(training.get("mapping_local_frustum_margin", 0.1)))
    batch = max(1, int(training.get("mapping_local_query_batch_size", 262144)))
    views = [viewpoint] + ([] if free_view is None else [free_view])
    planes = []
    for view in views:
        mx, my = view.image_width * margin + 2.0, view.image_height * margin + 2.0
        normals = xyz.new_tensor([[0, 0, 1], [view.fx, 0, view.cx + mx],
                                  [-view.fx, 0, view.image_width + mx - view.cx],
                                  [0, view.fy, view.cy + my],
                                  [0, -view.fy, view.image_height + my - view.cy]])
        normals = normals / normals.norm(dim=1, keepdim=True)
        rotation, translation = view.R.detach().to(xyz), view.T.detach().to(xyz).reshape(3)
        theta, rho = getattr(view, "cam_rot_delta", None), getattr(view, "cam_trans_delta", None)
        if (torch.is_tensor(theta) and torch.is_tensor(rho)
                and theta.numel() == 3 and rho.numel() == 3):
            # Match camera_delta_geometry even for detached/no_grad increments:
            # the physical camera is delta @ world_to_camera.
            from utils.pose_utils import SE3_exp
            delta = SE3_exp(torch.cat((rho.detach().to(xyz).reshape(3), theta.detach().to(xyz).reshape(3))))
            rotation, translation = delta[:3, :3] @ rotation, delta[:3, :3] @ translation + delta[:3, 3]
        planes.append((normals @ rotation, normals @ translation))
    dynamic = getattr(model, "dygs", None)
    filt = getattr(model, "filter_3D", None)
    recent_count = int(training.get("lidar_stochastic_recent_kf", 5))
    recent_floor = (min(sorted((int(i) for i in current_window), reverse=True)[:recent_count])
                    if current_window and recent_count > 0 else None)
    kf_ids = getattr(model, "unique_kfIDs", None)
    block_mode = index is not None and training.get("mapping_local_block_candidates", False)
    if return_blocks and not block_mode:
        raise ValueError("Block indices require mapping_local_block_candidates and an index")
    candidates = (index.candidates(model, planes, stochastic_view, recent_floor, return_blocks=return_blocks)
                  if index is not None else torch.arange(count, device=xyz.device))
    if block_mode:
        # AABBs already conservatively include every supported Gaussian and
        # constraint candidate. Extra rows receive the usual visibility mask.
        return candidates
    chunks = []
    for start in range(0, len(candidates), batch):
        rows = candidates[start:start + batch]
        points = xyz[rows]
        radius = model._scaling[rows].detach().exp().amax(dim=1)
        if torch.is_tensor(filt) and len(filt) == count:
            radius = torch.sqrt(radius.square() + filt[rows].reshape(-1).square())
        radius = radius * sigma
        keep = ~torch.isfinite(points).all(dim=1) | ~torch.isfinite(radius)
        for normals, offsets in planes:
            keep |= (points @ normals.T + offsets + radius[:, None] >= 0).all(dim=1)
        if stochastic_view is not None:
            view = stochastic_view
            z = points @ view.R.detach().to(xyz)[2] + view.T.detach().to(xyz).reshape(3)[2]
            far = float(training.get("lidar_stochastic_max_depth", 80.0))
            slab = z > 0.1
            if far > 0:
                slab &= z < far
            # Match the constraint's candidate filter before its random sample.
            if recent_floor is not None and torch.is_tensor(kf_ids) and kf_ids.numel() == count:
                slab &= kf_ids[rows.to(kf_ids.device)].to(xyz.device).reshape(-1) >= recent_floor
            if (training.get("lidar_stochastic_static_only", True)
                    and torch.is_tensor(dynamic) and dynamic.numel() == count):
                slab &= ~dynamic[rows.to(dynamic.device)].to(device=xyz.device, dtype=torch.bool)
            keep |= slab
        if torch.is_tensor(dynamic) and dynamic.numel() == count:
            keep |= dynamic[rows.to(dynamic.device)].to(device=xyz.device, dtype=torch.bool)
        chunks.append(rows[keep])
    return torch.cat(chunks) if chunks else torch.empty(0, dtype=torch.long, device=xyz.device)


@contextmanager
def packed_training_rows(model, indices, owner=None):
    """Temporarily bind leaf Parameters and row-sized optimizer state.

On exceptions restore all bindings without committing the partial iteration.
Callers must densify/prune only after this context has exited.
"""
    count = len(model._xyz)
    if indices is None or len(indices) == count:
        yield
        return
    originals = {name: getattr(model, name) for name in ROW_ATTRS
                 if torch.is_tensor(getattr(model, name, None))
                 and getattr(model, name).ndim > 0 and len(getattr(model, name)) == count}
    by_device = {model._xyz.device: indices}
    def rows(device):
        if device not in by_device:
            by_device[device] = indices.to(device)
        return by_device[device]
    bindings = []
    commit = False
    try:
        with stage(owner, "local_pack"):
            for name, old in originals.items():
                value = old.detach().index_select(0, rows(old.device))
                if isinstance(old, torch.nn.Parameter):
                    value = torch.nn.Parameter(value, requires_grad=old.requires_grad)
                setattr(model, name, value)
            for optimizer in (getattr(model, "optimizer", None), getattr(model, "xyz_optimizer", None)):
                if optimizer is None:
                    continue
                if not hasattr(optimizer, "set_visibility"):
                    raise ValueError("Local training requires row-wise SparseGaussianAdam")
                for group in optimizer.param_groups:
                    attr = PARAMETERS.get(group.get("name"))
                    if attr not in originals or len(group["params"]) != 1:
                        raise ValueError("Unsupported Gaussian optimizer parameter group")
                    old = group["params"][0]
                    if old is not originals[attr] or old.grad is not None:
                        raise RuntimeError("Local packing requires aligned parameters with cleared gradients")
                    new = getattr(model, attr)
                    old_state = optimizer.state.get(old, {})
                    local_state = {key: (value.index_select(0, rows(value.device))
                                        if torch.is_tensor(value) and value.ndim > 0 and len(value) == len(old)
                                        else copy.deepcopy(value)) for key, value in old_state.items()}
                    bindings.append((optimizer, group, old, new, old_state))
                    group["params"] = [new]
                    if local_state:
                        optimizer.state[new] = local_state
        yield
        if len(model._xyz) != len(indices):
            raise RuntimeError("Gaussian topology changed inside local training")
        commit = True
    finally:
        with torch.no_grad(), stage(owner, "local_commit"):
            for optimizer, group, old, new, old_state in bindings:
                local_state = optimizer.state.pop(new, {})
                if commit and local_state:
                    for key, value in local_state.items():
                        if torch.is_tensor(value) and value.ndim > 0 and len(value) == len(new):
                            if key not in old_state:
                                old_state[key] = value.new_zeros((len(old),) + value.shape[1:])
                            old_state[key].index_copy_(0, rows(value.device), value)
                        else:
                            old_state[key] = value
                    optimizer.state[old] = old_state
                group["params"] = [old]
                optimizer.clear_visibility()
            for name, old in originals.items():
                if commit:
                    old.index_copy_(0, rows(old.device), getattr(model, name).detach())
                setattr(model, name, old)


def expand_visibility(visible, indices, count):
    if indices is None or len(indices) == count:
        return visible
    result = torch.zeros(count, dtype=torch.bool, device=visible.device)
    result[indices] = visible
    return result


class LocalTrainingSession:
    """Own a packed parameter set across several topology-free training steps.

    The caller selects the union of all batch views BEFORE entering. Excluded
    rows stay frozen; included rows may move freely without becoming omitted.
    Flush before global callbacks, insertion, densification or paging.
    """
    def __init__(self, model, index, owner=None):
        self.model, self.index, self.owner = model, index, owner
        self.active = False
        self.rows = None
        self.count = 0
        self.batches = 0
        self.reused_steps = 0
        self._context = None

    def start(self, rows):
        if self.active:
            raise RuntimeError("Finish the previous local batch before starting another")
        self.rows, self.count = rows, len(self.model._xyz)
        self._context = packed_training_rows(self.model, rows, self.owner)
        self._context.__enter__()
        self.active = True
        self.batches += 1

    def finish(self, exc_type=None, exc=None, traceback=None):
        if not self.active:
            return
        self.active = False
        self._context.__exit__(exc_type, exc, traceback)
        self._context = None
        if exc_type is None and self.index is not None:
            with stage(self.owner, "local_index_update"):
                # Training changes geometry, not CPU keyframe/dynamic labels.
                # Cache block metadata until topology changes to avoid D2H
                # indices and H2D metadata transfers on every batch commit.
                self.index.update(self.model, self.rows, geometry_only=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.finish(exc_type, exc, traceback)
