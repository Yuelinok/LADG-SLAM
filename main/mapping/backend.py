"""Gaussian mapping worker using the MonoGS frontend queue protocol.

The LIO frontend supplies camera poses. The mapping backend is a Python
port of APRIL-ZJU/Gaussian-LIC (GPLv3; see licenses/GPL-3.0.txt).
"""

import copy
import json
import os
import time
import traceback
from collections import OrderedDict
from types import SimpleNamespace
from typing import Any, Dict, Iterable, Optional

import torch
import torch.multiprocessing as mp

from utils.logging_utils import Log
from utils.keyframe_resource_stats import KeyframeResourceStats
from utils.multiprocessing_utils import clone_obj, move_obj_to_device, inference_snapshot_cpu
from utils.terminal_summary import (
    append_terminal_summary,
    pipeline_timing_lines,
)

from main.runtime.stage_timing import StageTimer, stage, timed_stage
from main.mapping.visibility_utils import (prune_visibility_masks, snapshot_window_visibility,
                               OnDemandVisibility, invalidate_history_visibility)
from main.mapping.mapping_config import MappingConfig
from main.mapping.training_quality import TrainingQualityController
from tracking.frontend_camera_cache import restore_backend_camera_message
from main.runtime.history_payload_store import HistoryPayloadStore, memory_pressure_summary
from main.mapping.gaussian_map_maintenance import GaussianMapMaintenanceMixin
from main.mapping.mapper import GaussianMapper, _gaussian_coordinate_storage
from main.mapping.gaussian_outlier_pruner import build_gaussian_outlier_mask
from main.mapping.multiview_pruning import (
    build_vcp_diagnostics,
    build_high_error_metric_map,
    build_vcp_prune_mask,
    estimate_masked_gaussian_contributions,
    normalize_pruning_scores,
)
from main.mapping.local_pose_ba import LocalPoseBA
from main.mapping.gaussian_chunk_cache import GaussianChunkCache, enabled as chunk_cache_enabled
from main.dynamic.dynamic_object_backend import DynamicObjectBackendMixin


class MappingBackend(DynamicObjectBackendMixin, GaussianMapMaintenanceMixin, mp.Process):
    """Own the mapping worker and its frontend message protocol."""

    # These are immutable per-view tensors.  Pose/exposure parameters and
    # projection matrices intentionally stay on GPU so pose BA remains cheap.
    _HISTORY_VIEW_TENSOR_ATTRS = (
        "original_image",
        "gray_image_uint8",
        "depth",
        "grad_mask",
        "lidar",
        "lidar_depth",
        "lidar_depth_raw",
        "lidar_depth_measured",
        "dynamic_lidar_mask",
        "dynamic_lidar_box_mask",
        "dynamic_init_image_mask",
        "dynamic_image_mask",
        "semantic_sky_mask",
        "monocular_depth_indices",
        "monocular_depth_targets",
    )

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        results_config = config.get("Results") or {}
        self._keyframe_resource_stats = KeyframeResourceStats(
            results_config.get("save_dir") if results_config.get("save_results") else None
        )
        self.params = MappingConfig.from_dict(config)
        self.mapper = GaussianMapper(config, self.params)
        self._stage_timer = StageTimer(config, "backend")
        self.mapper._stage_timer = self._stage_timer
        self.pose_ba = LocalPoseBA(config, self.params)

        self.gaussians = None
        self.pipeline_params = None
        self.opt_params = None
        self.background = None
        self.cameras_extent = None
        self.frontend_queue = None
        self.backend_queue = None
        self.live_mode = False

        self.device = "cuda"
        self.pause = False
        self.monocular = bool(config.get("Training", {}).get("monocular", True))
        self.use_oxts_pose = bool(config.get("Dataset", {}).get("use_oxts_pose", False))
        self.initialized = not self.monocular
        self.current_window = []
        self.viewpoints: Dict[int, Any] = {}
        self.occ_aware_visibility: Dict[int, torch.Tensor] = (
            OnDemandVisibility() if config.get("Training", {}).get(
                "use_history_mask_on_demand", False) else {}
        )
        self.last_sent = 0
        self._last_idle_mapping = 0.0
        self._keyframe_count = 0
        self._last_outlier_prune_bucket = 0
        self._vcp_unavailable = False
        self._vcp_metric_mode = "cuda_count"
        self._vcp_paging_warning = False
        self._reset_gpu_archive_state()
        self._reset_history_view_cache_state()

        self._reset_dynamic_object_registry()
        self._dynamic_pose_sync_pending = set()
        self._loop_manager = None
        self._pending_loop_packet = None

    def _reset_history_view_cache_state(self):
        # A real map initialization reuses raw frame IDs. Loop corrections do
        # not call this boundary and must retain each view's spent budget.
        self.__dict__.pop('_nonkeyframe_hole_budget', None)
        previous = getattr(self, "_history_payload_store", None)
        if previous is not None:
            previous.close()
        training = self.config.get("Training", {})
        self._history_payload_store = (HistoryPayloadStore(training, self._HISTORY_VIEW_TENSOR_ATTRS, "backend")
                                       if training.get("use_history_view_cpu_master", False) else None)
        self._history_seen_ids = set()
        self._history_previous_window = set()
        self._gpu_history_view_lru = OrderedDict()
        self._history_view_cache_evicted_bytes = 0
        self._mapping_profile_calls = 0
        self._training_quality = TrainingQualityController(self.params)
        self._quality_released_nonkeyframes = 0
        self._initialization_probe_pending = None

    def _probe_initialization_quality(self, viewpoint, probe_stage, mapping_steps=0):
        from main.mapping.initialization_logging import emit_initialization_log, quality_record

        started = time.perf_counter()
        paged = chunk_cache_enabled(self.config)
        if not paged:
            self._prepare_viewpoint_for_mapping(viewpoint)
        # There is no meaningful render before the first seed is inserted.
        empty_map = _gaussian_coordinate_storage(self.gaussians).shape[0] == 0
        # Paging merely for a diagnostic would change the active map used by
        # subsequent pruning. Skip these probes instead of mutating residency.
        stats = {} if empty_map or paged else self.mapper.evaluate_view_quality(
            self.gaussians, viewpoint, self.pipeline_params, force_quality_stats=True)
        record = quality_record(stats)
        record.update(frame=int(viewpoint.uid), stage=probe_stage,
                      raw_positions=self.params.use_lidar_seed_positions,
                      geometry=self.params.use_lidar_geometry_init,
                      dedup_before_geometry=self.params.initialization_dedup_before_geometry,
                      flow_densification=self.params.use_flow_densification,
                      configured_keyframe_steps=self.params.keyframe_iterations,
                      map_points=int(self._map_point_count()), mapping_steps=int(mapping_steps),
                      mapping_steps_scope="loop_attempts",
                      empty_map=bool(empty_map), evaluation_scope="resident_map",
                      skipped_reason="chunk_paging" if paged else ("empty_map" if empty_map else ""),
                      host_ms=(time.perf_counter() - started) * 1000)
        emit_initialization_log("GSInitQuality", record)

    def _finish_initialization_diagnostics(self, frame_idx):
        pending = getattr(self, "_initialization_probe_pending", None)
        if pending is None or pending[0] != int(frame_idx):
            return
        self._initialization_probe_pending = None
        self._probe_initialization_quality(self.viewpoints[int(frame_idx)], "after_mapping",
                                           max(0, self.mapper.iteration - pending[1]))

    def _training_quality_enabled(self):
        return bool(getattr(getattr(self, "params", None), "use_training_quality_filter", False))

    def _quality_candidates(self, candidate_ids):
        """Apply the chronological window before quality/capacity filtering."""
        from main.lio.lio_mapping_guard import decision
        ids = list(dict.fromkeys(int(i) for i in candidate_ids
                   if int(i) in self.viewpoints
                   and not getattr(self.viewpoints[int(i)], "mapping_payload_retired", False)
                   and decision(getattr(self, 'config', {}), self.viewpoints[int(i)])['allowed']))
        if self.params.use_history_window:
            keyframes = sorted(i for i in ids
                               if not getattr(self.viewpoints[i], "is_mapping_nonkeyframe", False))
            if keyframes:
                retained = keyframes[-self.params.history_window_keyframes:]
                retained_set = set(retained)
                ids = [i for i in ids if i in retained_set or (
                    getattr(self.viewpoints[i], "is_mapping_nonkeyframe", False)
                    and i >= retained[0])]
        return ids

    def _review_training_quality(self, frame_ids):
        """Review sleeping keyframes by rendering without optimizer steps."""
        from main.lio.lio_mapping_guard import allow
        for uid in frame_ids:
            view = self.viewpoints[uid]
            if not allow(self, view, 'quality_review'):
                continue
            self._prepare_viewpoint_for_mapping(view)
            self._prepare_chunks(view)
            stats = self.mapper.evaluate_view_quality(self.gaussians, view, self.pipeline_params)
            if not stats:
                stats = {"quality_failure_reason": "render_failed"}
            self._training_quality.observe(uid, stats, trained=False)

    def _retire_nonkeyframe_payload(self, uid):
        """Keep pose metadata for loop correction, release the training copy."""
        view = self.viewpoints[uid]
        if (not getattr(view, "is_mapping_nonkeyframe", False)
                or uid in self._current_window_view_ids()
                or getattr(view, "mapping_payload_retired", False)):
            return
        for name in self._HISTORY_VIEW_TENSOR_ATTRS:
            if hasattr(view, name):
                setattr(view, name, None)
        view.__dict__.pop("_dynamic_training_mask_cache", None)
        view.__dict__.pop("_dynamic_reconstruction_mask_cache", None)
        view.__dict__.pop("_dynamic_reconstruction_object_mask_cache", None)
        view.mapping_payload_retired = True
        store = getattr(self, "_history_payload_store", None)
        if store is not None:
            store.discard(uid)
        self.mapper.exposure_optimizers.pop(uid, None)
        self._gpu_history_view_lru.pop(uid, None)
        self.occ_aware_visibility.pop(uid, None)
        if hasattr(self.occ_aware_visibility, "stale"):
            self.occ_aware_visibility.stale.discard(uid)
        self._training_quality.forget(uid)
        self._quality_released_nonkeyframes += 1

    def _maintain_training_quality_cache(self):
        if not self._training_quality_enabled():
            return
        protected = self._current_window_view_ids()
        nonkeyframes = []
        for uid, view in self.viewpoints.items():
            if uid in protected or getattr(view, "mapping_payload_retired", False):
                continue
            if getattr(view, "is_mapping_nonkeyframe", False):
                if not self._training_quality.is_active(uid):
                    self._retire_nonkeyframe_payload(uid)
                else:
                    nonkeyframes.append(uid)
            elif not self._training_quality.is_active(uid):
                if uid in self._gpu_history_view_lru or self._history_view_payload_is_cuda(view):
                    self._offload_history_view_to_cpu(uid)
                # Exposure Adam moments and visibility are also GPU caches.
                self.mapper.exposure_optimizers.pop(uid, None)
                self.occ_aware_visibility.pop(uid, None)
                if hasattr(self.occ_aware_visibility, "stale"):
                    self.occ_aware_visibility.stale.add(uid)
        overflow = max(0, len(nonkeyframes) - self.params.quality_max_nonkeyframes)
        for uid in sorted(nonkeyframes)[:overflow]:
            self._retire_nonkeyframe_payload(uid)
        self._evict_history_view_cache()
        if self.params.quality_history_cache_size == 0:
            # A single working view may be resident during render/backward;
            # zero means no extra historical payload retained at boundaries.
            for uid in list(self._gpu_history_view_lru):
                if uid not in protected:
                    self._offload_history_view_to_cpu(uid)

    def _chunk_cache(self):
        if not chunk_cache_enabled(self.config) or self.gaussians is None:
            return None
        cache = getattr(self.gaussians, "_chunk_cache", None)
        if cache is None:
            if self.gaussians.cpu_archive_count():
                raise RuntimeError("Start a fresh map when enabling chunk paging; legacy archives have no Adam state")
            cache = GaussianChunkCache(self.gaussians, self.config)
        return cache

    def _map_point_count(self):
        cache = getattr(self.gaussians, "_chunk_cache", None)
        return len(self.gaussians._xyz) + (sum(len(p["_xyz"]) for p in cache.cold.values()) if cache is not None else 0)

    @timed_stage("chunk_prepare")
    def _prepare_chunks(self, viewpoint, future_views=(), *, constraint_views=(), stochastic_views=()):
        cache = self._chunk_cache()
        if cache is None:
            return
        views = list({int(v.uid): v for v in (viewpoint, *constraint_views, *stochastic_views)}.values())
        training = self.config.get("Training", {})
        slabs = []
        # The mapper selects the actual constraint views BEFORE forward. The
        # window is a candidate pool / age filter, not a simultaneous workload.
        if stochastic_views:
            far = float(training.get("lidar_stochastic_max_depth", self.config.get("Dataset", {}).get("lidar_depth_max", 30.)))
            slabs = [(view, far) for view in stochastic_views]
        try:
            self._log_chunk_memory()
        except Exception as diagnostic_error:
            Log(f"ChunkMemory diagnostic failed: {diagnostic_error}", tag="ChunkCache")
        try:
            cache.prepare(views, visibility=self.occ_aware_visibility, slabs=slabs,
                          future_views=future_views)
        except RuntimeError:
            try:
                self._log_chunk_memory(force=True)
            except Exception as diagnostic_error:
                Log(f"ChunkMemory diagnostic failed: {diagnostic_error}", tag="ChunkCache")
            Log(f"ChunkDemand rgb={viewpoint.uid} "
                f"constraint={[v.uid for v in constraint_views]} "
                f"stochastic={[v.uid for v in stochastic_views]} "
                f"window_candidates={len(self.current_window)}", tag="ChunkCache")
            raise

    def _log_chunk_memory(self, force=False):
        """Attribute retained tensors at keyframe boundaries, not every step."""
        count = self._keyframe_count
        if not force and (
            count % max(1, int(self.config.get("Training", {}).get("gaussian_chunk_log_every", 20)))
            or getattr(self, "_last_chunk_memory_keyframe", None) == count
        ):
            return
        self._last_chunk_memory_keyframe = count
        from main.runtime.cuda_memory_diagnostics import (
            tensor_inventory, summarize_inventory, allocator_attribution,
        )
        started = time.perf_counter()
        roots = {
            "gaussians": self.gaussians,
            "views": self.viewpoints,
            "visibility": self.occ_aware_visibility,
            "mapper": self.mapper,
            "pose_ba": self.pose_ba,
        }
        # Include direct backend tensors without walking IPC queues/processes.
        roots["backend_tensors"] = {
            name: value for name, value in vars(self).items() if torch.is_tensor(value)
        }
        cache = self._chunk_cache()
        if cache is not None:
            roots["prefetch"] = cache.pending
        records = tensor_inventory(roots)
        groups = summarize_inventory(records)
        cuda_groups = {k: v for k, v in groups.items() if ":cuda:" in k}
        stats = {}
        if cache is not None and cache.device.type == "cuda":
            stats = torch.cuda.memory_stats(cache.device)
        Log(f"ChunkMemory keyframes={len(self.viewpoints)} window={len(self.current_window)} "
            f"allocated_gb={stats.get('allocated_bytes.all.current', 0) / 1024**3:.3f} "
            f"reserved_gb={stats.get('reserved_bytes.all.current', 0) / 1024**3:.3f} "
            f"peak_allocated_gb={stats.get('allocated_bytes.all.peak', 0) / 1024**3:.3f} "
            f"reachable_cuda_storage_gb={sum(cuda_groups.values()) / 1024**3:.3f} "
            f"scan_ms={(time.perf_counter() - started) * 1000:.2f} "
            + " ".join(f"{k}={v / 1024**3:.3f}GiB" for k, v in list(cuda_groups.items())[:12]),
            tag="ChunkCache")
        if force and cache is not None and cache.device.type == "cuda":
            # Capture allocator ownership on failure; normal logging does not
            # scan the allocator or save files. This does not synchronize CUDA.
            import json
            import os
            from pathlib import Path
            device_index = cache.device.index
            if device_index is None:
                device_index = torch.cuda.current_device()
            attribution = allocator_attribution(records, torch.cuda.memory_snapshot(), device_index)
            import tempfile
            path = Path(tempfile.gettempdir()) / f"mapping_cuda_backend_{os.getpid()}.json"
            self._chunk_memory_failure_reported = True
            path.write_text(json.dumps({"keyframes": len(self.viewpoints), "groups_bytes": groups,
                                        "storages": records, "allocator": attribution}, indent=2))
            sizes = " ".join(f"{k}={v / 1024**3:.3f}GiB" for k, v in attribution.items() if isinstance(v, int))
            Log(f"ChunkMemoryAttribution {sizes} report={path}", tag="ChunkCache")
            for site, size in list(attribution["unmatched_sites"].items())[:8]:
                Log(f"ChunkMemorySite bytes_gb={size / 1024**3:.3f} site={site}", tag="ChunkCache")

    @timed_stage("map_management")
    def _maybe_archive_gaussians_to_cpu(self):
        if chunk_cache_enabled(self.config):
            # The new cache owns memory pressure. Never run legacy irreversible
            # emergency simplification or keyframe-age eviction in this mode.
            self.kf_since_gpu_archive_check = 0
            if self.current_window:
                view = self.viewpoints.get(self.current_window[0])
                if view is not None:
                    self._prepare_chunks(view)
            return 0
        return self._archive_under_memory_pressure()

    def _history_view_cache_enabled(self):
        return self._training_quality_enabled() or bool(
            self.config.get("Training", {}).get(
                "use_mapping_cpu_history_view_cache", False
            )
        )

    def _history_view_cache_capacity(self):
        # One sampled historical view must remain resident while its render
        # and backward pass run, even when the user asks for no extra cache.
        training = self.config.get("Training", {})
        capacity = max(1, int(training.get("mapping_gpu_history_view_cache_size", 20)))
        large_map_rows = int(training.get("mapping_gpu_history_view_cache_large_map_min_points", 0))
        if large_map_rows > 0 and self.gaussians._xyz.shape[0] >= large_map_rows:
            # The current mapping window stays resident. Historical training
            # inputs reuse their exact CPU backing when evicted by the LRU.
            large_map_capacity = int(training.get(
                "mapping_gpu_history_view_cache_large_map_size", capacity))
            capacity = min(capacity, max(1, large_map_capacity))
        if self._training_quality_enabled():
            capacity = min(capacity, max(1, self.params.quality_history_cache_size))
        return capacity

    def _history_view_cache_pin_memory(self):
        return bool(
            self.config.get("Training", {}).get(
                "mapping_cpu_history_view_cache_pin_memory", False
            )
        )

    def _history_visibility_cache_enabled(self):
        """Whether only local-window visibility masks may reside on GPU.

        A visibility mask has one value per Gaussian.  Keeping one CUDA mask
        for every historical training view makes its storage grow as O(K * N)
        (keyframes times Gaussians), independently of the view-image cache.
        """
        return bool(
            self.config.get("Training", {}).get(
                "use_mapping_cpu_history_visibility_cache", False
            )
        )

    def _history_visibility_cache_pin_memory(self):
        return bool(
            self.config.get("Training", {}).get(
                "mapping_cpu_history_visibility_cache_pin_memory", False
            )
        )

    @staticmethod
    def _visibility_mask_bytes(mask):
        if not torch.is_tensor(mask):
            return 0
        return int(mask.numel() * mask.element_size())

    def _store_occ_aware_visibility(self, frame_idx: int, mask: torch.Tensor):
        """Store a newly rendered visibility mask at its intended residency."""
        if mask is None:
            return None
        stored = mask.detach().clone()
        if (
            self._history_visibility_cache_enabled()
            and int(frame_idx) not in self._current_window_view_ids()
        ):
            stored = stored.to("cpu", non_blocking=False)
            if (
                self._history_visibility_cache_pin_memory()
                and not stored.is_pinned()
            ):
                stored = stored.pin_memory()
        return stored

    @timed_stage("visibility_rebuild")
    @torch.no_grad()
    def _ensure_visibility_masks(self, frame_ids):
        """Restore invalidated masks before window/replay IPC reads them."""
        from functools import partial
        from gaussian_splatting.gaussian_renderer import render_fixed_camera as render
        from main.dynamic.dynamic_training import render_with_dynamic_state

        if (self.config.get("Training", {}).get("use_mapping_native_visibility_only", False)
                and getattr(render, "supports_visibility_only", False)):
            render = partial(render, visibility_only=True)
        masks = self.occ_aware_visibility
        for frame_idx in list(frame_ids):
            mask = masks.get(frame_idx)
            if mask is not None and mask.numel() == len(_gaussian_coordinate_storage(self.gaussians)):
                continue
            view = self.viewpoints.get(int(frame_idx))
            if view is None:
                raise RuntimeError(f"Cannot rebuild visibility: missing viewpoint {frame_idx}")
            if getattr(view, "mapping_payload_retired", False):
                masks.pop(frame_idx, None)
                if hasattr(masks, "stale"):
                    masks.stale.discard(frame_idx)
                continue
            self._prepare_viewpoint_for_mapping(view)
            package = render_with_dynamic_state(render, view, self.gaussians,
                self.pipeline_params, self.background, self.config)
            if package is None:
                raise RuntimeError(f"Cannot rebuild visibility for viewpoint {frame_idx}")
            masks[frame_idx] = self._store_occ_aware_visibility(
                int(frame_idx), package["n_touched"] > 0
            )
            if hasattr(masks, "rebuilt"):
                masks.rebuilt += 1
            del package
        self._release_history_view_cache_blocks()

    @timed_stage("visibility_residency")
    def _refresh_history_visibility_residency(self):
        """Keep local-window masks on CUDA and page all historical masks out."""
        if not self._history_visibility_cache_enabled():
            return
        protected = self._current_window_view_ids()
        offloaded_bytes = 0
        gpu_count = 0
        cpu_count = 0
        for frame_idx, mask in list(self.occ_aware_visibility.items()):
            if not torch.is_tensor(mask):
                self.occ_aware_visibility.pop(frame_idx, None)
                continue
            if int(frame_idx) in protected:
                if not mask.is_cuda:
                    mask = mask.to(self.device, non_blocking=True)
                gpu_count += 1
            else:
                if mask.is_cuda:
                    offloaded_bytes += self._visibility_mask_bytes(mask)
                    mask = mask.to("cpu", non_blocking=False)
                if (
                    self._history_visibility_cache_pin_memory()
                    and not mask.is_pinned()
                ):
                    mask = mask.pin_memory()
                cpu_count += 1
            self.occ_aware_visibility[frame_idx] = mask
        if offloaded_bytes > 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
        if (
            offloaded_bytes > 0
            and self.config.get("Training", {}).get(
                "mapping_history_visibility_cache_debug", False
            )
        ):
            Log(
                "History-visibility CPU cache: "
                f"offloaded_gb={offloaded_bytes / (1024 ** 3):.3f}, "
                f"gpu_window_masks={gpu_count}, cpu_history_masks={cpu_count}, "
                f"protected_window={len(protected)}",
                tag="Mapping",
            )

    @classmethod
    def _move_history_view_tensors(cls, viewpoint, device, pin_memory=False):
        """Move only image/depth/mask payloads; leave pose parameters in place."""
        moved_bytes = 0
        target_device = torch.device(device)
        for name in cls._HISTORY_VIEW_TENSOR_ATTRS:
            value = getattr(viewpoint, name, None)
            if not torch.is_tensor(value) or value.device == target_device:
                continue
            moved_bytes += int(value.numel() * value.element_size())
            moved = value.detach().to(target_device, non_blocking=(target_device.type == "cuda"))
            if pin_memory and target_device.type == "cpu" and not moved.is_pinned():
                moved = moved.pin_memory()
            setattr(viewpoint, name, moved)
        return moved_bytes

    @classmethod
    def _history_view_payload_is_cuda(cls, viewpoint):
        return any(
            torch.is_tensor(getattr(viewpoint, name, None))
            and getattr(viewpoint, name).is_cuda
            for name in cls._HISTORY_VIEW_TENSOR_ATTRS
        )

    def _current_window_view_ids(self):
        return {
            int(frame_idx)
            for frame_idx in self.current_window
            if int(frame_idx) in self.viewpoints
        }

    def _move_cached_view(self, viewpoint, device):
        store = getattr(self, "_history_payload_store", None)
        if store is not None:
            return store.move(viewpoint, device)
        return self._move_history_view_tensors(
            viewpoint, device,
            pin_memory=(str(device) == "cpu" and self._history_view_cache_pin_memory()),
        )

    def _offload_history_view_to_cpu(self, frame_idx):
        viewpoint = self.viewpoints.get(int(frame_idx), None)
        if viewpoint is None:
            return 0
        moved = self._move_cached_view(viewpoint, "cpu")
        self._gpu_history_view_lru.pop(int(frame_idx), None)
        self._history_view_cache_evicted_bytes += moved
        return moved

    def _evict_history_view_cache(self):
        if not self._history_view_cache_enabled():
            return 0
        protected = self._current_window_view_ids()
        capacity = self._history_view_cache_capacity()
        evicted = 0
        # Current-window views are always GPU resident and never consume the
        # history-cache budget.
        for frame_idx in protected:
            self._gpu_history_view_lru.pop(frame_idx, None)
        while len(self._gpu_history_view_lru) > capacity:
            frame_idx, _ = self._gpu_history_view_lru.popitem(last=False)
            if frame_idx in protected:
                continue
            evicted += self._offload_history_view_to_cpu(frame_idx)
        return evicted

    def _release_history_view_cache_blocks(self):
        evicted = int(getattr(self, "_history_view_cache_evicted_bytes", 0))
        if evicted <= 0:
            return
        self._history_view_cache_evicted_bytes = 0
        if (self.config.get("Training", {}).get("history_view_cache_empty_cache", False)
                and torch.cuda.is_available()):
            torch.cuda.empty_cache()
        if self.config.get("Training", {}).get("mapping_history_view_cache_debug", False):
            Log(
                "History-view cache: "
                f"offloaded_gb={evicted / (1024 ** 3):.3f}, "
                f"gpu_history_cached={len(self._gpu_history_view_lru)}, "
                f"gpu_history_capacity={self._history_view_cache_capacity()}, "
                f"protected_window={len(self._current_window_view_ids())}",
                tag="Mapping",
            )

    @timed_stage("view_residency")
    def _prepare_viewpoint_for_mapping(self, viewpoint):
        """Page a sampled historical view to GPU and maintain the LRU cache."""
        if self.config.get("Training", {}).get("use_dynamic_gaussians", False) and viewpoint is not None:
            self._rebase_dynamic_view(viewpoint)
        if not self._history_view_cache_enabled() or viewpoint is None:
            return
        if getattr(viewpoint, "mapping_payload_retired", False):
            raise RuntimeError(f"Training payload for non-keyframe {viewpoint.uid} has been retired")
        frame_idx = int(getattr(viewpoint, "uid", -1))
        self._move_cached_view(viewpoint, self.device)
        if frame_idx not in self._current_window_view_ids():
            self._gpu_history_view_lru.pop(frame_idx, None)
            self._gpu_history_view_lru[frame_idx] = None
            self._evict_history_view_cache()

    @timed_stage("view_residency")
    def _refresh_history_view_residency(self):
        """Keep current window on GPU; offload all other historical payloads."""
        if not self._history_view_cache_enabled():
            return
        protected = self._current_window_view_ids()
        # Touch only new views and views entering/leaving the protected window.
        # Historical GPU views are already tracked by the LRU; do not traverse
        # every historical tensor at each keyframe boundary.
        known = set(self.viewpoints)
        changed = (known - self._history_seen_ids) | self._history_previous_window | protected
        for frame_idx in sorted(changed):
            viewpoint = self.viewpoints.get(frame_idx)
            if viewpoint is None or getattr(viewpoint, "mapping_payload_retired", False):
                continue
            if frame_idx in protected:
                self._move_cached_view(viewpoint, self.device)
                self._gpu_history_view_lru.pop(frame_idx, None)
            elif self._history_view_payload_is_cuda(viewpoint):
                self._gpu_history_view_lru.pop(frame_idx, None)
                self._gpu_history_view_lru[frame_idx] = None
        self._history_seen_ids = known
        self._history_previous_window = protected
        self._evict_history_view_cache()
        self._release_history_view_cache_blocks()

    def _enable_chunk_memory_history(self):
        if chunk_cache_enabled(self.config) and self.config.get("Training", {}).get("gaussian_chunk_memory_history", False):
            try:
                # Keep allocation stacks for LIVE blocks only; no unbounded
                # alloc/free timeline. Python stacks add diagnostic overhead.
                torch.cuda.memory._record_memory_history(
                    enabled="state", context="state", stacks="python", max_entries=1
                )
                Log("ChunkMemory allocation stacks enabled (live blocks, Python only)", tag="ChunkCache")
            except (AttributeError, TypeError, RuntimeError) as error:
                Log(f"ChunkMemory allocation stacks unavailable: {error}", tag="ChunkCache")

    def set_hyperparams(self):
        self.params = MappingConfig.from_dict(self.config)
        self._training_quality = TrainingQualityController(self.params)
        self.mapper = GaussianMapper(self.config, self.params)
        # Rebuilding the mapper must preserve the backend's shared accumulator.
        self.mapper._stage_timer = self._stage_timer
        self.pose_ba = LocalPoseBA(self.config, self.params)
        if self.config.get("Training", {}).get("use_mapping_local_training", False) and not self.params.sparse_optimizer:
            raise ValueError("Local training requires Backend.Mapping.sparse_optimizer=true")
        if chunk_cache_enabled(self.config) and not self.params.sparse_optimizer:
            raise ValueError("Chunk paging requires Backend.Mapping.sparse_optimizer=true to freeze nonresident rows")
        if chunk_cache_enabled(self.config):
            Log("ChunkCache enabled: reversible spatial paging + prefetch; legacy archive and emergency map simplification bypassed", tag="ChunkCache")
        self.save_results = bool(
            self.config.get("Results", {}).get("save_results", False)
        )
        self.save_dir = self.config.get("Results", {}).get("save_dir", None)
        self.single_thread = bool(
            self.config.get("Dataset", {}).get("single_thread", False)
        )

        # The mapper initializes scales directly, without the alias-free 3D filter.
        if self.pipeline_params is not None:
            if isinstance(self.pipeline_params, dict):
                self.pipeline_params["use_3d_filter"] = False
            else:
                setattr(self.pipeline_params, "use_3d_filter", False)

        if self.gaussians is not None and self.opt_params is not None:
            self.config.setdefault("Training", {})[
                "use_sparse_gaussian_adam"
            ] = bool(self.params.sparse_optimizer)
            # Recreate the still-empty optimizer so the requested sparse Adam
            # implementation is guaranteed even for old base configs.
            if int(_gaussian_coordinate_storage(self.gaussians).shape[0]) == 0:
                self.gaussians.training_setup(self.opt_params)
            self._apply_mapping_learning_rates()
        Log(
            "Using the Gaussian mapping backend "
            f"(init={self.params.init_iterations}, "
            f"keyframe={self.params.keyframe_iterations}, "
            f"nonkeyframe={self.params.use_nonkeyframe_mapping}"
            f"/{self.params.nonkeyframe_sample_count}, "
            f"history_window={self.params.use_history_window}"
            f"/{self.params.history_window_keyframes}, "
            f"quality_filter={self.params.use_training_quality_filter}, "
            f"recent_mapping={self.params.force_recent_mapping}"
            f"/{self.params.mapping_recent_keyframes}"
            f"/{self.params.mapping_recent_iterations}, "
            f"depth={self.params.optimize_depth}, "
            f"sparse_adam={self.params.sparse_optimizer}, "
            f"flow={self.params.use_flow_densification}"
            f"/{self.params.flow_keyframe_interval}"
            f"/gap{self.params.flow_reference_keyframe_gap}, "
            f"clone_split={self.params.use_clone_split}, "
            f"post_step_geometry={self.params.post_step_geometry_stabilization}, "
            f"masked_rgb_mse={self.params.use_masked_rgb_mse}"
            f"@{self.params.lambda_rgb_l2:g}, "
            f"lidar_stochastic={bool(self.config.get('Training', {}).get('use_lidar_stochastic_solid_loss', False))}, "
            f"lidar_free_space={bool(self.config.get('Training', {}).get('use_lidar_ray_free_space_loss', False))}, "
            f"pose_ba={self.params.use_pose_ba}, "
            f"pose_ba_iters={self.params.pose_ba_iterations}/"
            f"{self.params.initial_pose_ba_iterations})",
            tag="Mapping",
        )
        if self._history_view_cache_enabled():
            Log(
                "History-view CPU cache enabled: "
                f"gpu_history_capacity={self._history_view_cache_capacity()}, "
                f"pin_memory={self._history_view_cache_pin_memory()}, "
                "current_window=GPU",
                tag="Mapping",
            )
        if self._history_visibility_cache_enabled():
            Log(
                "History-visibility CPU cache enabled: "
                "current_window=GPU, historical_masks=CPU",
                tag="Mapping",
            )
        if (
            self.params.post_step_geometry_stabilization
            and not self.config.get("Training", {}).get(
                "gaussian_geometry_stabilization", False
            )
        ):
            Log(
                "Post-step geometry stabilization is enabled, but "
                "Training.gaussian_geometry_stabilization=false; the repair "
                "callback is inactive.",
                tag="Mapping",
            )

    @timed_stage("geometry")
    def _post_step_geometry_stabilization(self, stage: str, updated_ids=None):
        """Repair known updated rows, with conservative full-map audits."""

        if not self.params.post_step_geometry_stabilization:
            return 0
        cfg = self.config.get('Training', {})
        model = self.gaussians
        if model is None or not cfg.get('gaussian_geometry_stabilization', False):
            return 0
        # Pointer/shape changes include insertion, prune, merge, and paging.
        # Same-shape external in-place edits are detected before indexed Adam;
        # periodic full audits also cover callers using untracked .data writes.
        signature = (id(model), tuple((id(getattr(model, name)), tuple(getattr(model, name).shape))
                     for name in ('_xyz', '_scaling', '_opacity', '_rotation')),
                     int(getattr(model, 'loop_map_version', 0)),
                     tuple(cfg.get(name) for name in ('gaussian_geometry_min_scale',
                         'gaussian_geometry_max_scale', 'gaussian_geometry_max_scale_ratio',
                         'gaussian_geometry_max_opacity', 'gaussian_geometry_min_rotation_norm')))
        since_full = getattr(self, '_geometry_repair_since_full', 0)
        audit_every = max(1, int(cfg.get('gaussian_geometry_full_audit_every', 128)))
        if (updated_ids is None or signature != getattr(self, '_geometry_repair_signature', None)
                or since_full >= audit_every - 1):
            updated_ids = None
            since_full = 0
        else:
            since_full += 1
        # The packed/full paths ignore the result. Indexed training needs dirty
        # support rows rather than a count that also includes opacity repairs.
        changes = self._stabilize_gaussian_geometry(f"mapping_{stage}", return_changes=True,
                                                    updated_ids=updated_ids)
        self._geometry_repair_signature = signature
        self._geometry_repair_since_full = since_full
        return changes

    def _apply_mapping_learning_rates(self):
        from main.mapping.gaussian_sh_schedule import rest_lr_scale
        if self.gaussians is None or self.gaussians.optimizer is None:
            return
        learning_rates = {
            "xyz": self.params.position_lr,
            "f_dc": self.params.feature_lr,
            "f_rest": self.params.feature_lr / 20.0 * rest_lr_scale(getattr(self, "config", None)),
            "opacity": self.params.opacity_lr,
            "scaling": self.params.scaling_lr,
            "rotation": self.params.rotation_lr,
        }
        optimizers = [self.gaussians.optimizer]
        xyz_optimizer = getattr(self.gaussians, "xyz_optimizer", None)
        if xyz_optimizer is not None:
            optimizers.append(xyz_optimizer)
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                name = group.get("name")
                if name in learning_rates:
                    group["lr"] = float(learning_rates[name])

    def _clear_queue(self, queue):
        if queue is None:
            return
        while not queue.empty():
            queue.get()

    def reset(self):
        from main.mapping.gaussian_sh_schedule import reset_schedule
        mapper = getattr(self, "mapper", None)
        reset_schedule(mapper, self.gaussians)
        delayed = getattr(mapper, "_delayed_top_gap_pruner", None)
        if delayed is not None:
            delayed.reset()
        growth = getattr(mapper, '_map_growth_diagnostics', None)
        if growth is not None and self.gaussians is not None:
            from main.mapping.gaussian_map_growth_diagnostics import point_counts
            growth.record('map_reset', removed=point_counts(self.gaussians)['total'])
        self._loop_manager = None
        self._pending_loop_packet = None
        if self.gaussians is not None and hasattr(self.gaussians, 'loop_map_version'):
            self.gaussians.loop_map_version = 0
        cache = getattr(self.gaussians, "_chunk_cache", None)
        if cache is not None:
            cache.log(force=True, extra="reset")
            cache.close()
        self.initialized = not self.monocular
        self.current_window = []
        self.viewpoints = {}
        self.occ_aware_visibility = (
            OnDemandVisibility() if self.config.get("Training", {}).get(
                "use_history_mask_on_demand", False) else {}
        )
        self.last_sent = 0
        self._keyframe_count = 0
        self._last_outlier_prune_bucket = 0
        self._reset_gpu_archive_state()
        self._reset_history_view_cache_state()
        if hasattr(self, "dynamic_objects") or self.config.get("Training", {}).get("use_dynamic_gaussians", False):
            self._reset_dynamic_object_registry()
            self._dynamic_pose_sync_pending = set()
        if self.gaussians is not None and hasattr(self.gaussians, "set_active_dynamic_obj_poses"):
            self.gaussians.set_active_dynamic_obj_poses(None)
        if self.gaussians is not None and int(_gaussian_coordinate_storage(self.gaussians).shape[0]) > 0:
            remove = torch.ones(
                (_gaussian_coordinate_storage(self.gaussians).shape[0],),
                dtype=torch.bool,
                device=_gaussian_coordinate_storage(self.gaussians).device,
            )
            self.gaussians.prune_points(remove)
        if self.gaussians is not None and hasattr(self.gaussians, "clear_cpu_archive"):
            self.gaussians.clear_cpu_archive()
        if (self.config.get("Training", {}).get("use_dynamic_gaussians", False)
                and callable(getattr(self.gaussians, "_init_dynamic_residual_mlp", None))):
            self.gaussians._init_dynamic_residual_mlp()
            mlp = self.gaussians.dynamic_residual_mlp
            self.gaussians.dynamic_residual_optimizer = (None if mlp is None else torch.optim.Adam(
                mlp.parameters(), lr=float(self.config["Training"].get("dynamic_residual_mlp_lr", 5e-5))))
        self._clear_queue(self.backend_queue)

    @timed_stage("visibility_extend")
    def _extend_visibility(self, previous_count: int):
        current_count = int(_gaussian_coordinate_storage(self.gaussians).shape[0])
        added = current_count - int(previous_count)
        if added <= 0:
            return
        protected = self._current_window_view_ids()
        invalidate_history_visibility(self.occ_aware_visibility, protected)
        for key, mask in list(self.occ_aware_visibility.items()):
            # Do not implicitly recall every historical mask to CUDA merely
            # because new Gaussians were inserted.  Historical masks are
            # extended on CPU; only the active local window stays on GPU.
            target_device = (
                self.device
                if (
                    not self._history_visibility_cache_enabled()
                    or int(key) in protected
                )
                else "cpu"
            )
            mask = mask.to(device=target_device, dtype=torch.bool).view(-1)
            if mask.numel() != previous_count:
                self.occ_aware_visibility.pop(key, None)
                continue
            extension = torch.zeros(
                (added,), dtype=torch.bool, device=target_device
            )
            self.occ_aware_visibility[key] = torch.cat((mask, extension), dim=0)

    @timed_stage("insert")
    def add_keyframe(
        self,
        frame_idx: int,
        viewpoint: Any,
        depth_map: Any,
        init: bool = False,
    ) -> int:
        from main.lio.lio_mapping_guard import allow, decision
        if not allow(self, viewpoint, 'keyframe_insert', initialization=init):
            return 0
        self._prepare_viewpoint_for_mapping(viewpoint)
        self._prepare_chunks(viewpoint)
        dynamic = (self.config.get("Training", {}).get("use_dynamic_gaussians", False)
                   and self._prepare_dynamic_keyframe(viewpoint))
        ordinal = 0 if init else self._keyframe_count + 1
        probe = (self.params.use_initialization_diagnostics
                 and (init or ordinal % self.params.initialization_diagnostic_every_keyframes == 0))
        if probe:
            self._initialization_probe_pending = (int(frame_idx), self.mapper.iteration)
            self._probe_initialization_quality(viewpoint, "before_insertion")
        before = int(_gaussian_coordinate_storage(self.gaussians).shape[0])
        self.mapper.add_keyframe(
            self.gaussians,
            viewpoint,
            frame_idx,
            depth_map,
            self.pipeline_params,
            init=init,
        )
        static_end = int(_gaussian_coordinate_storage(self.gaussians).shape[0])
        if (
            not init
            and self.params.use_flow_densification
            and (self._keyframe_count + 1)
            % self.params.flow_keyframe_interval
            == 0
        ):
            previous_ids = [
                candidate_id
                for candidate_id in self.viewpoints.keys()
                if int(candidate_id) != int(frame_idx)
                and not getattr(self.viewpoints[candidate_id], "is_mapping_nonkeyframe", False)
                and decision(getattr(self, 'config', {}), self.viewpoints[candidate_id])['allowed']
            ]
            gap = int(self.params.flow_reference_keyframe_gap)
            if len(previous_ids) >= gap:
                source_id = previous_ids[-gap]
                self._prepare_viewpoint_for_mapping(self.viewpoints[source_id])
                self.mapper.add_flow_keyframe(
                    self.gaussians,
                    self.viewpoints[source_id],
                    viewpoint,
                    frame_idx,
                    depth_map,
                    self.pipeline_params,
                )
        if dynamic:
            self._add_dynamic_keyframe(frame_idx, viewpoint, before, static_end, init=init)
        from main.depth.monocular_static_depth import dense_depth_enabled, dense_depth_settings

        if (not init or static_end > before) and dense_depth_enabled(self.config):
            depth_settings = dense_depth_settings(self.config)
            if (depth_settings.get("geometry_seed_refinement", False)
                    and depth_settings.get("correction_method") != "none"):
                tracked_reference = depth_settings.get("geometry_frontend_seed_reference", False)
                gaps = (1,)
                if tracked_reference:
                    from main.depth.monocular_seed_geometry import TRACKED_SEED_REFERENCE_GAPS

                    gaps = TRACKED_SEED_REFERENCE_GAPS
                source = None
                for gap in gaps:
                    candidate = self.viewpoints.get(int(frame_idx) - gap)
                    if (candidate is None or getattr(candidate, "mapping_payload_retired", False)
                            or not decision(self.config, candidate)["allowed"]):
                        continue
                    if tracked_reference and (
                            getattr(candidate, "original_image", None) is None
                            or getattr(candidate, "semantic_sky_mask", None) is None
                            or int(getattr(candidate, "loop_pose_version", 0))
                            != int(getattr(viewpoint, "loop_pose_version", 0))):
                        continue
                    source = candidate
                    break
                self.mapper.add_monocular_static_depth(
                    self.gaussians, viewpoint, self.pipeline_params, reference_view=source)
            else:
                self.mapper.add_monocular_static_depth(self.gaussians, viewpoint, self.pipeline_params)
        self._extend_visibility(before)
        if probe:
            # Includes optional optical-flow additions from the same keyframe.
            self._probe_initialization_quality(viewpoint, "after_insertion")
        return int(_gaussian_coordinate_storage(self.gaussians).shape[0]) - before

    @timed_stage("insert")
    def _insert_nonkeyframe_holes(self, viewpoint):
        """Insert from a sampled view after its map chunks have been loaded."""
        if (
            not self.params.use_nonkeyframe_mapping
            or not self.params.use_nonkeyframe_hole_insertion
            or self.params.nonkeyframe_insert_max_points <= 0
        ):
            return 0
        from main.lio.lio_mapping_guard import allow
        if not allow(self, viewpoint, 'nonkeyframe_insert'):
            return 0
        from main.mapping.nonkeyframe_hole_budget import reserve, finish
        ticket = reserve(self, viewpoint, self.params.nonkeyframe_insert_max_points)
        if ticket is not None:
            if not ticket.allowed:
                return 0  # Before the insertion renderer/depth/seed preparation.
            anchor_id, point_cap = ticket.anchor_id, ticket.max_points
        else:
            anchors = sorted(
                int(uid) for uid, view in self.viewpoints.items()
                if not getattr(view, "is_mapping_nonkeyframe", False)
            )
            if not anchors:
                return 0
            preceding = [uid for uid in anchors if uid <= int(viewpoint.uid)]
            anchor_id = preceding[-1] if preceding else anchors[0]
            point_cap = self.params.nonkeyframe_insert_max_points
        # Use the same keyframe anchor as non-keyframe loop-pose correction,
        # including quarantined graph nodes. Ownership transports coordinates;
        # it does not admit that anchor's image/pose as a training observation.
        # Point ownership remains compatible with archive/age/chunk policies.
        before = int(_gaussian_coordinate_storage(self.gaussians).shape[0])
        try:
            added = self.mapper.add_keyframe(
                self.gaussians, viewpoint, anchor_id, None, self.pipeline_params,
                holes_only=True, max_points=point_cap,
            )
        except Exception:
            finish(self, ticket, 0, failed=True)
            raise
        finish(self, ticket, added)
        self._extend_visibility(before)
        return added

    @timed_stage("mapping_other")
    def map(
        self,
        candidate_ids: Optional[Iterable[int]] = None,
        steps: int = 1,
        initialization: bool = False,
        allow_densification: bool = True,
        apply_history_window: bool = True,
        view_plan=None,
    ):
        if candidate_ids is None:
            candidate_ids = self.viewpoints.keys()
        from main.lio.lio_mapping_guard import filter_inputs
        mapping_views, candidate_ids, mapping_window = filter_inputs(
            self, self.viewpoints, candidate_ids, self.current_window,
            initialization=initialization, stage='backend_training')
        quality_kwargs = {}
        reviews = []
        quality_online = (self._training_quality_enabled() and not initialization
                          and apply_history_window and int(steps) > 0)
        if self._training_quality_enabled():
            # Retired non-keyframe payloads are unavailable even during final
            # refinement; all keyframe archives remain eligible in that pass.
            candidate_ids = [int(i) for i in candidate_ids if int(i) in self.viewpoints
                             and not getattr(self.viewpoints[int(i)], "mapping_payload_retired", False)]
            if quality_online:
                quality_candidates = self._quality_candidates(candidate_ids)
                protected = list(mapping_window)
                if self.config.get("Training", {}).get("use_dynamic_gaussians", False):
                    # The quality controller measures static reconstruction.
                    # Its static success cannot retire an object's training views.
                    protected.extend(uid for uid in quality_candidates
                        if getattr(self.viewpoints[uid], "dynamic_obj_poses", None))
                candidate_ids, reviews = self._training_quality.begin_round(
                    quality_candidates, mapping_views, protected)
                # A failed review re-enters the fair candidate rotation on the
                # next round, without exceeding this round's active-view cap.
                quality_kwargs["quality_observer"] = self._training_quality.observe
        if view_plan is not None:
            from main.dynamic.dynamic_mapping import validate_dynamic_view_plan
            candidate_ids = list(candidate_ids)
            validate_dynamic_view_plan(mapping_views, candidate_ids, steps, view_plan, self.config)
            quality_kwargs['view_plan'] = view_plan
        from main.mapping.nonkeyframe_hole_budget import begin_round, end_round
        hole_budget = (begin_round(self)
                       if allow_densification and not initialization and int(steps) > 0
                       and self.params.use_nonkeyframe_mapping
                       and self.params.use_nonkeyframe_hole_insertion
                       and self.params.nonkeyframe_insert_max_points > 0 else None)
        try:
            if reviews:
                self._review_training_quality(reviews)
            updated = self.mapper.optimize(
                self.gaussians,
                mapping_views,
                candidate_ids,
                self.pipeline_params,
                int(steps),
                self.occ_aware_visibility,
                current_window=mapping_window,
                initialized=self.initialized,
                initialization=initialization,
                post_step_geometry_callback=(
                    self._post_step_geometry_stabilization
                    if self.params.post_step_geometry_stabilization
                    else None
                ),
                allow_densification=allow_densification,
                # Quality filtering already applied the window using ALL
                # keyframes. Reapplying it to only awake keyframes would
                # incorrectly exclude non-keyframes after a sleeping anchor.
                apply_history_window=(apply_history_window and not quality_online),
                viewpoint_prepare_callback=self._prepare_viewpoint_for_mapping,
                visibility_store_callback=self._store_occ_aware_visibility,
                chunk_prepare_callback=(self._prepare_chunks if chunk_cache_enabled(self.config) else None),
                nonkeyframe_insert_callback=(
                    self._insert_nonkeyframe_holes
                    if self.params.use_nonkeyframe_mapping
                    and self.params.use_nonkeyframe_hole_insertion
                    else None
                ),
                **quality_kwargs,
            )
        finally:
            if hole_budget is not None:
                end_round(self)
            # LRU evictions happen while sampling views.  Return unused CUDA
            # caching-allocator blocks only after the mapping work is done.
            self._maintain_training_quality_cache()
            self._release_history_view_cache_blocks()
            self._refresh_history_visibility_residency()
        self.last_sent += int(steps)
        self._mapping_profile_calls += 1
        diagnostic_every = max(1, int(self.config.get('Training', {}).get('mapping_diagnostic_log_every', 100)))
        if self._mapping_profile_calls == 1 or self._mapping_profile_calls % diagnostic_every == 0:
            self._log_mapping_diagnostics()
        every = max(1, int(self.config.get("Training", {}).get("mapping_perf_log_every", 20)))
        if self._mapping_profile_calls == 1 or self._mapping_profile_calls % every == 0:
            profile = getattr(self.mapper, "last_mapping_profile", {})
            from main.mapping.gaussian_sh_schedule import settings as sh_settings
            if sh_settings(self.config) is not None:
                profile.update(sh_degree=int(self.gaussians.active_sh_degree),
                    sh_max_degree=int(self.gaussians.max_sh_degree),
                    sh_completed_rounds=int(getattr(self.mapper, "_gaussian_sh_rounds", 0)))
            Log("MappingPerf " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                         for k, v in profile.items()) + " " + memory_pressure_summary(), tag="Mapping")
            store = getattr(self, "_history_payload_store", None)
            if store is not None:
                Log("HistoryCache " + store.summary(), tag="Mapping")
            if self._training_quality_enabled():
                report = self._training_quality.summary()
                report.update(released_nonkeyframes=self._quality_released_nonkeyframes,
                              gpu_history_cached=len(self._gpu_history_view_lru),
                              gpu_history_capacity=self._history_view_cache_capacity())
                Log("TrainingQuality " + json.dumps(report), tag="Mapping")
                diagnostics = self._training_quality.diagnostics()
                diagnostics.update(mapping_call=self._mapping_profile_calls,
                                   online=quality_online)
                # Keep machine-readable diagnostics on one line even when Rich
                # wraps the surrounding human-readable performance reports.
                print("Mapping: TrainingQualityDiag " + json.dumps(
                    diagnostics, allow_nan=False, separators=(",", ":")), flush=True)
        if self.params.debug and self.mapper.last_stats:
            Log(
                f"mapping steps={int(steps)}, mean_visible={updated}, "
                f"loss={self.mapper.last_stats}",
                tag="Mapping",
            )
        return updated

    @timed_stage("pose_ba")
    def optimize_keyframe_poses(
        self,
        iterations: int,
        frames_to_optimize: Optional[int] = None,
        lr_scale: Optional[float] = None,
        reason: str = "keyframe",
    ):
        if self.use_oxts_pose:
            return {"iterations": 0.0, "views": 0.0}
        from main.lio.lio_mapping_guard import filter_inputs, enabled
        pose_views, _, pose_window = filter_inputs(
            self, self.viewpoints, self.current_window, self.current_window, stage='pose_ba')
        if enabled(self.config) and not pose_window:
            return {"iterations": 0.0, "views": 0.0}
        cache = self._chunk_cache()
        prepare = None
        if cache is not None:
            def prepare(views):
                cache.prepare(views, visibility=self.occ_aware_visibility)
        result = self.pose_ba.optimize(
            self.gaussians,
            pose_views,
            pose_window,
            self.pipeline_params,
            iterations=iterations,
            frames_to_optimize=frames_to_optimize,
            lr_scale=lr_scale,
            reason=reason,
            chunk_prepare_callback=prepare,
        )
        if self._training_quality_enabled() and result.get("iterations", 0) > 0:
            self._training_quality.invalidate(pose_window)
        return result

    def color_refinement(self):
        steps = int(self.params.refinement_iterations)
        if steps <= 0:
            return
        Log(
            f"Starting map refinement ({steps} steps, "
            "history_window=bypassed, sampling=full_history)", tag="Mapping"
        )
        self.map(self.viewpoints.keys(), steps=steps, apply_history_window=False)
        if self.save_results and self.save_dir:
            from utils.eval_utils import save_gaussians

            save_gaussians(self.gaussians, self.save_dir, "final_refined", final=True,
                           cameras=self.viewpoints, backend=self)

    @torch.no_grad()
    def _prune_gaussians_and_visibility(self, prune_mask: torch.Tensor) -> int:
        point_count = int(_gaussian_coordinate_storage(self.gaussians).shape[0])
        if (
            point_count == 0
            or prune_mask is None
            or prune_mask.numel() != point_count
        ):
            return 0
        prune_mask = prune_mask.to(
            device=_gaussian_coordinate_storage(self.gaussians).device, dtype=torch.bool
        )
        removed = int(prune_mask.sum().item())
        if removed <= 0:
            return 0
        keep_mask = ~prune_mask
        self.gaussians.prune_points(prune_mask)
        with stage(self, "visibility_prune"):
            invalidate_history_visibility(self.occ_aware_visibility, self.current_window)
            self._last_visibility_prune_index_transfers = prune_visibility_masks(
                self.occ_aware_visibility, keep_mask, point_count,
                reuse_indices=bool(self.config.get("Training", {}).get(
                    "use_history_mask_optimization", False
                )),
            )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return removed

    @torch.no_grad()
    @timed_stage("prune")
    def prune_sky_gaussians(self, frame_idx: int) -> int:
        """Score live keyframe views between mapping steps, while row identities are stable."""
        from gaussian_splatting.gaussian_renderer import render_fixed_camera
        from main.dynamic.dynamic_training import dynamic_render_context
        from main.mapping.gaussian_sky_pruning import build_sky_prune_mask

        archive = getattr(self.gaussians, "cpu_archive", None)
        if chunk_cache_enabled(self.config) or (
            isinstance(archive, dict) and torch.is_tensor(archive.get("xyz")) and len(archive["xyz"])
        ):
            # An incomplete composite can hide non-sky support from the selected views.
            Log(f"SkyPrune frame={frame_idx} skipped=incomplete_map", tag="Mapping")
            return 0
        num_views = self.params.sky_prune_num_views
        ids = sorted(uid for uid in self._quality_candidates(self.viewpoints)
                     if uid <= frame_idx and not getattr(self.viewpoints[uid], "is_mapping_nonkeyframe", False))
        recent = ids[-3*num_views:]
        if len(recent) > num_views:
            recent = [recent[round(i*(len(recent)-1)/(num_views-1))] for i in range(num_views)]
        model = self.gaussians
        background = model.get_xyz.new_full((3,), float(self.params.white_background))

        def render_probe(view, colors):
            self._prepare_viewpoint_for_mapping(view)
            with dynamic_render_context(model, view, self.config):
                return render_fixed_camera(view, model, self.pipeline_params, background, override_color=colors)

        settings = self.config.get("Backend", {}).get("Mapping", {})
        mask, stats = build_sky_prune_mask(model, [self.viewpoints[i] for i in recent], settings, render_probe)
        removed = self._prune_gaussians_and_visibility(mask)
        Log("SkyPrune " + json.dumps(dict(frame=int(frame_idx), keyframes=int(self._keyframe_count),
                                           removed=removed, **stats)), tag="Mapping")
        return removed

    @torch.no_grad()
    @timed_stage("prune")
    def prune_suppressed_gaussians(self) -> int:
        """Prune suppressed Gaussians and expired top-edge sky seeds."""

        threshold = float(self.params.opacity_prune_threshold)
        every = int(self.params.opacity_prune_every_keyframes)
        if threshold <= 0.0 or every <= 0:
            return 0
        if self._keyframe_count % every != 0:
            return 0
        prune_mask = self.gaussians.get_opacity.detach().view(-1) < threshold
        dynamic = getattr(self.gaussians, "dygs", None)
        if torch.is_tensor(dynamic) and dynamic.numel() == prune_mask.numel():
            prune_mask &= ~dynamic.to(device=prune_mask.device, dtype=torch.bool)
        delayed = getattr(self.mapper, "_delayed_top_gap_pruner", None)
        top_gap_rows = delayed.mark(self.gaussians, prune_mask) if delayed is not None else 0
        removed = self._prune_gaussians_and_visibility(prune_mask)
        if top_gap_rows:
            Log(f"DelayedTopGapPrune keyframes={self._keyframe_count} matched={top_gap_rows}",
                tag="Mapping")
        cache = self._chunk_cache()
        if cache is not None:
            removed += cache.prune_cold(lambda p: p["_opacity"].sigmoid().view(-1) < threshold)
        if removed <= 0:
            return 0
        Log(
            f"Reconstruction mask pruning removed {removed} Gaussians "
            f"(opacity_threshold={threshold:.4f}, top_gap_matches={top_gap_rows})"
            if top_gap_rows else
            f"Reconstruction mask pruning removed {removed} low-opacity Gaussians "
            f"(threshold={threshold:.4f})",
            tag="Mapping",
        )
        if self.config.get('Training', {}).get('mapping_diagnostic_enabled', False):
            from main.mapping.gaussian_map_growth_diagnostics import record_map_growth
            record_map_growth(self.mapper, self.gaussians, 'opacity_prune', removed=removed)
        return removed

    @torch.no_grad()
    @timed_stage("prune")
    def prune_by_view_contribution(self, frame_idx: int) -> int:
        """Prune using multiple views after the scheduled keyframe update.

        The paper profile tests low-contribution candidates with masked renders
        and commits only batches that pass the RGB and depth checks.

        The alternative high-error mode uses a metric-aware rasterizer to count
        pixel contributions.
        An older binary transparently uses a color-gradient, alpha*T-weighted
        contribution instead. Paging modes are skipped because their active
        GPU map is not the full scene needed for a meaningful multi-view score.
        """

        params = self.params
        keyframe_count = int(self._keyframe_count)
        if not params.use_vcp or self._vcp_unavailable:
            return 0
        if (
            keyframe_count <= params.vcp_start_keyframes
            or (
                params.vcp_end_keyframes > 0
                and keyframe_count >= params.vcp_end_keyframes
            )
            or keyframe_count % params.vcp_every_keyframes != 0
            or not self.initialized
        ):
            return 0
        if self.gaussians is None or _gaussian_coordinate_storage(self.gaussians).shape[0] == 0:
            return 0
        archive = getattr(self.gaussians, "cpu_archive", None)
        archived_count = (
            int(archive["xyz"].shape[0])
            if isinstance(archive, dict) and torch.is_tensor(archive.get("xyz"))
            else 0
        )
        if chunk_cache_enabled(self.config) or archived_count > 0:
            if not self._vcp_paging_warning:
                Log(
                    "VCP skipped: chunk cache or CPU Gaussian archive "
                    "makes the active GPU map incomplete",
                    tag="Mapping",
                )
                self._vcp_paging_warning = True
            return 0

        # Recent keyframes span about three VCP sample lengths so the selected
        # images have more baseline than adjacent frames alone.
        keyframe_ids = [
            int(uid) for uid in getattr(self, "global_keyframe_queue", [])
            if int(uid) in self.viewpoints
        ]
        if not keyframe_ids:
            keyframe_ids = [
                int(uid) for uid in self.current_window if int(uid) in self.viewpoints
            ]
        from main.lio.lio_mapping_guard import decision
        keyframe_ids = [uid for uid in keyframe_ids if decision(getattr(self, 'config', {}), self.viewpoints[uid])['allowed']]
        num_views = int(params.vcp_num_views)
        all_keyframe_ids = list(keyframe_ids)
        keyframe_ids = keyframe_ids[-max(num_views * 3, num_views):]
        if len(keyframe_ids) < 2:
            Log(f"VCP skipped: keyframes={keyframe_count} "
                f"reason=insufficient_candidate_views candidate_views={len(keyframe_ids)}",
                tag="Mapping")
            return 0
        if len(keyframe_ids) > num_views:
            keyframe_ids = [
                keyframe_ids[round(i * (len(keyframe_ids) - 1) / (num_views - 1))]
                for i in range(num_views)
            ]

        from gaussian_splatting.gaussian_renderer import render_fixed_camera as render
        from main.dynamic.dynamic_training import dynamic_render_context
        raster_render = render

        def render(view, model, pipeline, background, **kwargs):
            with dynamic_render_context(model, view, self.config):
                return raster_render(view, model, pipeline, background, **kwargs)

        if params.vcp_mode == "validated_low_contribution":
            from main.mapping.validated_vcp import prune_validated_low_contribution
            historical = [uid for uid in all_keyframe_ids if uid < min(keyframe_ids)]
            count = min(len(historical), params.vcp_history_views)
            if count:
                positions = torch.linspace(0, len(historical) - 1, count).long().tolist()
                keyframe_ids = sorted(set(keyframe_ids + [historical[i] for i in positions]))
            removed = prune_validated_low_contribution(self, frame_idx, keyframe_ids, render)
            if self.config.get('Training', {}).get('mapping_diagnostic_enabled', False):
                from main.mapping.gaussian_map_growth_diagnostics import record_map_growth
                record_map_growth(self.mapper, self.gaussians, 'vcp_prune', removed=removed)
            return removed

        if not hasattr(self, "_vcp_metric_mode"):
            self._vcp_metric_mode = "cuda_count"
        point_count = int(_gaussian_coordinate_storage(self.gaussians).shape[0])
        point_device = _gaussian_coordinate_storage(self.gaussians).device
        weighted_counts = torch.zeros(point_count, dtype=torch.float32, device=point_device)
        supporting_views = torch.zeros(point_count, dtype=torch.int16, device=point_device)
        scored_views = 0
        view_diagnostics = []
        try:
            for uid in keyframe_ids:
                viewpoint = self.viewpoints[uid]
                self._prepare_viewpoint_for_mapping(viewpoint)
                gt_image = viewpoint.original_image.to(
                    device=point_device, dtype=torch.float32
                ).clamp(0.0, 1.0)
                valid = (gt_image.sum(dim=0) > 0.01)
                grad_mask = getattr(viewpoint, "grad_mask", None)
                if grad_mask is not None:
                    valid &= torch.as_tensor(
                        grad_mask, device=point_device, dtype=torch.bool
                    ).reshape_as(valid)
                dynamic_mask = getattr(viewpoint, "dynamic_image_mask", None)
                if dynamic_mask is not None:
                    valid &= ~torch.as_tensor(
                        dynamic_mask, device=point_device, dtype=torch.bool
                    ).reshape_as(valid)
                valid_pixels = int(valid.sum().item())
                view_diag = dict(uid=int(uid), valid_pixels=valid_pixels,
                                 high_error_pixels=0, contributing_points=0, photo_loss=None)
                view_diagnostics.append(view_diag)
                if not valid_pixels:
                    view_diag['skip'] = 'no_valid_pixels'
                    continue

                rendered = render(
                    viewpoint, self.gaussians, self.pipeline_params, self.background
                )["render"]
                if params.apply_exposure:
                    rendered = (
                        torch.exp(viewpoint.exposure_a) * rendered
                        + viewpoint.exposure_b
                    )
                metric_map, photo_loss = build_high_error_metric_map(
                    rendered, gt_image, params.vcp_loss_threshold, valid
                )
                del rendered
                view_diag['high_error_pixels'] = int(metric_map.count_nonzero().item())
                view_diag['photo_loss'] = float(photo_loss.item())
                if not view_diag['high_error_pixels']:
                    view_diag['skip'] = 'no_high_error_pixels'
                    continue
                metric_counts = None
                if self._vcp_metric_mode == "cuda_count":
                    try:
                        metric_counts = render(
                            viewpoint,
                            self.gaussians,
                            self.pipeline_params,
                            self.background,
                            metric_map=metric_map,
                        )["metric_counts"]
                        if metric_counts is None or metric_counts.numel() != point_count:
                            raise RuntimeError(
                                "VCP rasterizer returned invalid metric counts"
                            )
                    except (RuntimeError, TypeError) as exc:
                        if not any(
                            marker in str(exc)
                            for marker in (
                                "VCP", "metric_map", "rasterize_gaussians"
                            )
                        ):
                            raise
                        self._vcp_metric_mode = "weighted_fallback"
                        Log(
                            "VCP: metric-map CUDA counting is unavailable; "
                            "using the existing rasterizer's color-gradient "
                            "alpha*T contribution (no rebuild required). "
                            "This is weighted coverage, not an integer pixel count.",
                            tag="Mapping",
                        )
                if self._vcp_metric_mode == "weighted_fallback":
                    metric_counts = estimate_masked_gaussian_contributions(
                        render,
                        viewpoint,
                        self.gaussians,
                        self.pipeline_params,
                        self.background,
                        metric_map,
                    )
                weighted_counts.add_(metric_counts.float() * photo_loss)
                view_diag['contributing_points'] = int((metric_counts > 0).sum().item())
                supporting_views.add_((metric_counts > 0).to(torch.int16))
                scored_views += 1
        except (RuntimeError, TypeError, ValueError) as exc:
            if self._vcp_metric_mode == "weighted_fallback":
                self._vcp_unavailable = True
                Log(
                    f"VCP weighted fallback failed and was disabled: {exc}",
                    tag="Mapping",
                )
                return 0
            raise

        import json
        if scored_views < 2:
            Log("VCP diagnostics " + json.dumps(dict(
                frame=int(frame_idx), keyframes=keyframe_count,
                skip='insufficient_scored_views', scored_views=scored_views,
                metric_mode=self._vcp_metric_mode, views=view_diagnostics)),
                tag="Mapping")
            return 0
        raw_scores = normalize_pruning_scores(weighted_counts)
        scores = raw_scores.masked_fill(supporting_views < params.vcp_min_views, 0.0)
        owner_mask = torch.ones(point_count, dtype=torch.bool, device=point_device)
        age_mask = torch.ones_like(owner_mask)
        static_mask = torch.ones_like(owner_mask)
        birth_ids = getattr(self.gaussians, "unique_kfIDs", None)
        if torch.is_tensor(birth_ids) and birth_ids.numel() == point_count:
            birth_ids = birth_ids.to(device=point_device)
            owner_mask = birth_ids >= 0
            age_mask = birth_ids <= int(frame_idx) - params.vcp_min_age_frames
        if params.vcp_static_only:
            dynamic = getattr(self.gaussians, "dygs", None)
            if torch.is_tensor(dynamic) and dynamic.numel() == point_count:
                static_mask = ~dynamic.to(device=point_device, dtype=torch.bool)
        eligible = owner_mask & age_mask & static_mask
        prune_mask = build_vcp_prune_mask(
            scores,
            self.gaussians.get_opacity.detach(),
            params.vcp_score_threshold,
            params.vcp_opacity_threshold,
            eligible,
            params.vcp_max_prune_fraction,
        )
        high_score = int((prune_mask & (scores > params.vcp_score_threshold)).sum().item())
        diagnostics = build_vcp_diagnostics(
            weighted_counts, raw_scores, scores, supporting_views,
            self.gaussians.get_opacity.detach(), owner_mask, age_mask, static_mask,
            prune_mask, params,
        )
        diagnostics.update(frame=int(frame_idx), keyframes=keyframe_count,
                           sampled_views=len(keyframe_ids), scored_views=scored_views,
                           age_max_owner_frame=int(frame_idx) - params.vcp_min_age_frames,
                           metric_mode=self._vcp_metric_mode, views=view_diagnostics)
        Log("VCP diagnostics " + json.dumps(diagnostics), tag="Mapping")
        removed = self._prune_gaussians_and_visibility(prune_mask)
        Log(
            f"VCP keyframes={keyframe_count} sampled_views={len(keyframe_ids)} "
            f"scored_views={scored_views} metric_mode={self._vcp_metric_mode} "
            f"removed={removed} "
            f"high_score={high_score} active_before={point_count}",
            tag="Mapping",
        )
        if self.config.get('Training', {}).get('mapping_diagnostic_enabled', False):
            from main.mapping.gaussian_map_growth_diagnostics import record_map_growth
            record_map_growth(self.mapper, self.gaussians, 'vcp_prune', removed=removed)
        return removed

    @torch.no_grad()
    @timed_stage("prune")
    def prune_outlier_gaussians(self, frame_idx: int) -> int:
        """Remove scale/color anomalies once per configured frame interval."""

        interval = int(self.params.outlier_prune_every_frames)
        if interval <= 0 or int(frame_idx) < interval:
            return 0
        bucket = int(frame_idx) // interval
        if bucket <= self._last_outlier_prune_bucket:
            return 0
        self._last_outlier_prune_bucket = bucket
        point_count = int(_gaussian_coordinate_storage(self.gaussians).shape[0])
        stats = {
            "scale": 0.0,
            "color": 0.0,
            "nonfinite": 0.0,
            "scale_threshold": float(self.params.outlier_scale_abs_max),
            "robust_scale": 0.0,
        }
        removed = 0
        if point_count > 0:
            prune_mask, stats = build_gaussian_outlier_mask(
                self.gaussians,
                self.params,
                current_frame=int(frame_idx),
            )
            removed = self._prune_gaussians_and_visibility(prune_mask)

        archive = getattr(self.gaussians, "cpu_archive", None)
        archived_before = 0
        archived_removed = 0
        archive_stats = {"scale": 0.0, "color": 0.0, "nonfinite": 0.0}
        if isinstance(archive, dict) and torch.is_tensor(archive.get("xyz", None)):
            archived_before = int(archive["xyz"].shape[0])
        if archived_before > 0:
            def effective_archive_dc():
                return self.gaussians._effective_features_dc_from_raw(
                    archive["features_dc"], archive.get("base_rgb", None)
                )

            archived_view = SimpleNamespace(
                _scaling=archive["scaling"],
                _features_dc=archive["features_dc"],
                _features_rest=archive["features_rest"],
                _opacity=archive["opacity"],
                get_effective_features_dc=effective_archive_dc,
                unique_kfIDs=archive.get("unique_kfIDs", None),
                dygs=archive.get("dygs", None),
            )
            archive_mask, archive_stats = build_gaussian_outlier_mask(
                archived_view,
                self.params,
                current_frame=int(frame_idx),
            )
            archived_removed = int(archive_mask.sum().item())
            if archived_removed > 0:
                keep_cpu = (~archive_mask).cpu()
                for name, value in list(archive.items()):
                    if (
                        torch.is_tensor(value)
                        and value.ndim > 0
                        and value.shape[0] == archived_before
                    ):
                        archive[name] = value[keep_cpu]
            if point_count == 0:
                stats = archive_stats

        chunk_removed = 0
        cache = self._chunk_cache()
        if cache is not None:
            def chunk_mask(payload):
                view = SimpleNamespace(**payload)
                view.get_effective_features_dc = lambda: self.gaussians._effective_features_dc_from_raw(
                    payload["_features_dc"], payload.get("_base_rgb"))
                mask, _ = build_gaussian_outlier_mask(view, self.params, current_frame=int(frame_idx))
                return mask
            chunk_removed = cache.prune_cold(chunk_mask)
        total_removed = removed + archived_removed + chunk_removed
        if self.config.get('Training', {}).get('mapping_diagnostic_enabled', False):
            from main.mapping.gaussian_map_growth_diagnostics import record_map_growth
            record_map_growth(self.mapper, self.gaussians, 'outlier_prune', removed=total_removed)
        Log(
            "Periodic Gaussian outlier pruning: "
            f"frame={int(frame_idx)}, interval={interval}, "
            f"points={point_count}->{point_count - removed}, removed={removed}, "
            f"archive={archived_before}->{archived_before - archived_removed}, "
            f"archive_removed={archived_removed}, chunk_removed={chunk_removed}, total_removed={total_removed}, "
            f"scale={int(stats['scale'] + archive_stats['scale'])}, "
            f"color={int(stats['color'] + archive_stats['color'])}, "
            f"nonfinite={int(stats['nonfinite'] + archive_stats['nonfinite'])}, "
            f"scale_threshold={stats['scale_threshold']:.4f}m, "
            f"robust_scale={stats['robust_scale']:.4f}m",
            tag="Mapping",
        )
        return total_removed

    @timed_stage("sync_other")
    def push_to_frontend(self, tag: Optional[str] = None):
        from main.dynamic.dynamic_training import render_with_dynamic_state
        sync_started = time.perf_counter()
        tag = tag or "sync_backend"
        dynamic_enabled = self.config.get("Training", {}).get("use_dynamic_gaussians", False)
        if dynamic_enabled:
            self._ensure_visibility_masks(self.current_window)
        self.last_sent = 0
        keyframes = []
        loop_packet = getattr(self, '_pending_loop_packet', None)
        sync_ids = sorted(self.viewpoints) if loop_packet is not None else self.current_window
        for frame_idx in sync_ids:
            viewpoint = self.viewpoints.get(int(frame_idx))
            if viewpoint is None:
                continue
            keyframes.append(
                (
                    int(frame_idx),
                    viewpoint.R.detach().cpu().clone(),
                    viewpoint.T.detach().cpu().clone(),
                )
            )
        cache = self._chunk_cache()
        if cache is not None:
            from gaussian_splatting.gaussian_renderer import render_fixed_camera as render
            views = [self.viewpoints[i] for i in self.current_window if i in self.viewpoints]
            prepare_started = time.perf_counter()
            with stage(self, "chunk_prepare"):
                cache.prepare(views, visibility=self.occ_aware_visibility,
                              motion_camera=views[0] if views else None)
            prepare_ms = (time.perf_counter() - prepare_started) * 1000
            snapshot_started = time.perf_counter()
            # Recalled rows have unknown visibility. Re-render window masks
            # before IPC so overlap/keyframe decisions never use stale indices.
            with stage(self, "sync_visibility_render"):
                with torch.no_grad():
                    for view in views:
                        package = render_with_dynamic_state(render, view, self.gaussians,
                            self.pipeline_params, self.background, self.config)
                        if package is not None:
                            self.occ_aware_visibility[int(view.uid)] = self._store_occ_aware_visibility(int(view.uid), package["n_touched"] > 0)
                        del package
            with stage(self, "sync_map"):
                gaussians = cache.snapshot_cpu()
            render_snapshot_ms = (time.perf_counter() - snapshot_started) * 1000
            cache.log(force=True, extra=f"sync frame={views[0].uid if views else -1} total_points={len(gaussians._xyz)}")
        else:
            with stage(self, "sync_map"):
                if self.config.get("Training", {}).get("use_gaussian_cpu_inference_snapshot", False):
                    gaussians = inference_snapshot_cpu(self.gaussians)
                else:
                    gaussians = clone_obj(self.gaussians, device="cpu")
        if dynamic_enabled and self.current_window:
            latest = self.viewpoints.get(max(self.current_window))
            if latest is not None:
                self._rebase_dynamic_view(latest)
                scale = max(float(self.config["Training"].get("dynamic_residual_time_scale", 100.0)), 1.0)
                gaussians.set_active_dynamic_obj_poses(
                    {obj_id: tuple(x.detach().cpu().clone() for x in pose)
                     for obj_id, pose in getattr(latest, "dynamic_obj_poses", {}).items()},
                    frame_time=float(latest.uid) / scale)
        if isinstance(self.occ_aware_visibility, OnDemandVisibility):
            # Normal tracking exports only window masks. Explicit historical
            # subset evaluation still receives all masks, freshly rebuilt.
            invalidate_history_visibility(self.occ_aware_visibility, self.current_window)
            full_history = cache is None and self.config.get("Results", {}).get(
                "eval_rendering_use_frontend_visible_subset", False
            )
            requested = (set(self.occ_aware_visibility) | self.occ_aware_visibility.stale
                         if full_history else self.current_window)
            self._ensure_visibility_masks(requested)
        snapshot_ready = time.perf_counter()
        visibility_started = snapshot_ready
        with stage(self, "sync_visibility"):
            if cache is not None or (
                (self.config.get("Training", {}).get("use_history_mask_optimization", False)
                 or self.config.get("Training", {}).get("use_history_mask_on_demand", False))
                and not self.config.get("Results", {}).get(
                    "eval_rendering_use_frontend_visible_subset", False
                )
            ):
                # Tracking and overlap use only the frontend window; chunk eval
                # queries its own poses. Keep historical replay masks in backend,
                # rather than cloning/sending O(history * map size) on every sync.
                visibility = snapshot_window_visibility(
                    self.occ_aware_visibility, self.current_window
                )
                if cache is not None:
                    cache.remap_visibility(visibility, self.gaussians._chunk_point_ids, gaussians._chunk_point_ids)
            else:
                # Legacy final evaluation explicitly consumes historical
                # frontend masks. Preserve that mode's full payload.
                visibility = move_obj_to_device(copy.deepcopy(dict(self.occ_aware_visibility)), "cpu")
        visibility_ms = (time.perf_counter() - visibility_started) * 1000
        self._last_visibility_sync_masks = len(visibility)
        self._last_visibility_sync_bytes = sum(v.numel() * v.element_size() for v in visibility.values() if v is not None)
        with stage(self, "sync_enqueue"):
            message = [tag, gaussians, visibility, keyframes, bool(self.initialized)]
            manager = getattr(self, '_loop_manager', None)
            metadata = {}
            if manager is not None:
                metadata.update(loop_version=int(manager.version), correction=loop_packet)
            if dynamic_enabled:
                metadata.update(self._dynamic_pose_metadata(full_history=loop_packet is not None))
            if metadata:
                message.append(metadata)
            self.frontend_queue.put(message)
            self._pending_loop_packet = None
        every = max(1, int(self.config.get("Training", {}).get("mapping_perf_log_every", 20)))
        if self._keyframe_count % every == 0:
            payload_bytes = sum(v.numel() * v.element_size() for v in vars(gaussians).values() if torch.is_tensor(v))
            Log(f"MapSnapshot points={len(gaussians._xyz)} payload_mb={payload_bytes/1024**2:.3f} "
                f"prepare_snapshot_ms={(snapshot_ready-sync_started)*1000:.3f} "
                f"visibility_mb={self._last_visibility_sync_bytes/1024**2:.3f} "
                f"cpu_direct={int(bool(cache is not None or self.config.get('Training', {}).get('use_gaussian_cpu_inference_snapshot', False)))}",
                tag="Mapping")
        if cache is not None:
            visibility_bytes = sum(v.numel() * v.element_size() for v in visibility.values() if v is not None)
            Log(f"ChunkSync frame={views[0].uid if views else -1} "
                f"prepare_ms={prepare_ms:.3f} render_snapshot_ms={render_snapshot_ms:.3f} "
                f"visibility_ms={visibility_ms:.3f} visibility_masks={len(visibility)} "
                f"visibility_mb={visibility_bytes / 1024**2:.3f} "
                f"total_host_ms={(time.perf_counter() - sync_started) * 1000:.3f}", tag="ChunkCache")

    def _handle_init(self, data):
        frame_idx, viewpoint, depth_map = int(data[1]), data[2], data[3]
        Log("Resetting map for map initialization", tag="Mapping")
        self.reset()
        viewpoint.is_mapping_nonkeyframe = False
        self.viewpoints[frame_idx] = viewpoint
        self.current_window = [frame_idx]
        self._refresh_history_view_residency()
        self._register_global_keyframe(frame_idx)
        added = self.add_keyframe(frame_idx, viewpoint, depth_map, init=True)
        if added <= 0:
            raise RuntimeError(
                "map initialization received no valid depth points; "
                "check lidar_depth, calibration, min_depth, and max_depth"
            )
        self.map(
            [frame_idx],
            steps=self.params.init_iterations,
            initialization=True,
        )
        if self.params.use_initialization_diagnostics:
            self._finish_initialization_diagnostics(frame_idx)
        from main.loop.loop_runtime import process_keyframe
        process_keyframe(self, viewpoint)
        self._keyframe_resource_stats.record(
            frame_idx, self.gaussians, self.device, getattr(viewpoint, "timestamp", None)
        )
        self._update_online_sky(frame_idx, data[4] if len(data) > 4 else None, reset=True)
        self.push_to_frontend("init")

    def _update_online_sky(self, frame_idx, mask=None, reset=False):
        from main.depth.online_sky_cleanup import OnlineSkyCleanup, online_sky_enabled

        if not online_sky_enabled(self.config):
            return
        if reset or not hasattr(self, "_online_sky_cleanup"):
            self._online_sky_cleanup = OnlineSkyCleanup(self.config)
        self._online_sky_cleanup.observe(frame_idx, mask)
        self._online_sky_cleanup.update(
            self.gaussians, self.viewpoints, self.pipeline_params, self.background,
            prepare_view=self._prepare_viewpoint_for_mapping,
        )

    def _handle_keyframe(self, data):
        frame_idx = int(data[1])
        viewpoint, current_window, depth_map = data[2], data[3], data[4]
        viewpoint.is_mapping_nonkeyframe = False
        self.viewpoints[frame_idx] = viewpoint
        self.current_window = [int(value) for value in current_window]
        if frame_idx not in self.current_window:
            self.current_window.insert(0, frame_idx)
        self._register_global_keyframe(frame_idx)
        self._refresh_history_view_residency()

        # Archive before BA/map allocation. This is more useful than waiting
        # until after mapping when CUDA may already be too full to render.
        self._maybe_archive_gaussians_to_cpu()

        initial_pose_ba = (
            self.monocular
            and not self.initialized
            and len(self.current_window) >= self.params.initialization_window_size
        )
        pose_ba_iterations = (
            self.params.initial_pose_ba_iterations
            if initial_pose_ba
            else self.params.pose_ba_iterations
        )
        frames_to_optimize = (
            self.params.initialization_window_size - 1
            if initial_pose_ba
            else self.params.pose_ba_window
        )
        add_after_pose_ba = (
            self.params.use_pose_ba
            and self.params.add_new_points_after_pose_ba
            and pose_ba_iterations > 0
        )
        if not add_after_pose_ba:
            self.add_keyframe(frame_idx, viewpoint, depth_map, init=False)

        pose_ba_stats = self.optimize_keyframe_poses(
            pose_ba_iterations,
            frames_to_optimize=frames_to_optimize,
            reason="initialization" if initial_pose_ba else "keyframe",
        )
        if add_after_pose_ba:
            self.add_keyframe(frame_idx, viewpoint, depth_map, init=False)

        # The mapper samples from all accumulated training cameras, not only
        # the local pose BA window.
        from main.dynamic.dynamic_mapping import mapping_budget, run_dynamic_mapping
        steps = mapping_budget(self.config.get('Training', {}), self.gaussians, 'keyframe')
        self.map(self.viewpoints.keys(), steps=self.params.keyframe_iterations if steps is None else steps)
        run_dynamic_mapping(self, viewpoint)
        if self.params.use_initialization_diagnostics:
            self._finish_initialization_diagnostics(frame_idx)
        self._keyframe_count += 1
        startup_count_ready = self._keyframe_count + 1 >= self.params.initialization_window_size
        if self.monocular and not self.initialized:
            from main.lio.lio_mapping_guard import enabled, decision
            if enabled(self.config):
                startup_count_ready = sum(
                    not getattr(view, 'is_mapping_nonkeyframe', False)
                    and decision(self.config, view)['allowed']
                    for view in self.viewpoints.values()
                ) >= self.params.initialization_window_size
        if self.monocular and startup_count_ready:
            pose_ba_ready = (
                self.use_oxts_pose
                or not self.params.use_pose_ba
                or self.params.initial_pose_ba_iterations <= 0
                or pose_ba_stats.get("iterations", 0.0) > 0.0
            )
            if pose_ba_ready:
                self.initialized = True
                if initial_pose_ba:
                    Log("Initialized SLAM after local pose BA", tag="Mapping")
        self.prune_outlier_gaussians(frame_idx)
        if self.initialized:
            sky_every = getattr(self.params, "sky_prune_every_keyframes", 0)
            if sky_every > 0 and self._keyframe_count % sky_every == 0:
                self.prune_sky_gaussians(frame_idx)
            self.prune_suppressed_gaussians()
            self.prune_by_view_contribution(frame_idx)
        from main.loop.loop_runtime import process_keyframe
        process_keyframe(self, viewpoint)
        self._keyframe_resource_stats.record(
            frame_idx, self.gaussians, self.device, getattr(viewpoint, "timestamp", None)
        )
        self._update_online_sky(frame_idx, data[5] if len(data) > 5 else None)
        self.push_to_frontend("keyframe")

    def _handle_nonkeyframe_mapping(self, data):
        """Cache every pose; mapping rounds independently sample training views."""
        frame_idx, viewpoint = int(data[1]), data[2]
        viewpoint.is_mapping_nonkeyframe = True
        self.viewpoints[frame_idx] = viewpoint
        topology_changed = False
        if self.config.get("Training", {}).get("use_dynamic_gaussians", False):
            topology_changed = bool(self._prepare_dynamic_nonkeyframe(viewpoint))
            if (self.config.get('Training', {}).get('use_dynamic_image_surface_completion', False)
                    and self._dynamic_enabled()):
                from main.dynamic.dynamic_nonkeyframe import _anchor_id
                anchor = _anchor_id(self, frame_idx)
                if anchor is not None:
                    topology_changed = bool(self._complete_dynamic_image_surface(
                        viewpoint, kf_id=anchor)) or topology_changed
        # Keep the BA/constraint window keyframe-only. All history stays in
        # viewpoints so process_keyframe can correct every pose on loop closure.
        self._refresh_history_view_residency()
        self._maintain_training_quality_cache()
        self._release_history_view_cache_blocks()
        if topology_changed:
            # Publish a new object's model before acknowledging its per-frame
            # pose. The frontend can then render the first observed frame.
            self.push_to_frontend('sync_backend')
        # Pose observations are small; display can use this frame's objects
        # immediately without waiting for a map snapshot from a later keyframe.
        message = ["nonkeyframe_cached", frame_idx]
        if self.config.get("Training", {}).get("use_dynamic_gaussians", False):
            message.append(self._dynamic_pose_metadata(
                frame_ids=[frame_idx], consume_pending=False))
        self.frontend_queue.put(message)

    def _handle_extra_mapping(self, data):
        steps = 1
        if len(data) >= 3:
            try:
                steps = max(1, int(data[2]))
            except (TypeError, ValueError):
                pass
        self.map(self.viewpoints.keys(), steps=steps)
        training_cfg = self.config.get("Training", {})
        if training_cfg.get("use_extra_backend_local_ba_after_mapping", False):
            self.optimize_keyframe_poses(
                int(training_cfg.get("extra_backend_local_ba_iters", 10)),
                frames_to_optimize=int(
                    training_cfg.get(
                        "extra_backend_local_ba_pose_window",
                        self.params.pose_ba_window,
                    )
                ),
                lr_scale=float(
                    training_cfg.get("extra_backend_local_ba_lr_scale", 0.5)
                ),
                reason="extra_mapping",
            )
        self._update_online_sky(int(data[1]))
        self.push_to_frontend("extra_mapping")

    @timed_stage("backend_other")
    def _handle_command(self, data) -> bool:
        with stage(self, "camera_receive"):
            restore_backend_camera_message(data, self.device)
            from main.depth.monocular_static_depth import dense_depth_enabled
            from main.depth.online_sky_cleanup import semantic_sky_enabled

            mask_index = {"init": 4, "keyframe": 5, "nonkeyframe": 4}.get(data[0])
            if mask_index is not None and (
                dense_depth_enabled(self.config) or semantic_sky_enabled(self.config)
            ):
                if len(data) <= mask_index:
                    raise ValueError(f"Missing semantic sky mask for mapping frame {data[1]}")
                data[2].semantic_sky_mask = torch.as_tensor(data[mask_index], dtype=torch.bool)
        command = data[0]
        manager = getattr(self, '_loop_manager', None)
        if manager is not None and command in ('keyframe', 'nonkeyframe'):
            if int(getattr(data[2], 'loop_pose_version', -1)) != manager.version:
                raise RuntimeError('Stale camera message rejected before backend map mutation')
        if command == "stop":
            if (getattr(self, 'save_results', False) and getattr(self, 'save_dir', None)
                    and self.config.get('Training', {}).get('use_dynamic_gaussians', False)
                    and self.config.get('Results', {}).get('save_dynamic_checkpoint', True)):
                from main.dynamic.dynamic_checkpoint import save_dynamic_scene
                save_dynamic_scene(self.gaussians, os.path.join(self.save_dir, 'dynamic_scene.pt'),
                                   backend=self, cameras=self.viewpoints)
            return False
        if command == "pause":
            self.pause = True
        elif command == "unpause":
            self.pause = False
        elif command == "color_refinement":
            self.color_refinement()
            self.push_to_frontend()
        elif command == "init":
            self._handle_init(data)
        elif command == "keyframe":
            self._handle_keyframe(data)
        elif command == "nonkeyframe":
            self._handle_nonkeyframe_mapping(data)
        elif command == "map":
            self._handle_extra_mapping(data)
        else:
            raise ValueError(f"Unsupported backend command: {command!r}")
        # VCP, statistics and visibility rebuilding can recall historical
        # cameras after map(). Enforce the idle cache limit at the IPC boundary.
        if self._training_quality_enabled():
            self._maintain_training_quality_cache()
            self._release_history_view_cache_blocks()
        return True

    def _log_mapping_diagnostics(self):
        from main.mapping.initialization_logging import emit_initialization_log
        diagnostic = getattr(self.mapper, '_mapping_diagnostics', None)
        report = diagnostic.report() if diagnostic is not None else None
        if report is not None:
            report['mapping_calls'] = self._mapping_profile_calls
            report['latest_keyframe'] = getattr(self.mapper, '_diagnostic_keyframe', None)
            emit_initialization_log('MappingDiag', report)
        growth = getattr(self.mapper, '_map_growth_diagnostics', None)
        if growth is not None:
            growth_report = growth.report(self.gaussians)
            growth_report.update(mapping_calls=self._mapping_profile_calls,
                                 latest_keyframe=getattr(self.mapper, '_diagnostic_keyframe', None))
            emit_initialization_log('GSMapGrowth', growth_report)

    def _report_pipeline_timing(self, frame, final=False):
        if final:
            self._log_mapping_diagnostics()
        if not self._stage_timer.enabled:
            return
        message = self._stage_timer.report(
            frame, final=final,
            metadata=f"keyframes={len(self.viewpoints)} masks={len(self.occ_aware_visibility)} "
            f"resident_points={len(_gaussian_coordinate_storage(self.gaussians)) if self.gaussians is not None else 0} "
            f"mask_opt={int(bool(self.config.get('Training', {}).get('use_history_mask_optimization', False)))} "
            f"mask_lazy={int(isinstance(self.occ_aware_visibility, OnDemandVisibility))} "
            f"stale_masks={len(getattr(self.occ_aware_visibility, 'stale', ()))} "
            f"mask_invalidated={getattr(self.occ_aware_visibility, 'invalidated', 0)} "
            f"mask_rebuilt={getattr(self.occ_aware_visibility, 'rebuilt', 0)} "
            f"remap_index_transfers={getattr(self.mapper, '_last_remap_index_transfers', 0)} "
            f"last_sync_masks={getattr(self, '_last_visibility_sync_masks', 0)} "
            f"last_sync_mask_mib={getattr(self, '_last_visibility_sync_bytes', 0) / 1024**2:.3f} "
            f"last_prune_index_transfers={getattr(self, '_last_visibility_prune_index_transfers', 0)}",
        )
        if message is not None:
            Log(message, tag="PipelineTiming")
            if final:
                append_terminal_summary(
                    self.save_dir,
                    "PipelineTiming:",
                    pipeline_timing_lines(message),
                )

    def run(self):
        self._stage_timer.start()
        timing_frame = 0
        # set_hyperparams runs in the parent; allocator tracing is process-local.
        self._enable_chunk_memory_history()
        torch.manual_seed(self.params.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.params.seed)
        from main.runtime.runtime_reproducibility import configure as configure_reproducibility
        configure_reproducibility(self.config, role="backend")
        try:
            while True:
                if self.backend_queue.empty():
                    if (
                        not self.pause
                        and not self.single_thread
                        and self.params.idle_iterations > 0
                        and self.current_window
                        and time.monotonic() - self._last_idle_mapping >= 0.01
                    ):
                        self.map(
                            self.viewpoints.keys(),
                            steps=self.params.idle_iterations,
                        )
                        self._last_idle_mapping = time.monotonic()
                        if self.last_sent >= 10:
                            self.push_to_frontend()
                    else:
                        time.sleep(0.01)
                    continue
                with stage(self, "camera_dequeue"):
                    data = self.backend_queue.get()
                if data[0] == "timing_report":
                    timing_frame = int(data[1])
                    self._report_pipeline_timing(timing_frame, final=bool(data[2]))
                    continue
                if not self._handle_command(data):
                    break
        except Exception:
            Log(
                "Mapping backend failed:\n" + traceback.format_exc(),
                tag="Mapping",
            )
            if chunk_cache_enabled(self.config) and not getattr(self, "_chunk_memory_failure_reported", False):
                try:
                    self._log_chunk_memory(force=True)
                except Exception as diagnostic_error:
                    Log(f"ChunkMemory diagnostic failed: {diagnostic_error}", tag="ChunkCache")
            try:
                # A failed worker must not masquerade as a normal stop and
                # trigger successful final evaluation / a misleading Done.
                self.frontend_queue.put(["backend_error", traceback.format_exc()])
            except Exception:
                pass
            raise
        finally:
            resource_stats = getattr(self, "_keyframe_resource_stats", None)
            if resource_stats is not None:
                resource_stats.finalize()
            self._report_pipeline_timing(timing_frame, final=True)
            self._clear_queue(self.backend_queue)
