"""Indexed local rendering and independent LiDAR gradients with global Adam.

Local leaves are disposable render inputs. Optimizers always own the original
Parameter objects and global moments; only active rows are read/written by an
update. Full rendering remains an automatic fallback, with the same LiDAR path.
"""
import copy
import inspect
import time
import types
from collections import Counter, deque, OrderedDict

import torch

from main.mapping.gaussian_chunk_cache import PARAMETERS, ROW_ATTRS, CPU_ATTRS
from main.mapping.gaussian_spatial_index import GaussianSpatialIndex, camera_signature
from main.runtime.stage_timing import stage
from main.mapping.mapping_diagnostics import MappingDiagnostics, span as diagnostic_span, count as diagnostic_count
from main.mapping.visibility_utils import OnDemandVisibility
from main.mapping.nonkeyframe_training_coverage import record_mapping_success, finish_coverage_round
from main.mapping.gaussian_sh_schedule import record_step
from main.mapping.gaussian_local_training import expand_visibility
from main.dynamic.dynamic_training import (render_static_training_state, render_with_dynamic_state, zero_dynamic_residual_grads,
                               step_dynamic_residual)

# These buffers are updated directly on the global model, never copied into a
# local view. Remaining metadata is read-only for rendering/dynamic transforms.
_NO_LEAF_COPY = {'xyz_gradient_accum', 'denom', 'max_radii2D', 'n_obs',
                 'densified_once', 'surface_merged_once', '_chunk_point_ids'}


def local_leaf_view(model, ids, reuse=None, *, render_only=False):
    from main.dynamic.dynamic_canonical import ensure_canonical_parameter
    ensure_canonical_parameter(model)
    for name in ('_dynamic_recovery_mlps', '_dynamic_recovery_started', '_dynamic_recovery_latest_real_uid'):
        model.__dict__.setdefault(name, {})
    count = len(model._xyz)
    view = copy.copy(model) if reuse is None else reuse
    cpu_ids = None
    moved = 0
    dynamic_enabled = (getattr(model, 'config', None) or {}).get('Training', {}).get('use_dynamic_gaussians', False)
    for name in ROW_ATTRS:
        if (render_only and name in CPU_ATTRS and not dynamic_enabled
                and getattr(model, 'active_dynamic_obj_poses', None) is None):
            # Static rasterization consumes no CPU ownership/dynamic metadata.
            # Keep empty tensors for model accessors' shape guards; do not copy
            # K GPU indices to CPU and gather unused per-point metadata.
            value = getattr(model, name, None)
            setattr(view, name, value[:0] if torch.is_tensor(value) and value.ndim else None)
            continue
        if name in _NO_LEAF_COPY:
            setattr(view, name, None)
            continue
        value = getattr(model, name, None)
        if not torch.is_tensor(value) or value.ndim == 0 or len(value) != count:
            continue
        rows = ids
        if value.device != ids.device:
            if cpu_ids is None:
                cpu_ids = ids.to(value.device)
            rows = cpu_ids
        old = getattr(view, name, None)
        selected = value.detach().index_select(0, rows)
        if (reuse is not None and torch.is_tensor(old) and old.shape == selected.shape
                and old.device == selected.device and old.dtype == selected.dtype):
            with torch.no_grad():
                old.copy_(selected)
            old.grad = None
        else:
            setattr(view, name, torch.nn.Parameter(selected, requires_grad=value.requires_grad)
                    if isinstance(value, torch.nn.Parameter) else selected)
        moved += selected.numel() * selected.element_size()
    for name, value in vars(model).items():
        if isinstance(value, types.MethodType) and value.__self__ is model:
            setattr(view, name, types.MethodType(value.__func__, view))
    # Reused leaves keep the global network, but must refresh per-view state.
    # The independent network optimizer remains owned by the global model.
    for name in ('dynamic_residual_mlp', 'active_dynamic_obj_poses', 'active_dynamic_time',
                 '_dynamic_recovery_mlps', '_dynamic_recovery_started',
                 '_dynamic_recovery_latest_real_uid',
                 '_training_frozen_dynamic_obj_ids'):
        if hasattr(model, name):
            setattr(view, name, getattr(model, name))
    for name in ('active_sh_degree', 'max_sh_degree'):
        if hasattr(model, name):
            setattr(view, name, getattr(model, name))
    view.optimizer = view.xyz_optimizer = view.dynamic_residual_optimizer = None
    view._chunk_cache = None
    view._indexed_leaf_bytes = moved
    return view


def _source_ids(ids, mask):
    local = torch.nonzero(mask.bool()).flatten()
    return local, (local if ids is None else ids[local])


def _geometry_signature(model):
    """Cheap host metadata distinguishing external edits from known Adam work."""
    parameters = tuple((id(value), value._version, tuple(value.shape))
                       if torch.is_tensor(value) else None
                       for value in (getattr(model, name, None)
                                     for name in ('_xyz', '_scaling', '_opacity', '_rotation')))
    return parameters, int(getattr(model, 'loop_map_version', 0))


def _geometry_repair_callback(callback):
    """Adapt legacy stage-only callbacks without swallowing callback failures."""
    if callback is None:
        return lambda stage_name, updated_ids: 0
    try:
        parameters = inspect.signature(callback).parameters
        row_parameter = parameters.get('updated_ids')
        accepts_rows = ((row_parameter is not None and row_parameter.kind != inspect.Parameter.POSITIONAL_ONLY)
                        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()))
    except (TypeError, ValueError):
        accepts_rows = False
    if accepts_rows:
        return lambda stage_name, updated_ids: callback(stage_name, updated_ids=updated_ids)
    # The original API is a full-map callback. Its returned dirty-row contract
    # still controls the conservative spatial invalidation in runtime.repair.
    return lambda stage_name, updated_ids: callback(stage_name)


@torch.no_grad()
def apply_sources(model, sources, lr_scales=None, freeze_geometry=False, *, _unique_ids_proven=False):
    """Sum overlapping image/constraint gradients, then advance each clock ONCE.

    sources = [(global_ids_or_None, leaf_model_or_global_model, active_mask)].
    Missing gradients differ from present zero gradients, as in ordinary Adam.
    """
    from main.dynamic.dynamic_recovery_freeze import recovery_rows
    from main.dynamic.dynamic_canonical import ensure_canonical_parameter
    ensure_canonical_parameter(model)
    filtered = []
    global_frozen = None
    for rows, leaf, mask in sources:
        ensure_canonical_parameter(leaf)
        frozen = recovery_rows(leaf, training=True)
        if frozen is not None:
            if global_frozen is None:
                global_frozen = torch.zeros(len(model._xyz), dtype=torch.bool, device=model._xyz.device)
            mask = mask.bool() & ~frozen.to(mask.device)
            if rows is None:
                global_frozen |= frozen.to(global_frozen.device)
            else:
                global_frozen[rows[frozen.to(rows.device)]] = True
        filtered.append((rows, leaf, mask))
    sources = filtered
    with diagnostic_span('adam.source_ids'):
        selections = [_source_ids(rows, mask) for rows, _, mask in sources]
        active = [global_rows for _, global_rows in selections]
        ids = (active[0] if len(active) == 1 else torch.unique(torch.cat(active), sorted=True)) if active else torch.empty(0, dtype=torch.long, device=model._xyz.device)
    if freeze_geometry and hasattr(model, 'freeze_lidar_nonvisible_fill_geometry_grads'):
        # This also clears moments on frozen global fill rows, matching legacy.
        model.freeze_lidar_nonvisible_fill_geometry_grads()
        if model.config.get('Training', {}).get('freeze_lidar_nonvisible_fill_geometry', False):
            for _, leaf, _ in sources:
                mask = leaf.unique_kfIDs.to(leaf._xyz.device) < 0
                for name in ('_xyz', '_scaling', '_rotation'):
                    grad = getattr(leaf, name).grad
                    if grad is not None:
                        grad[mask] = 0
    optimizers = [o for o in (getattr(model, 'optimizer', None), getattr(model, 'xyz_optimizer', None)) if o is not None]
    if optimizers and global_frozen is not None and not bool(global_frozen.any()):
        global_frozen = None
    for optimizer in optimizers:
        optimizer._recovery_frozen_mask = global_frozen
    # This proof is supplied only by optimize_indexed below: spatial-index
    # rows partition arange(N), plans add only disjoint/unique rows; constraint
    # rows are nonzero(mask) followed by no-replacement sampling/filtering.
    # Bool sub-selection preserves uniqueness, and joint sources use unique().
    trusted = (_unique_ids_proven is True
               and all(mask.ndim == 1 and len(mask) == len(leaf._xyz)
                       and (rows is None or (rows.ndim == 1 and len(rows) == len(mask)))
                       for rows, leaf, mask in sources))
    def step_rows(optimizer, gradients):
        kwargs = ({'_unique_indices_proven': True}
                  if trusted and getattr(optimizer, '_exact_cuda', False) else {})
        return optimizer.step_rows(ids, gradients, lr_scales=lr_scales,
                                   check_indices=False, **kwargs)['state_parameter_bytes']
    # Global-render fallback already has ordinary global gradients. Do not
    # gather them a second time just to call the indexed API.
    if len(sources) == 1 and sources[0][0] is None and lr_scales is None:
        model.set_optimizer_visibility(sources[0][2], len(model._xyz))
        moved = 0
        for optimizer in optimizers:
            with diagnostic_span('adam.full_sparse_step'):
                optimizer.step()
            for group in optimizer.param_groups:
                p = group['params'][0]
                if p.grad is not None:
                    moved += 6 * len(ids) * p[0].numel() * p.element_size() if len(p) else 0
        model.clear_optimizer_visibility()
    elif len(sources) == 1:
        _, leaf, _ = sources[0]
        with diagnostic_span('adam.local_gradient_gather'):
            selected, _ = selections[0]
            gradients = {key: (None if getattr(leaf, attr).grad is None
                              else getattr(leaf, attr).grad.index_select(0, selected))
                         for key, attr in PARAMETERS.items()}
        with diagnostic_span('adam.indexed_step'):
            moved = sum(step_rows(o, gradients) for o in optimizers)
    else:
        indexed_sources = []
        for source_ids, leaf, _ in sources:
            local_rows = destination = None
            if source_ids is not None and len(ids):
                # Every parameter uses the same source-to-global row mapping.
                positions = torch.searchsorted(ids, source_ids)
                keep = positions < len(ids)
                keep &= ids[positions.clamp_max(len(ids) - 1)] == source_ids
                local_rows = torch.nonzero(keep).flatten()
                destination = positions.index_select(0, local_rows)
            indexed_sources.append((leaf, local_rows, destination))
        gradients = {}
        for key, attr in PARAMETERS.items():
            accum = None
            for leaf, local_rows, destination in indexed_sources:
                grad = getattr(leaf, attr).grad
                if grad is None:
                    continue
                if accum is None:
                    accum = grad.new_zeros((len(ids),) + grad.shape[1:])
                if not len(ids):
                    continue
                if local_rows is None:
                    accum.add_(grad.index_select(0, ids))
                else:
                    accum.index_add_(0, destination, grad.index_select(0, local_rows))
            gradients[key] = accum
        with diagnostic_span('adam.indexed_step'):
            moved = sum(step_rows(o, gradients) for o in optimizers)
    diagnostic_count(adam_active_rows=len(ids), adam_state_parameter_bytes=moved)
    for _, leaf, _ in sources:
        for attr in PARAMETERS.values():
            getattr(leaf, attr).grad = None
    return ids, moved


class IndexedPolicy:
    """Conservative ratio gate plus measured, bucketed full/local probes.

    GPU events are read only after query() says complete; no per-step CUDA
    synchronization is introduced. Timings include selection/leaf/update work.
    """
    def __init__(self, training):
        self.training = training
        self.costs = {}
        self.pending = deque()
        self.decisions = Counter()
        self.cooldowns = OrderedDict()
        self.tick = 0
        self.last_cooldown_reason = None

    def skip_query(self, view_key):
        """Return the measured workload key during bounded full-mode cooldown.

        Keys include camera pose/intrinsics and a map-size bucket. Rendering is
        full during cooldown, so changed geometry cannot cause missed points.
        Revisit count and global age both bound how long a decision survives.
        """
        self.tick += 1
        self.last_cooldown_reason = None
        if not self.training.get('mapping_indexed_auto', True):
            return None
        entry = self.cooldowns.pop(view_key, None)
        if entry is None:
            return None
        key, left, deadline, reason = entry
        if left <= 0 or self.tick >= deadline:
            return None
        self.cooldowns[view_key] = (key, left-1, deadline, reason)
        self.last_cooldown_reason = reason
        return key

    def remember_full(self, view_key, workload_key, reason):
        if reason not in ('candidate_ratio', 'measured_full'):
            return  # Never suppress calibration or explicit probes.
        count = max(0, int(self.training.get('mapping_indexed_full_cooldown_steps', 8)))
        if not count:
            return
        self.cooldowns[view_key] = (workload_key, count, self.tick + 512, reason)
        self.cooldowns.move_to_end(view_key)
        while len(self.cooldowns) > 4096:
            self.cooldowns.popitem(last=False)

    def drain(self):
        while self.pending and self.pending[0][2].query():
            key, start, end, mode = self.pending.popleft()
            self.observe(key, mode, start.elapsed_time(end))

    def observe(self, key, mode, milliseconds):
        old, n = self.costs.get((key, mode), (milliseconds, 0))
        self.costs[key, mode] = (.8 * old + .2 * milliseconds, n + 1)

    def choose(self, key, ratio):
        self.drain()
        if not self.training.get('mapping_indexed_auto', True):
            return True, 'forced'
        if ratio > float(self.training.get('mapping_indexed_max_ratio', .35)):
            return False, 'candidate_ratio'
        self.decisions[key] += 1
        tick = self.decisions[key]
        local, nl = self.costs.get((key, 'local'), (0., 0))
        full, nf = self.costs.get((key, 'full'), (0., 0))
        if min(nl, nf) < 2:
            use = tick % 2 == 1
            return use, 'warmup_local' if use else 'warmup_full'
        every = max(2, int(self.training.get('mapping_indexed_probe_every', 32)))
        prefer_local = local < full * float(self.training.get('mapping_indexed_min_speedup_ratio', .95))
        use = not prefer_local if tick % every == 0 else prefer_local
        return use, ('probe_local' if use else 'probe_full') if tick % every == 0 else ('measured_local' if use else 'measured_full')


class IndexedRuntime:
    def __init__(self, model, training):
        self.model_id = id(model)
        self.index = GaussianSpatialIndex(training)
        self.policy = IndexedPolicy(training)
        self.training = training
        self.geometry_signature = None
        self.clear_plan()

    def clear_plan(self):
        self.plan = {}
        self.rows = self.leaf = None
        self.last_reused = False
        self.plan_dirty = []
        self.plan_epoch = None

    def repair(self, model, updated_ids, change, counters, defer=False):
        if isinstance(change, dict):
            for name in ('scale_rows', 'opacity_rows', 'rotation_rows',
                         'scale_actual_changed_rows', 'scale_roundoff_only_rows'):
                counters['repair_' + name] += int(change.get(name, 0))
            counters['repair_scanned_rows'] += int(change.get('scanned_rows', 0))
            counters['repair_full_scans'] += int(change.get('full_scan', False))
            dirty = change['spatial_rows']
            counters['repair_spatial_rows'] += len(dirty)
            if len(dirty):
                # Bounds min/max and the pending boolean mask accept duplicate
                # IDs; avoid sorting all visible optimizer rows just to merge.
                updated_ids = torch.cat((updated_ids, dirty.to(updated_ids.device)))
                # Photo Adam rows already belong to the render union. Joint
                # and independent LiDAR updates clear their plans below. Only
                # global repairs can introduce otherwise unselected points.
                if self.rows is not None and not defer:
                    self.plan_dirty.append(dirty.detach().to(self.rows.device))
        elif change is None or change:
            # Unknown callback contracts retain the conservative fallback.
            self.index.invalidate('repair_unknown')
            self.clear_plan()
            counters['repair_unknown_invalidations'] += 1
        if defer:
            self.index.defer_updated(model, updated_ids)
            self.clear_plan()
            counters['bounds_deferred_updates'] += 1
        else:
            self.index.updated(model, updated_ids)

    def _repair_plan(self, model, view, counters):
        if not self.plan_dirty:
            return True
        dirty = torch.unique(torch.cat(self.plan_dirty), sorted=True)
        positions = torch.searchsorted(self.rows, dirty)
        covered = positions < len(self.rows)
        if len(self.rows):
            covered &= self.rows[positions.clamp_max(len(self.rows)-1)] == dirty
        outside = dirty[~covered]
        counters['plan_repair_checks'] += 1
        counters['plan_repair_tested_rows'] += len(outside)
        added = self.index.filter_rows(model, view, outside) if len(outside) else outside
        growth = max(1., float(self.training.get('mapping_indexed_reuse_growth', 1.15)))
        size = len(self.rows) + len(added)
        max_ratio = float(self.training.get('mapping_indexed_max_ratio', .35))
        if (size > max(1, len(self.rows)) * growth or
                (self.training.get('mapping_indexed_auto', True) and size/max(1, len(model._xyz)) > max_ratio)):
            counters['plan_repair_resets'] += 1
            return False  # Requery current view instead of keeping a large union.
        if len(added):
            self.rows = torch.sort(torch.cat((self.rows, added))).values
            counters['plan_repair_expansions'] += 1
            counters['plan_repair_added_rows'] += len(added)
        counters['plan_repair_preserved'] += 1
        # Off-plan rows outside this view may enter a later planned view.
        self.plan_dirty = [outside] if len(outside) else []
        return True

    def select(self, model, selected, local_step, counters=None):
        """Get current candidates; do not query future views before selection."""
        counters = Counter() if counters is None else counters
        view = selected[local_step]
        if (self.index.valid(model) and local_step in self.plan and
                self.plan_epoch == self.index.epoch and
                self.plan[local_step] == camera_signature(view)):
            if self._repair_plan(model, view, counters):
                self.last_reused = True
                return self.rows
        self.clear_plan()
        rows = self.index.query(model, view)
        self.plan[local_step] = camera_signature(view)
        self.plan_epoch = self.index.epoch
        self.rows = rows
        return rows

    def plan_future(self, model, selected, local_step, counters):
        """Extend only an accepted local step, without expanding reused plans."""
        if self.last_reused:
            return self.rows
        view, rows = selected[local_step], self.rows
        limit = max(1, int(self.training.get('mapping_indexed_reuse_steps', 2)))
        growth = max(1., float(self.training.get('mapping_indexed_reuse_growth', 1.15)))
        auto = self.training.get('mapping_indexed_auto', True)
        max_ratio = float(self.training.get('mapping_indexed_max_ratio', .35))
        for offset in range(local_step + 1, min(len(selected), local_step + limit)):
            nxt = selected[offset]
            if getattr(nxt, 'is_mapping_nonkeyframe', False):
                break
            if camera_signature(nxt) == camera_signature(view):
                union = rows
            else:
                counters['lookahead_queries'] += 1
                other = self.index.query(model, nxt)
                union = torch.unique(torch.cat((rows, other)), sorted=True)
            if (len(union) > max(1, len(rows)) * growth or
                    (auto and len(union)/max(1, len(model._xyz)) > max_ratio)):
                counters['lookahead_rejected_views'] += 1
                break
            counters['lookahead_accepted_views'] += 1
            counters['lookahead_added_points'] += len(union)-len(rows)
            rows = union
            self.plan[offset] = camera_signature(nxt)
        self.rows = rows
        return rows


def optimize_indexed(mapper, model, viewpoints, candidate_ids, pipeline_params, steps, visibility,
                     current_window=None, initialized=True, initialization=False,
                     post_step_geometry_callback=None, allow_densification=True,
                     viewpoint_prepare_callback=None, visibility_store_callback=None,
                     chunk_prepare_callback=None, apply_history_window=True,
                     nonkeyframe_insert_callback=None, quality_observer=None, view_plan=None,
                     semantic_sky_training=False, monocular_depth_training=False):
    training_kwargs = {"semantic_sky_training": True} if semantic_sky_training else {}
    if monocular_depth_training:
        training_kwargs["monocular_depth_training"] = True
    explicit_ids = None
    if view_plan is not None:
        from main.dynamic.dynamic_mapping import validate_dynamic_view_plan
        candidate_ids = list(candidate_ids)
        explicit_ids = validate_dynamic_view_plan(viewpoints, candidate_ids, steps, view_plan, mapper.config)
    from gaussian_splatting.gaussian_renderer import render_fixed_camera as render
    from utils.logging_utils import Log
    cfg = mapper.config.get('Training', {})
    # Separate budgets let routine RGB/depth background updates use the cheaper
    # static renderer while reserving joint visibility supervision for vehicle
    # replay and a rotating fraction of ordinary training steps.
    from main.dynamic.dynamic_mapping import mapping_budget
    photo_stride = mapping_budget(cfg, model, 'joint_stride')
    if photo_stride is None:
        photo_stride = int(cfg.get('dynamic_joint_ordinary_stride', 1))
    if photo_stride < 1:
        raise ValueError('dynamic_joint_ordinary_stride must be positive')
    interleave_background = (bool(cfg.get('use_dynamic_gaussians', False)) and photo_stride > 1
                             and view_plan is None and not initialization and allow_densification
                             and mapper.params.masked_training
                             and bool(cfg.get('use_dynamic_mask_for_mapping', False)))
    for optimizer in mapper._point_optimizers(model):
        if not hasattr(optimizer, 'step_rows'):
            raise ValueError('Indexed training requires SparseGaussianAdam.step_rows')
        if any(g.get('name') not in PARAMETERS for g in optimizer.param_groups):
            raise ValueError('Unsupported indexed Gaussian optimizer group')
    runtime = getattr(mapper, '_indexed_runtime', None)
    if runtime is None or runtime.model_id != id(model):
        runtime = mapper._indexed_runtime = IndexedRuntime(model, cfg)
    diagnostic = getattr(mapper, '_mapping_diagnostics', None)
    if diagnostic is None:
        diagnostic = mapper._mapping_diagnostics = MappingDiagnostics(cfg)
    diagnostic_before = diagnostic.sampled
    runtime.clear_plan()  # Local step indices restart at each mapping call.
    selected = ([viewpoints[uid] for uid in explicit_ids] if explicit_ids is not None else
        mapper.choose_viewpoints(viewpoints, candidate_ids, int(steps), apply_history_window))
    if not selected:
        return 0
    newest = max((int(v.uid) for v in selected
                  if not getattr(v, 'is_mapping_nonkeyframe', False)), default=None)
    newest_supervised = False
    sync = bool(cfg.get('mapping_timing_sync', False)) and model._xyz.is_cuda
    if sync:
        torch.cuda.synchronize(model._xyz.device)
    started = time.perf_counter()
    counters = Counter({k: 0 for k in ('steps', 'local_steps', 'full_steps', 'candidate_reused_steps',
        'candidate_points', 'render_points', 'render_points_max', 'visible_points', 'resident_points',
        'resident_point_steps', 'adam_active_points', 'adam_steps', 'state_parameter_bytes',
        'leaf_bytes', 'lidar_leaf_points', 'lidar_active_points', 'lidar_scan_points', 'lidar_candidate_points',
        'history_masks_skipped', 'candidate_query_skipped_steps', 'candidate_observed_steps',
        'repair_scale_rows', 'repair_opacity_rows', 'repair_rotation_rows', 'repair_spatial_rows',
        'repair_scale_actual_changed_rows', 'repair_scale_roundoff_only_rows',
        'repair_scanned_rows', 'repair_full_scans',
        'plan_repair_resets', 'repair_unknown_invalidations', 'bounds_deferred_updates',
        'plan_repair_checks', 'plan_repair_tested_rows', 'plan_repair_preserved',
        'plan_repair_expansions', 'plan_repair_added_rows',
        'lookahead_queries', 'lookahead_accepted_views', 'lookahead_rejected_views',
        'lookahead_added_points', 'lookahead_skipped_steps')})
    reasons = Counter()
    inserted = set()
    visible_total = 0
    last_stats = {}
    rebuild_before, append_before = runtime.index.rebuilds, runtime.index.append_updates
    query_before = runtime.index.queries
    coarse_before, fine_before = runtime.index.coarse_total, runtime.index.fine_total
    rebuild_ms_before = runtime.index.rebuild_host_ms
    rebuild_reasons_before = runtime.index.rebuild_reasons.copy()
    deferred_before = (runtime.index.deferred_updates, runtime.index.deferred_flushes,
                       runtime.index.deferred_rows, runtime.index.deferred_host_ms)
    key = None
    skip_query = False
    can_local = not (cfg.get('use_mapping_dropgaussian_for_nonvisible', False)
                     or int(getattr(model, 'active_sg_degree', 0)) > 0)
    geometry_callback = _geometry_repair_callback(post_step_geometry_callback)

    def repair(stage_name, updated_ids, external_change):
        # Full-render fallback still uses sparse Adam, so its active IDs are
        # just as precise as local-render IDs. Unknown edits request full work.
        changed = geometry_callback(stage_name, None if external_change else updated_ids)
        with stage(mapper, 'indexed_bounds'):
            runtime.repair(model, updated_ids, changed, counters, defer=skip_query)
        runtime.geometry_signature = _geometry_signature(model)

    def constraint(kind, view):
        if view is None:
            return None
        # Constraint views may be outside the render history LRU.
        if viewpoint_prepare_callback is not None:
            viewpoint_prepare_callback(view)
        with stage(mapper, 'indexed_lidar'):
            counters['lidar_scan_points'] += len(model._xyz)
            fn = (mapper.lidar_constraints.free_space_loss if kind == 'free'
                  else mapper.lidar_constraints.surface_plane_loss if kind == 'surface'
                  else mapper.lidar_constraints.stochastic_solid_loss)
            kwargs = {} if kind == 'free' else {'initialized': initialized}
            if kind == 'monocular':
                kwargs.update(
                    monocular_rays=(view.monocular_depth_indices, view.monocular_depth_targets),
                    sampling_seed=int(mapper.iteration) + 1_000_003 * int(view.uid),
                )
            result = fn(model, view, current_window,
                        indexed_factory=lambda ids: local_leaf_view(model, ids), **kwargs)
        if result.local_model is not None:
            counters['lidar_leaf_points'] += len(result.global_ids)
            counters['leaf_bytes'] += result.local_model._indexed_leaf_bytes
        counters['lidar_candidate_points'] += int(result.stats.get('free_space_candidates',
            result.stats.get('stochastic_candidates', result.stats.get('surface_plane_candidates', 0))))
        return result

    try:
        for local_step, view in enumerate(selected):
            if viewpoint_prepare_callback is not None:
                viewpoint_prepare_callback(view)
            mapper.iteration += 1
            free, stochastic = mapper._lidar_step_views(view, viewpoints, current_window, local_step, initialization)
            if chunk_prepare_callback is not None:
                runtime.clear_plan()
                chunk_prepare_callback(view, selected[local_step+1:local_step+2],
                    constraint_views=(() if free is None else (free,)),
                    stochastic_views=(() if stochastic is None else (stochastic,)))
            if (allow_densification and nonkeyframe_insert_callback is not None
                    and getattr(view, 'is_mapping_nonkeyframe', False) and int(view.uid) not in inserted):
                runtime.clear_plan()
                # add_keyframe gives the index its explicit append notification.
                nonkeyframe_insert_callback(view)
                inserted.add(int(view.uid))
            if not len(model._xyz):
                mapper.iteration -= 1
                continue
            geometry_before = _geometry_signature(model)
            geometry_external = runtime.geometry_signature != geometry_before
            if (runtime.geometry_signature is not None
                    and runtime.geometry_signature[1] != geometry_before[1]):
                # A loop correction may use .data writes, which do not advance
                # Tensor._version. Its explicit map version covers that case.
                runtime.index.invalidate('loop_geometry')
                runtime.clear_plan()
            with diagnostic.step(model._xyz.device, len(model._xyz), view.uid,
                                 lidar_schedule=(free is not None, stochastic is not None)) as sample:
                mapper._zero_point_grads(model)
                zero_dynamic_residual_grads(model)
                if model._xyz.is_cuda:
                    event_start = torch.cuda.Event(enable_timing=True)
                    event_end = torch.cuda.Event(enable_timing=True)
                    event_start.record()
                else:
                    step_start = time.perf_counter()
                view_key = (camera_signature(view), len(model._xyz)//250000, bool(free), bool(stochastic))
                cached_key = runtime.policy.skip_query(view_key) if can_local else None
                skip_query = cached_key is not None
                if skip_query:
                    rows, key = None, cached_key
                    use_local, reason = False, 'full_cooldown'
                    counters['candidate_query_skipped_steps'] += 1
                else:
                    with stage(mapper, 'indexed_query'):
                        rows = runtime.select(model, selected, local_step, counters) if can_local else None
                    ratio = len(rows) / len(model._xyz) if rows is not None else 1.
                    key = (len(model._xyz)//250000, view.image_width, view.image_height,
                           int(ratio*10), bool(free), bool(stochastic))
                    use_local, reason = runtime.policy.choose(key, ratio) if rows is not None and len(rows) else (False, 'unsupported_or_empty')
                    if rows is not None:
                        counters['candidate_points'] += len(rows)
                        counters['candidate_observed_steps'] += 1
                    if not use_local:
                        runtime.policy.remember_full(view_key, key, reason)
                if sample is not None:
                    sample.mode = 'local' if use_local else ('full_cooldown' if skip_query else 'full_query')
                    sample.reason = reason
                    if skip_query:
                        sample.reason += ':' + (runtime.policy.last_cooldown_reason or 'unknown')
                    sample.image_shape = (view.image_width, view.image_height)
                    sample.counts.update(candidate_rows=0 if rows is None else len(rows))
                reasons[reason] += 1
                observed_candidates = None if rows is None else len(rows)
                decision_origin = runtime.policy.last_cooldown_reason if skip_query else reason
                if reason == 'unsupported_or_empty':
                    decision_origin = ('dropgaussian_nonvisible' if cfg.get('use_mapping_dropgaussian_for_nonvisible', False)
                                       else 'active_sg_degree' if int(getattr(model, 'active_sg_degree', 0)) > 0
                                       else 'empty_candidates')
                if use_local:
                    densify_due = (allow_densification and mapper.clone_split.params.use_clone_split
                                   and mapper.iteration % mapper.clone_split.params.clone_split_every_iterations == 0)
                    if chunk_prepare_callback is None and free is None and stochastic is None and not densify_due:
                        with stage(mapper, 'indexed_lookahead'):
                            extended = runtime.plan_future(model, selected, local_step, counters)
                        counters['candidate_points'] += len(extended)-len(rows)
                        rows = extended
                    else:
                        # These operations can invalidate the plan during this step.
                        counters['lookahead_skipped_steps'] += 1
                    with stage(mapper, 'indexed_leaves'):
                        train_model = local_leaf_view(model, rows, runtime.leaf if runtime.last_reused else None, render_only=True)
                        runtime.leaf = train_model
                    render_ids = rows
                    counters['leaf_bytes'] += train_model._indexed_leaf_bytes
                    counters['candidate_reused_steps'] += int(runtime.last_reused)
                    counters['local_steps'] += 1
                else:
                    train_model, render_ids = model, None
                    runtime.clear_plan()
                    counters['full_steps'] += 1
                counters['steps'] += 1
                counters['resident_points'] = max(counters['resident_points'], len(model._xyz))
                counters['resident_point_steps'] += len(model._xyz)
                counters['render_points'] += len(train_model._xyz)
                counters['render_points_max'] = max(counters['render_points_max'], len(train_model._xyz))
                decision = diagnostic.decision(
                    points=len(model._xyz), render_points=len(train_model._xyz),
                    candidate_points=observed_candidates,
                    local=use_local, reason=reason,
                    origin=decision_origin,
                    nonkeyframe=bool(getattr(view, 'is_mapping_nonkeyframe', False)),
                    local_cost=runtime.policy.costs.get((key, 'local')),
                    full_cost=runtime.policy.costs.get((key, 'full')),
                    ratio_threshold=float(cfg.get('mapping_indexed_max_ratio', .35)),
                    speedup_threshold=float(cfg.get('mapping_indexed_min_speedup_ratio', .95)))
                exposure = None
                if mapper.params.apply_exposure:
                    exposure = mapper.exposure_optimizers.get(int(view.uid))
                    if exposure is None:
                        exposure = mapper.exposure_optimizers[int(view.uid)] = torch.optim.Adam(
                            [view.exposure_a, view.exposure_b], lr=mapper.params.exposure_lr)
                with stage(mapper, 'train_render'):
                    background = mapper._background(train_model._xyz)
                    joint = (not interleave_background or (mapper.iteration + int(view.uid)) % photo_stride == 0
                             or (int(view.uid) == newest and not newest_supervised))
                    if not joint:
                        counters['background_only_steps'] += 1
                        package = render_static_training_state(
                            render, view, train_model, pipeline_params, background)
                    else:
                        newest_supervised |= int(view.uid) == newest
                        if cfg.get('use_dynamic_gaussians', False):
                            counters['joint_vehicle_steps'] += 1
                        package = render_with_dynamic_state(
                            render, view, train_model, pipeline_params,
                            background, mapper.config, training=True)
                if package is None:
                    diagnostic.outcome(decision, 'render_failed')
                    runtime.clear_plan()
                    if quality_observer is not None:
                        # Invalidate any stale good evidence without training credit.
                        quality_observer(int(view.uid), {
                            "quality_failure_reason": "render_failed",
                        })
                    continue
                visible = package['visibility_filter'].bool()
                with stage(mapper, 'train_loss'):
                    loss, last_stats = mapper._mapping_loss(
                        package, view, training_observation=quality_observer is not None,
                        **training_kwargs)
                sources = [(render_ids, train_model, visible)]
                modes = [('free', free, bool(cfg.get('lidar_ray_free_space_separate_step', True)), float(cfg.get('lidar_ray_free_space_weight', .005)),
                          {'opacity': float(cfg.get('lidar_ray_free_space_opacity_lr_scale', 1.))}, 'lidar_free_space'),
                         ('stochastic', stochastic, bool(cfg.get('lidar_stochastic_separate_step', True)), float(cfg.get('lidar_stochastic_weight', .05)),
                          {'xyz': float(cfg.get('lidar_stochastic_xyz_lr_scale', .05)), 'opacity': float(cfg.get('lidar_stochastic_opacity_lr_scale', .2)),
                           'scaling': float(cfg.get('lidar_stochastic_scale_lr_scale', .05))}, 'lidar_stochastic_solid')]
                ray_weight = getattr(mapper, '_monocular_ray_weight', 0.0)
                if (monocular_depth_training and ray_weight > 0.0 and stochastic is not None
                        and getattr(stochastic, 'monocular_depth_indices', None) is not None):
                    modes.append(('monocular', stochastic, True, ray_weight,
                                  dict(modes[1][4]), 'monocular_stochastic_solid'))
                if cfg.get('use_lio_gaussian_consistency', False):
                    modes.append(('surface', stochastic, True, float(cfg.get('lio_gaussian_surface_weight', 1.)),
                        {'xyz': float(cfg.get('lio_gaussian_surface_xyz_lr_scale', 1.))}, 'lidar_surface_plane'))
                for kind, cv, separate, weight, scales, stage_name in modes:
                    if cv is not None and not separate:
                        result = constraint(kind, cv)
                        loss = loss + weight * result.loss
                        last_stats.update(result.stats)
                        if result.local_model is not None and result.active_mask is not None:
                            sources.append((result.global_ids, result.local_model, result.active_mask))
                            counters['lidar_active_points'] += int(result.active_mask.sum())
                if not torch.isfinite(loss):
                    diagnostic.outcome(decision, 'nonfinite_loss')
                    Log(f'Skipping non-finite indexed mapping loss at frame {view.uid}', tag='Mapping')
                    mapper._zero_point_grads(model)
                    zero_dynamic_residual_grads(model)
                    if exposure is not None:
                        exposure.zero_grad(set_to_none=True)
                    runtime.clear_plan()
                    if quality_observer is not None:
                        quality_observer(int(view.uid), {
                            "quality_failure_reason": "nonfinite_loss",
                        })
                    continue
                with stage(mapper, 'train_backward'):
                    loss.backward()
                if allow_densification:
                    mapper.clone_split.accumulate_rows(model, render_ids, package.get('viewspace_points'), visible)
                with stage(mapper, 'indexed_adam'):
                    updated, moved = apply_sources(model, sources, _unique_ids_proven=True)
                    step_dynamic_residual(model)
                counters['adam_active_points'] += len(updated)
                counters['state_parameter_bytes'] += moved
                counters['adam_steps'] += 1
                diagnostic.outcome(decision, 'mapping_updated')
                repair('mapping', updated, geometry_external)
                if len(sources) > 1:
                    runtime.clear_plan()  # Joint constraints can move off-image rows.
                if exposure is not None:
                    exposure.step()
                    exposure.zero_grad(set_to_none=True)
                if quality_observer is not None:
                    quality_observer(int(view.uid), dict(last_stats))
                record_step(mapper, model, last_stats)
                if semantic_sky_training:
                    mapper._record_semantic_sky_step(view, last_stats)
                record_mapping_success(mapper, view, last_stats)
                for kind, cv, separate, weight, scales, stage_name in modes:
                    if cv is None or not separate:
                        continue
                    result = constraint(kind, cv)
                    if result.active_mask is None or result.local_model is None:
                        if kind == 'surface':
                            last_stats.update(result.stats)
                            mapper.lidar_constraints.report_surface_plane_step(result, cv, mapper.iteration, False)
                        continue
                    weighted = result.loss * weight
                    # Legacy independent constraints skip non-positive losses;
                    # even a zero-gradient Adam step would advance its clock and
                    # decay/update old moments, so weight=0 must skip it entirely.
                    if not torch.isfinite(weighted) or float(weighted.detach()) <= 0. or not weighted.requires_grad:
                        if kind == 'surface':
                            mapper.lidar_constraints.surface_plane_after_step(model, result, cv)
                            last_stats.update(result.stats)
                            mapper.lidar_constraints.report_surface_plane_step(result, cv, mapper.iteration, False)
                        continue
                    with stage(mapper, 'indexed_lidar_backward'):
                        weighted.backward()
                    geometry_external = runtime.geometry_signature != _geometry_signature(model)
                    with stage(mapper, 'indexed_adam'):
                        updated, moved = apply_sources(model, [(result.global_ids, result.local_model, result.active_mask)],
                                                       lr_scales=scales, freeze_geometry=True, _unique_ids_proven=True)
                    counters['adam_active_points'] += len(updated)
                    counters['state_parameter_bytes'] += moved
                    counters['adam_steps'] += 1
                    counters['lidar_active_points'] += int(result.active_mask.sum())
                    if kind == 'monocular':
                        updates = getattr(mapper, '_monocular_ray_updates', 0) + 1
                        mapper._monocular_ray_updates = updates
                        if updates == 1 or updates % 128 == 0:
                            from json import dumps
                            Log("MonocularRaySupervision " + dumps(dict(
                                frame=int(cv.uid), updates=updates, weight=weight, **result.stats)),
                                tag="Mapping")
                    else:
                        last_stats.update(result.stats)
                    repair(stage_name, updated, geometry_external)
                    if kind == 'surface':
                        mapper.lidar_constraints.surface_plane_after_step(model, result, cv)
                        last_stats.update(result.stats)
                        mapper.lidar_constraints.report_surface_plane_step(result, cv, mapper.iteration, True)
                    runtime.clear_plan()
                with stage(mapper, 'visibility_store'):
                    uid = int(view.uid)
                    if (isinstance(visibility, OnDemandVisibility) and cfg.get('mapping_skip_history_visibility', True)
                            and uid not in (current_window or ())):
                        visibility.pop(uid, None)
                        visibility.stale.add(uid)
                        counters['history_masks_skipped'] += 1
                    else:
                        mask = expand_visibility(visible.detach(), render_ids, len(model._xyz))
                        mask = visibility_store_callback(uid, mask) if visibility_store_callback is not None else mask.clone()
                        if mask is None:
                            visibility.pop(uid, None)
                        else:
                            visibility[uid] = mask
                original_parameter = model._xyz
                mapper._mapping_densify(model, visibility, current_window, allow_densification,
                                        viewpoint=view)
                if model._xyz is not original_parameter:
                    runtime.clear_plan()
                visible_count = int(visible.sum())
                if decision is not None:
                    decision['visible_points_sum'] += visible_count
                    decision['visible_observed_steps'] += 1
                visible_total += visible_count
                counters['visible_points'] += visible_count
                diagnostic_count(render_rows=len(train_model._xyz), visible_rows=visible_count)
                mode = 'local' if use_local else 'full'
                if model._xyz.is_cuda:
                    event_end.record()
                    if sample is None:
                        runtime.policy.pending.append((key, event_start, event_end, mode))
                    runtime.policy.drain()
                elif sample is None:
                    runtime.policy.observe(key, mode, (time.perf_counter()-step_start)*1000)
    finally:
        runtime.clear_plan()
        mapper._zero_point_grads(model)
        zero_dynamic_residual_grads(model)
    if sync:
        torch.cuda.synchronize(model._xyz.device)
    runtime.policy.drain()
    n = max(1, counters['steps'])
    nq = max(1, runtime.index.queries-query_before)
    local_cost, local_samples = runtime.policy.costs.get((key, 'local'), (-1., 0))
    full_cost, full_samples = runtime.policy.costs.get((key, 'full'), (-1., 0))
    mapper.last_mapping_profile = dict(
        implementation='indexed', local=int(counters['local_steps'] > 0), local_requested=1,
        diagnostic_sampled_steps=diagnostic.sampled-diagnostic_before,
        **counters, candidate_points_mean=counters['candidate_points']/max(1, counters['candidate_observed_steps']),
        spatial_queries=runtime.index.queries-query_before,
        spatial_coarse_mean=(runtime.index.coarse_total-coarse_before)/nq,
        spatial_fine_mean=(runtime.index.fine_total-fine_before)/nq,
        train_points_mean=counters['render_points']/n, train_points_max=counters['render_points_max'],
        visible_points_mean=counters['visible_points']/n,
        adam_active_points_mean=counters['adam_active_points']/max(1, counters['adam_steps']),
        active_ratio=counters['render_points']/max(1, counters['resident_point_steps']),
        optimizer_state_pack_bytes=0, state_parameter_mb=counters['state_parameter_bytes']/1024**2,
        leaf_mb=counters['leaf_bytes']/1024**2,
        spatial_rebuilds=runtime.index.rebuilds-rebuild_before,
        spatial_append_updates=runtime.index.append_updates-append_before,
        spatial_deferred_updates=runtime.index.deferred_updates-deferred_before[0],
        spatial_deferred_flushes=runtime.index.deferred_flushes-deferred_before[1],
        spatial_deferred_rows=runtime.index.deferred_rows-deferred_before[2],
        spatial_deferred_host_ms=runtime.index.deferred_host_ms-deferred_before[3],
        spatial_deferred_pending=int(runtime.index.pending_rows is not None),
        spatial_rebuild_host_ms=runtime.index.rebuild_host_ms-rebuild_ms_before,
        spatial_rebuild_reasons=','.join(f'{k}:{v}' for k,v in sorted(
            (runtime.index.rebuild_reasons-rebuild_reasons_before).items())) or 'none',
        policy_local_ema_ms=local_cost, policy_full_ema_ms=full_cost,
        policy_local_samples=local_samples, policy_full_samples=full_samples,
        fallback_reasons=','.join(f'{k}:{v}' for k,v in sorted(reasons.items())),
        timing_mode='completed' if sync else 'host', wall_ms=(time.perf_counter()-started)*1000)
    mapper.last_stats = last_stats
    finish_coverage_round(mapper)
    return visible_total // n
