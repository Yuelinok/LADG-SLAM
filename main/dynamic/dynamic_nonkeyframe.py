"""Initialize newly observed moving objects independently of SLAM keyframes.

Ordinary observations keep the existing read-only pose path. A first model uses
only current measured LiDAR returns, while ownership follows the preceding
keyframe so loop correction and non-keyframe camera transport share an anchor.
"""
import copy

import numpy as np
import torch


def _anchor_id(owner, uid):
    anchors = sorted(int(key) for key, view in owner.viewpoints.items()
                     if int(key) <= uid
                     and not getattr(view, 'is_mapping_nonkeyframe', False))
    return anchors[-1] if anchors else None


def _raw_rows(viewpoint, box):
    raw = getattr(viewpoint, 'lidar', None)
    if raw is None or getattr(viewpoint, 'lidar_extrinsic', None) is None:
        return np.empty(0, dtype=np.int64)
    rows = np.asarray(box.get('point_indices', ()), dtype=np.int64).reshape(-1)
    rows = np.unique(rows[(rows >= 0) & (rows < len(raw))])
    return rows[np.isfinite(np.asarray(raw)[rows, :3]).all(axis=1)]


def _observation(owner, viewpoint, boxes, poses):
    from main.dynamic.dynamic_observation_recovery import recover_nonkeyframe
    boxes, poses = recover_nonkeyframe(owner, viewpoint, boxes, poses)
    viewpoint.dynamic_boxes3d = boxes
    viewpoint.dynamic_obj_poses = poses
    viewpoint._dynamic_objects_resolved = True
    viewpoint._dynamic_pose_camera_to_world = owner._camera_to_world_matrix(viewpoint).detach().clone()
    viewpoint._dynamic_camera_signature = owner._dynamic_camera_signature(viewpoint)
    owner._dynamic_pose_sync_pending.add(int(viewpoint.uid))
    from main.dynamic.dynamic_observation_recovery import record_observations
    record_observations(owner, viewpoint)


def _insertion_view(owner, viewpoint, box, pose, rows):
    observed = dict(box, point_indices=rows, point_count=len(rows), pose_world=pose)
    result = copy.copy(viewpoint)
    result.dynamic_boxes3d = [observed]
    result.dynamic_obj_poses = {int(box['id']): pose}
    result._dynamic_objects_resolved = True
    result._dynamic_pose_camera_to_world = owner._camera_to_world_matrix(viewpoint).detach().clone()
    result._dynamic_camera_signature = owner._dynamic_camera_signature(result)
    return result


def _surface_rows(owner, viewpoint, box, pose, rows, maximum_distance=None):
    """Reject already represented measured returns before spending the cap."""
    from main.dynamic.dynamic_measured_surface import insertion_rows
    return insertion_rows(owner, viewpoint, box, pose, rows, maximum_distance)


def _mature_update_rejection(viewpoint, box, pose):
    """Require independent current motion and a geometrically consistent fit.

    A short extrapolation is useful for rendering, but cannot authorize adding
    geometry. The same-frame visual diagnostics also ensure an old successful
    observation cannot accidentally authorize this frame's insertion.
    """
    if box.get('predicted', False):
        return 'predicted_observation'
    stats = (getattr(viewpoint, '_dynamic_visual_motion_stats', None) or {}).get(int(box['id']))
    if stats is None:
        return 'missing_independent_motion'
    if stats.get('current_uid') != int(viewpoint.uid):
        return 'stale_independent_motion'
    if stats.get('status') != 'accepted' or stats.get('synthetic_depth_created', True):
        return 'independent_motion_' + str(stats.get('status', 'unavailable'))
    if stats.get('icp_reason') != 'consistent' or stats.get('icp_prior_fallback', True):
        return 'inconsistent_geometric_pose'
    rotation, center = pose
    if (tuple(rotation.shape) != (3, 3) or tuple(center.shape) != (3,)
            or not bool(torch.isfinite(rotation).all() & torch.isfinite(center).all())):
        return 'invalid_current_pose'
    if (not torch.allclose(rotation.T @ rotation,
                           torch.eye(3, device=rotation.device, dtype=rotation.dtype),
                           atol=1e-3, rtol=1e-3)
            or float(torch.linalg.det(rotation)) <= 0):
        return 'invalid_current_pose'
    return None


def _advance_first_observation(state, box, pose, uid, config):
    """Follow a non-keyframe bootstrap without spending keyframe hit state.

    Updating its motion prior is necessary while its initially partial surface
    grows. Historical camera poses and every existing canonical row stay fixed.
    Once a keyframe contributes (hits >= 2), ordinary read-only observation
    semantics apply again.
    """
    previous = state.get('last_detected_pose', state.get('last_pose'))
    previous_uid = int(state.get('last_detected_frame', uid))
    if previous is not None and uid > previous_uid:
        velocity = (pose[1] - previous[1].to(pose[1])) / float(uid - previous_uid)
        old_velocity = state.get('velocity_world')
        if old_velocity is not None:
            alpha = min(.98, max(0., float(config.get('dynamic_object_velocity_smooth_alpha', .5))))
            velocity = alpha * old_velocity.to(velocity) + (1-alpha) * velocity
        state['velocity_world'] = velocity.detach().clone()
    state.update(last_frame=uid, last_detected_frame=uid, active=True,
                 last_pose=tuple(value.detach().clone() for value in pose),
                 last_detected_pose=tuple(value.detach().clone() for value in pose),
                 last_center_world=pose[1].detach().clone(),
                 last_box=dict(box_min=np.asarray(box['box_min']).copy(),
                               box_max=np.asarray(box['box_max']).copy(),
                               center=np.asarray(box['center']).copy(),
                               point_count=int(box.get('point_count', 0))))


def _first_initial_pose(state, uid, config):
    """Keep the canonical origin independent of the visible surface centroid."""
    previous = state.get('last_pose')
    if previous is None:
        return None
    rotation, center = (value.detach().clone() for value in previous)
    velocity = state.get('velocity_world')
    if velocity is not None and bool(torch.isfinite(velocity).all()):
        delta = max(0, uid-int(state.get('last_detected_frame', uid)))
        shift = velocity.to(center) * float(delta)
        bound = max(0., float(config.get('dynamic_object_icp_previous_max_center_shift', 6.)))
        norm = torch.linalg.vector_norm(shift)
        if bound > 0:
            shift *= (bound/norm.clamp_min(1e-12)).clamp_max(1.)
        else:
            shift.zero_()
        center = center + shift
    return rotation, center


@torch.no_grad()
def observe_and_initialize_nonkeyframe(owner, viewpoint):
    """Return whether this frame added Gaussian rows; never run static mapping.

    The caller checks the dynamic feature/deferred-initialization boundary.
    New-object registry changes additionally require motion admission and at
    least twelve current raw returns by default. Until the first keyframe,
    optional measured-surface updates fill an initially partial first model.
    A separate opt-in gate allows mature models to add nearby measured surfaces
    when independent current motion and ICP agree. No mature update spends a
    bootstrap hit, changes the last keyframe motion state, or replaces geometry.
    """
    if getattr(viewpoint, '_dynamic_objects_resolved', False):
        owner._rebase_dynamic_view(viewpoint)
        return False
    cfg = owner.config.get('Training', {})
    uid = int(viewpoint.uid)
    stats = dict(frame=uid, added=0, new_object_ids=[], updated_object_ids=[],
                 update_candidates=0, update_added=0, anchor_id=None,
                 candidate_objects=0, rejected_objects=0, rejection_reasons={},
                 mature_updated_object_ids=[], mature_update_rejections={},
                 topology_changed=False)
    viewpoint._dynamic_nonkeyframe_bootstrap_stats = stats
    owner._refresh_dynamic_registry_poses()
    candidates = owner._group_current_dynamic_boxes(owner._filter_dynamic_object_boxes(
        viewpoint, getattr(viewpoint, 'dynamic_boxes3d', ()) or []), viewpoint=viewpoint)
    stats['candidate_objects'] = len(candidates)
    poses, resolved = {}, []
    minimum = max(3, int(cfg.get('dynamic_nonkeyframe_min_initial_points', 12)))
    remaining = max(0, int(cfg.get('dynamic_nonkeyframe_max_initial_points', 8192)))
    update_remaining = max(0, int(cfg.get('dynamic_nonkeyframe_max_update_points', 0)))
    object_cap = max(0, int(cfg.get('dynamic_nonkeyframe_max_object_points', 8192)))
    # Divide the seed budget so one large target cannot starve other arrivals.
    per_object = max(1, remaining // max(1, len(candidates)))
    before = len(owner.gaussians._xyz)
    mutated = False
    prepared = False
    admitted = None
    unmodeled = []
    def reject(box, reason):
        stats['rejected_objects'] += 1
        reasons = stats['rejection_reasons']
        reasons[reason] = reasons.get(reason, 0) + 1
        # Keep exclusion evidence without presenting a foreign source track ID
        # as a modeled object ID in the independent reconstruction objective.
        unmodeled.append(owner._copy_dynamic_box(box, -1))
    from main.dynamic.dynamic_object_association import reserve_current_objects, excluded_current_objects, bind_sources
    reservations = reserve_current_objects(owner, candidates)
    for box in candidates:
        excluded = excluded_current_objects(owner, box, reservations, resolved)
        source_ids = owner._dynamic_box_source_track_ids(box)
        mapped = [int(owner.dynamic_track_to_obj[source]) for source in source_ids
                  if source in owner.dynamic_track_to_obj
                  and int(owner.dynamic_track_to_obj[source]) in owner.dynamic_objects
                  and int(owner.dynamic_track_to_obj[source]) not in excluded]
        obj_id = mapped[0] if mapped else owner._match_dynamic_object(viewpoint, box, excluded_obj_ids=excluded)
        if obj_id in owner.dynamic_objects:
            state = owner.dynamic_objects[int(obj_id)]
            first_stage = (cfg.get('dynamic_nonkeyframe_max_update_points', 0) > 0
                           and state.get('initialized_nonkeyframe', False)
                           and int(state.get('hits', 0)) == 1)
            mature_stage = (not first_stage
                            and cfg.get('dynamic_nonkeyframe_update_mature_objects', False)
                            and int(state.get('hits', 0)) >= 2)
            observed = owner._copy_dynamic_box(box, obj_id)
            if first_stage:
                estimate = owner._dynamic_box_pose_world(viewpoint, observed,
                    initial_pose=_first_initial_pose(state, uid, cfg))
            else:
                estimate = owner._dynamic_box_pose_world(viewpoint, observed)
            if estimate is None:
                if mature_stage:
                    stats['mature_update_rejections'][int(obj_id)] = 'missing_current_pose'
                reject(observed, 'unavailable_current_pose')
                continue
            poses[int(obj_id)] = tuple(value.detach().clone() for value in estimate[1:])
            observed['pose_world'] = poses[int(obj_id)]
            resolved.append(observed)
            if observed.get('_dynamic_pose_quality', {}).get('status') == 'predicted':
                # Render-only motion cannot bind a new source, advance the
                # bootstrap clock, or authorize measured geometry insertion.
                continue
            # Learn source association without changing pose/hits/model state.
            bind_sources(owner, obj_id, source_ids)
            if not first_stage:
                if not mature_stage:
                    continue
                rejection = _mature_update_rejection(viewpoint, observed, poses[int(obj_id)])
                if rejection is not None:
                    stats['mature_update_rejections'][int(obj_id)] = rejection
                    continue
            if admitted is None:
                from main.lio.lio_mapping_guard import allow
                admitted = allow(owner, viewpoint, 'dynamic_nonkeyframe_initialize')
            if not admitted:
                stats['update_rejection'] = 'motion_admission_rejected'
                if mature_stage:
                    stats['mature_update_rejections'][int(obj_id)] = 'motion_admission_rejected'
                continue
            pose = poses[int(obj_id)]
            if first_stage:
                _advance_first_observation(state, observed, pose, uid, cfg)
            maximum_distance = (max(0., float(cfg.get(
                'dynamic_nonkeyframe_mature_surface_distance', .6))) if mature_stage else None)
            rows, existing_count = _surface_rows(owner, viewpoint, observed, pose,
                _raw_rows(viewpoint, observed), maximum_distance=maximum_distance)
            stats['update_candidates'] += len(rows)
            limit = min(update_remaining, max(0, object_cap-existing_count))
            anchor = _anchor_id(owner, uid)
            if limit <= 0 or not len(rows) or anchor is None:
                if mature_stage:
                    stats['mature_update_rejections'][int(obj_id)] = (
                        'measured_surface_budget' if limit <= 0 else
                        'no_new_supported_measured_surface' if not len(rows) else
                        'missing_keyframe_anchor')
                continue
            if not prepared:
                owner._prepare_viewpoint_for_mapping(viewpoint)
                owner._prepare_chunks(viewpoint)
                prepared = True
            # Distances were checked against all old canonical rows before
            # deterministic sampling, so old returns cannot consume the cap.
            sampled = rows if len(rows) <= limit else rows[np.linspace(
                0, len(rows)-1, limit, dtype=np.int64)]
            insertion_view = _insertion_view(owner, viewpoint, observed, pose, sampled)
            rgb = ((torch.exp(viewpoint.exposure_a) * viewpoint.original_image
                    + viewpoint.exposure_b).clamp(0, 1) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy()
            tensors = owner.gaussians._create_dynamic_pcd_from_lidar_boxes(insertion_view, rgb, init=False)
            start = len(owner.gaussians._xyz)
            owner.gaussians.extend_from_pcd(*tensors, kf_id=anchor, add_dygs=True)
            mutated |= len(owner.gaussians._xyz) != start
            owner._assign_dynamic_gaussian_objects(insertion_view, start, len(owner.gaussians._xyz))
            owner._prune_duplicate_dynamic_gaussians(start, len(owner.gaussians._xyz))
            owner._record_dynamic_measured_insertions(insertion_view, start, len(owner.gaussians._xyz))
            added = len(owner.gaussians._xyz) - start
            update_remaining -= max(0, added)
            if added:
                stats['updated_object_ids'].append(int(obj_id))
                if mature_stage:
                    stats['mature_updated_object_ids'].append(int(obj_id))
                stats['added'] += added
                stats['update_added'] += added
                stats['anchor_id'] = anchor
            continue

        rows = _raw_rows(viewpoint, box)
        anchor = _anchor_id(owner, uid)
        if not source_ids or len(rows) < minimum or min(remaining, per_object, object_cap) < minimum or anchor is None:
            reject(box, 'missing_source_id' if not source_ids else
                   'insufficient_current_points' if len(rows) < minimum else
                   'initial_point_budget' if min(remaining, per_object, object_cap) < minimum else
                   'missing_keyframe_anchor')
            continue
        if admitted is None:
            from main.lio.lio_mapping_guard import allow
            admitted = allow(owner, viewpoint, 'dynamic_nonkeyframe_initialize')
        if not admitted:
            stats.update(reason='motion_admission_rejected')
            reject(box, 'motion_admission_rejected')
            continue
        if not prepared:
            owner._prepare_viewpoint_for_mapping(viewpoint)
            owner._prepare_chunks(viewpoint)
            prepared = True
        obj_id = int(owner.next_dynamic_obj_id)
        observed = owner._copy_dynamic_box(box, obj_id)
        estimate = owner._dynamic_box_pose_world(viewpoint, observed)
        if estimate is None:
            reject(box, 'missing_current_pose')
            continue
        pose = tuple(value.detach().clone() for value in estimate[1:])
        # Sampling is local to insertion. The original bbox, point membership,
        # SAM mask, and canonical-pose anchor remain the full observation.
        limit = min(remaining, per_object, object_cap)
        sampled = rows if len(rows) <= limit else rows[np.linspace(
            0, len(rows) - 1, limit, dtype=np.int64)]
        insertion_view = _insertion_view(owner, viewpoint, observed, pose, sampled)
        insertion_box = insertion_view.dynamic_boxes3d[0]
        rgb = ((torch.exp(viewpoint.exposure_a) * viewpoint.original_image
                + viewpoint.exposure_b).clamp(0, 1) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy()
        tensors = owner.gaussians._create_dynamic_pcd_from_lidar_boxes(insertion_view, rgb, init=False)
        if len(tensors[0]) == 0:
            reject(box, 'empty_measured_surface')
            continue
        if not owner._update_dynamic_object_state(obj_id, observed, uid, viewpoint):
            reject(observed, 'registration_rejected')
            continue
        pose = tuple(value.detach().clone() for value in owner.dynamic_objects[obj_id]['last_pose'])
        insertion_view.dynamic_obj_poses = {obj_id: pose}
        insertion_box['pose_world'] = pose
        start = len(owner.gaussians._xyz)
        owner.gaussians.extend_from_pcd(*tensors, kf_id=anchor, add_dygs=True)
        mutated |= len(owner.gaussians._xyz) != start
        owner._assign_dynamic_gaussian_objects(insertion_view, start, len(owner.gaussians._xyz))
        owner._prune_duplicate_dynamic_gaussians(start, len(owner.gaussians._xyz))
        owner._record_dynamic_measured_insertions(insertion_view, start, len(owner.gaussians._xyz))
        added = len(owner.gaussians._xyz) - start
        if added <= 0:
            # An empty/fully rejected first model must remain eligible to try
            # again next frame, rather than become a permanently invisible ID.
            owner.dynamic_objects.pop(obj_id, None)
            reject(box, 'unassigned_measured_surface')
            continue
        owner.next_dynamic_obj_id += 1
        owner.dynamic_objects[obj_id]['initialized_nonkeyframe'] = True
        bind_sources(owner, obj_id, source_ids)
        observed['pose_world'] = pose
        poses[obj_id] = pose
        resolved.append(observed)
        remaining -= len(sampled)
        stats['new_object_ids'].append(obj_id)
        stats['added'] += added
        stats['anchor_id'] = anchor

    if unmodeled:
        existing = list(getattr(viewpoint, 'dynamic_init_boxes3d', ()) or [])
        pending_sources = set(source for box in unmodeled
                              for source in owner._dynamic_box_source_track_ids(box))
        existing = [box for box in existing if not pending_sources.intersection(
                    owner._dynamic_box_source_track_ids(box))]
        viewpoint.dynamic_init_boxes3d = existing + unmodeled
    _observation(owner, viewpoint, resolved, poses)
    changed = mutated or len(owner.gaussians._xyz) != before
    stats['topology_changed'] = changed
    if changed:
        owner._extend_visibility(before)
        owner._invalidate_dynamic_rows()
        if cfg.get('mapping_diagnostic_enabled', False):
            from main.mapping.gaussian_map_growth_diagnostics import record_map_growth
            initial_added = stats['added']-stats['update_added']
            if initial_added:
                record_map_growth(owner.mapper, owner.gaussians, 'dynamic_nonkeyframe_bootstrap',
                                  added=initial_added)
            if stats['update_added']:
                record_map_growth(owner.mapper, owner.gaussians, 'dynamic_nonkeyframe_surface',
                                  added=stats['update_added'])
        from utils.logging_utils import Log
        Log('DynamicNonKeyframe frame={} new_objects={} updated_objects={} added={} anchor={}'.format(
            uid, stats['new_object_ids'], stats['updated_object_ids'],
            stats['added'], stats['anchor_id']), tag='Mapping')
    return changed
