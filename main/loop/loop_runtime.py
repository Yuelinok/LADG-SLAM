"""Queue-boundary integration: no concurrent tracking/map coordinate versions."""
import time
import numpy as np
from scipy.spatial.transform import Rotation

from main.loop.loop_closure import LoopClosure, as_numpy, camera_pose
from main.loop.gaussian_loop_correction import (correct_map, validate_map, set_camera_pose,
                                       correct_object_poses)


def enabled(owner):
    return bool(owner.config.get('Training', {}).get('use_loop_closure', False))


def prepare_camera(owner, message):
    from tracking.frontend_camera_cache import cpu_camera_snapshot
    message = list(message)
    view = message[2]
    packet = cpu_camera_snapshot(view)
    packet.loop_pose_version = getattr(owner, '_loop_pose_version', 0)
    if message[0] in ('keyframe', 'init'):
        cfg = owner.config['Training']
        E = getattr(owner.dataset, 'lidar_extrinsic', None)
        if E is None:
            raise ValueError('LiDAR loop closure requires calibrated T_camera_lidar')
        raw = getattr(view, 'lidar', None)
        if raw is None:
            points = np.empty((0, 3))
        else:
            points = as_numpy(raw)[:, :3].copy()
            valid = np.isfinite(points).all(axis=1)
            for name in ('dynamic_lidar_mask', 'dynamic_lidar_box_mask'):
                mask = getattr(view, name, None)
                if mask is not None and len(mask) == len(points):
                    valid &= ~as_numpy(mask).astype(bool)
            ranges = np.linalg.norm(points, axis=1)
            valid &= (ranges > 1.5) & (ranges < cfg.get('loop_max_range', 80.))
            points = points[valid]
        packet.loop_scan = points.astype(np.float32)
        packet.loop_extrinsic = as_numpy(E).astype(np.float64)
        stamps = getattr(owner.dataset, 'oxts_timestamps', None)
        if stamps is not None and int(view.uid) < len(stamps):
            packet.loop_timestamp = float(stamps[int(view.uid)])
        else:
            packet.loop_timestamp = float(getattr(view, 'timestamp', int(view.uid)*.1))
    message[2] = packet
    return message


def process_keyframe(owner, viewpoint, register_only=False):
    if not enabled(owner):
        return
    from utils.logging_utils import Log
    from rich.text import Text
    manager = getattr(owner, '_loop_manager', None)
    if manager is None:
        manager = owner._loop_manager = LoopClosure(owner.config['Training'],
            getattr(owner, 'save_dir', None), lambda line: Log(Text(line), tag='LoopClosure'))
        manager.log('enabled', solver='scipy_sparse_se3', detector='scan_context',
                    registration='open3d_gicp', execution='blocking_keyframe_boundary')
    if int(getattr(viewpoint, 'loop_pose_version', -1)) != manager.version:
        raise RuntimeError('Stale frontend pose submitted to loop backend')
    if not hasattr(viewpoint, 'loop_scan'):
        raise RuntimeError('Loop keyframe is missing its permanent LiDAR scan packet')
    # Graph and registration both use LiDAR frames. Convert proposals back to
    # camera poses below; the world correction D is identical for either origin.
    E = as_numpy(viewpoint.loop_extrinsic)
    if hasattr(manager, 'extrinsic') and not np.allclose(manager.extrinsic, E):
        raise ValueError('Changing LiDAR extrinsics within one loop graph is unsupported')
    manager.extrinsic = E.copy()
    # Local BA may adjust the initial guesses, but never rewrite stored edges.
    for index, uid in enumerate(manager.graph.ids):
        manager.graph.poses[index] = camera_pose(owner.viewpoints[uid]) @ E
    started = time.perf_counter()
    args = (int(viewpoint.uid), viewpoint.loop_timestamp,
            camera_pose(viewpoint) @ E, as_numpy(viewpoint.loop_scan))
    result = manager.add(*args, allow_closure=False) if register_only else manager.add(*args)
    del viewpoint.loop_scan  # database owns it; never duplicate it in history/IPC
    if result is None:
        return
    try:
        validate_map(owner.gaussians)
    except ValueError as error:
        manager.log('correction_rejected', frame=result['frame'], reason='invalid_map', detail=str(error))
        return
    old = {int(k): camera_pose(v) for k, v in owner.viewpoints.items()}
    new = {uid: T @ np.linalg.inv(E) for uid, T in zip(manager.graph.ids, result['proposal'][0])}
    corrections = {uid: new[uid] @ np.linalg.inv(old[uid]) for uid in new}
    # Non-keyframe mapping cameras also live in the backend history.
    anchors = np.array(sorted(corrections))
    for uid in old:
        if uid not in new:
            anchor = int(anchors[max(0, np.searchsorted(anchors, uid, side='right')-1)])
            corrections[uid] = corrections[anchor]
            new[uid] = corrections[uid] @ old[uid]
    base_version = manager.version
    stats = correct_map(owner.gaussians, corrections, old)
    for uid, pose in new.items():
        set_camera_pose(owner.viewpoints[uid], pose)
        correct_object_poses(owner.viewpoints[uid], corrections[uid])
    owner.gaussians.active_dynamic_obj_poses = None
    owner.occ_aware_visibility.clear()
    if hasattr(owner.occ_aware_visibility, 'stale'):
        owner.occ_aware_visibility.stale.update(
            uid for uid, view in owner.viewpoints.items()
            if not getattr(view, 'mapping_payload_retired', False))
    # Complete geometry transaction before refining or publishing any state.
    manager.commit(result)
    if int(owner.config.get('Training', {}).get('nonkeyframe_covis_replay_slots', 0)) > 0:
        mapper = owner.mapper
        if not hasattr(mapper, '_confirmed_covis_pairs'):
            mapper._confirmed_covis_pairs = []
        mapper._confirmed_covis_pairs.append((int(result['frame']), int(result['candidate'])))
    quality = getattr(owner, '_training_quality', None)
    if quality is not None:
        quality.invalidate()
    owner.gaussians.loop_map_version = manager.version
    owner._pending_loop_packet = dict(kind='loop_correction', base_version=base_version,
        version=manager.version, correction_id=manager.version,
        frame=result['frame'], candidate=result['candidate'])
    steps = int(owner.config['Training'].get('loop_refine_iterations', 50))
    if steps > 0:
        ids = manager.graph.ids
        selected = set()
        for center in (result['frame'], result['candidate']):
            idx = ids.index(center)
            selected.update(ids[max(0, idx-5):idx+6])
        from dataclasses import replace
        original_params = owner.params
        original_mapper_params = owner.mapper.params
        owner.params = replace(original_params, force_recent_mapping=False)
        owner.mapper.params = owner.params
        try:
            owner.map(sorted(selected), steps=steps, allow_densification=False,
                      apply_history_window=False)
        finally:
            owner.params = original_params
            owner.mapper.params = original_mapper_params
    owner._ensure_visibility_masks(owner.current_window)
    manager.log('map_corrected', frame=result['frame'], candidate=result['candidate'],
                corrected_cameras=len(new), refinement_iterations=steps,
                elapsed_s=time.perf_counter()-started, **stats)


def check_frontend_packet(owner, data):
    """Return false for an old/repeated message before overwriting the map."""
    if len(data) < 6 or not isinstance(data[5], dict) or 'loop_version' not in data[5]:
        return True
    packet = data[5]
    current = getattr(owner, '_loop_pose_version', 0)
    version = packet['loop_version']
    correction = packet.get('correction')
    if getattr(data[1], 'loop_map_version', version) != version:
        raise RuntimeError('LoopSync Gaussian payload and pose metadata versions disagree')
    if data[0] == 'init':
        owner._loop_pose_version = 0
        current = 0
    if version < current or (correction and version == current):
        from utils.logging_utils import Log
        Log(f'LoopSync ignored stale/duplicate version={version} current={current}', tag='LoopClosure')
        return False
    if correction:
        if correction.get('kind', 'loop_correction') != 'loop_correction':
            raise RuntimeError('LoopSync requires a loop correction packet')
        if correction['base_version'] != current or version != current+1:
            raise RuntimeError('LoopSync version gap: refusing mixed map/trajectory')
    elif version != current:
        raise RuntimeError('LoopSync new map version without complete pose correction')
    return True


def finish_frontend_correction(owner, data, old_state, old_cameras):
    packet = data[5]
    correction = packet['correction']
    from utils.logging_utils import Log
    from rich.text import Text
    import json
    for uid, old in old_cameras.items():
        if uid in owner.cameras:
            view = owner.cameras[uid]
            D = camera_pose(view) @ np.linalg.inv(old)
            correct_object_poses(view, D)
            if uid in getattr(owner, 'online_tracking_poses', {}):
                owner.online_tracking_poses[uid]['R'] = view.R.detach().cpu().clone()
                owner.online_tracking_poses[uid]['T'] = view.T.detach().cpu().clone()
            for attr in ('lidar_icp_prior_w2c',):
                if getattr(view, attr, None) is not None:
                    import torch
                    setattr(view, attr, torch.as_tensor(np.linalg.inv(camera_pose(view)),
                        dtype=view.R.dtype, device=view.R.device))
    state = owner.lio_state
    record = dict(event='frontend_applied', version=packet['loop_version'],
                  correction_id=correction['correction_id'], frame=correction['frame'])
    record['lio_feedback_isolated'] = False
    if state is not None and old_state is not None:
        R = Rotation.from_matrix(state['R_w_c'] @ old_state['R_w_c'].T).as_matrix()
        if 'propagation_start_velocity_world' in state:
            state['propagation_start_velocity_world'] = R @ old_state['propagation_start_velocity_world']
        # Historical relative scan/initialization caches must not straddle maps.
        owner._lio_dynamic_init_history = []
        record.update(ba_jump=float(np.linalg.norm(state['ba']-old_state['ba'])),
                      bg_jump=float(np.linalg.norm(state['bg']-old_state['bg'])),
                      speed_before=float(np.linalg.norm(old_state['velocity_world'])),
                      speed_after=float(np.linalg.norm(state['velocity_world'])),
                      gravity_norm=float(np.linalg.norm(state['gravity_world'])))
    owner._lio_local_map_query_frame_uid = -1
    owner._lidar_icp_points_cache = {}
    owner._robust_icp_model_sse = None
    owner._robust_icp_model_samples = 0
    owner._chunk_motion_predictor = None
    if getattr(owner, '_tracking_lidar_validator', None) is not None:
        owner._tracking_lidar_validator.clear()
    owner._loop_pose_version = packet['loop_version']
    Log(Text('LoopDiag ' + json.dumps(record)), tag='LoopClosure')
