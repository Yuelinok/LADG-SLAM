"""Per-frame registration provenance and bounded LiDAR submap recovery."""
import numpy as np
from scipy.spatial.transform import Rotation


def accept_observation(owner, view, source, pose, *, metric_translation=True):
    """Call only after committing an accepted registration, never a prediction."""
    frame_icp = source in ('bootstrap', 'frame_to_frame_icp')
    prefix = '_last_lidar_icp_' if frame_icp else '_last_lio_icp_'
    q = dict(frame=int(view.uid), source=source,
             fitness=float(getattr(owner, prefix + 'fitness', 0.)),
             inliers=int(getattr(owner, prefix + 'inliers', 0)),
             rmse=float(getattr(owner, prefix + 'rmse', float('inf'))),
             residual_kind='point_to_plane' if source in ('direct', 'tight') else 'nearest_neighbor',
             metric_translation=bool(metric_translation),
             pose=np.asarray(pose, dtype=np.float64).copy())
    if getattr(owner, 'config', {}).get('Training', {}).get('use_lio_gaussian_consistency', False):
        from main.lio.lio_observation import provenance
        actual = provenance(owner, view.uid)
        q.update(translation_source=actual['translation_source'],
                 rotation_source=actual['rotation_source'], pose_version=actual['version'])
        q['metric_translation'] = bool(metric_translation and q['translation_source'] != 'prediction')
    if source == 'direct':
        diag = getattr(owner, '_last_lio_direct_eskf_diagnostics', None)
        if diag and diag.get('frame') == q['frame'] and diag.get('accepted'):
            q['direct_min_fitness'] = diag['min_fitness']
    view.lio_registration_quality = q
    if frame_icp:
        # These legacy fields drive tracking/initialization policy. Preserve the
        # accepted measurement's values, not those of the failed map attempt.
        for key in ('fitness', 'inliers', 'rmse'):
            setattr(owner, '_last_lio_icp_' + key, q[key])
        owner._last_lio_scan_gap_deg = float('nan')
    return q


def insertion_quality(config, view, current_pose=None):
    q = getattr(view, 'lio_registration_quality', None)
    if not q or q['frame'] != int(view.uid):
        return False, 'missing_current_registration'
    if (not q['metric_translation']
            or q['source'] not in ('bootstrap', 'frame_to_frame_icp', 'scan_to_map_icp', 'direct', 'tight', 'validated_raw_pair')):
        return False, 'non_metric_or_mixed_observation'
    if q['source'] == 'validated_raw_pair' and not q.get('consistency_validated', False):
        return False, 'unvalidated_raw_pair'
    min_fitness = float(config.get('lio_lidar_local_map_min_fitness', .4))
    max_rmse = float(config.get('lio_lidar_local_map_max_rmse', .5))
    if q['source'] == 'direct':
        # A strict-plane support ratio and a nearest-neighbour overlap ratio
        # are different statistics. Keep their configured gates separate.
        min_fitness = float(config.get('lio_lidar_local_map_direct_min_fitness',
            q.get('direct_min_fitness', config.get('lio_direct_eskf_min_fitness', .4))))
        max_rmse = float(config.get('lio_lidar_local_map_direct_max_rmse',
                                   config.get('lio_direct_eskf_max_rmse', .5)))
    if not np.isfinite(q['fitness']) or q['fitness'] < min_fitness:
        return False, 'fitness'
    if q['inliers'] < int(config.get('lio_lidar_local_map_min_inliers', 300)):
        return False, 'inliers'
    if not np.isfinite(q['rmse']) or q['rmse'] > max_rmse:
        return False, 'rmse'
    pose = q['pose']
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        return False, 'invalid_registration_pose'
    if current_pose is not None:
        current_pose = np.asarray(current_pose, dtype=np.float64)
        if current_pose.shape != (4, 4) or not np.isfinite(current_pose).all():
            return False, 'invalid_current_pose'
        distance = np.linalg.norm(current_pose[:3, 3] - pose[:3, 3])
        rotation = np.degrees((Rotation.from_matrix(pose[:3, :3]).inv()
                              * Rotation.from_matrix(current_pose[:3, :3])).magnitude())
        if distance > float(config.get('lio_lidar_local_map_max_pose_translation', .5)):
            return False, 'pose_translation_changed'
        if rotation > float(config.get('lio_lidar_local_map_max_pose_rotation_deg', 2.)):
            return False, 'pose_rotation_changed'
    return True, 'passed'


def health_state(owner):
    state = getattr(owner, '_lio_submap_health', None)
    if state is None:
        state = owner._lio_submap_health = dict(failures=0, last_outcome=-1, retry_after=-1)
    return state


def note_scan_outcome(owner, frame, accepted):
    """One final outcome per queried frame, after direct AND ICP attempts."""
    if getattr(owner, '_last_lio_local_map_source', None) != 'lidar_submap':
        return
    state = health_state(owner)
    if state['last_outcome'] == int(frame):
        return
    state['last_outcome'] = int(frame)
    if accepted:
        state.update(failures=0, retry_after=-1)
    else:
        state['failures'] += 1
        cfg = owner.config['Training']
        if state['failures'] >= max(1, int(cfg.get('lio_lidar_local_map_max_failures', 3))):
            state['retry_after'] = int(frame) + max(1, int(cfg.get('lio_lidar_local_map_retry_interval', 10)))


def submap_health(owner, frame, keyframes, *, points=None, nearest_anchor=None):
    cfg = owner.config['Training']
    if len(keyframes) < max(1, int(cfg.get('lio_lidar_local_map_min_keyframes', 3))):
        return 'insufficient_keyframes'
    age_limit = int(cfg.get('lio_lidar_local_map_max_age_frames', 20))
    if age_limit > 0 and frame >= 0 and frame - max(keyframes) > age_limit:
        return 'stale_keyframes'
    if frame >= 0 and frame < health_state(owner)['retry_after']:
        return 'registration_cooldown'
    if nearest_anchor is not None:
        limit = float(cfg.get('lio_lidar_local_map_max_anchor_distance',
                             .5 * cfg.get('lio_lidar_local_map_radius', 60.)))
        if limit > 0 and (not np.isfinite(nearest_anchor) or nearest_anchor > limit):
            return 'outside_recent_coverage'
    if points is not None and points < max(int(cfg.get('lio_lidar_min_points', 150)),
                                         int(cfg.get('lio_lidar_local_map_min_target_points', 600))):
        return 'insufficient_target_coverage'
    return 'healthy'


def log_health(owner, frame, reason, keyframes, log=None):
    cfg = owner.config['Training']
    if not cfg.get('lio_debug', True):
        return
    state = health_state(owner)
    previous = state.get('last_log', (-1000000, None))
    if previous[1] == reason and frame - previous[0] < 20:
        return
    state['last_log'] = (int(frame), reason)
    if log is None:
        from utils.logging_utils import Log as log
    log('LIO LiDAR submap health: '
        f'frame={frame}, reason={reason}, keyframes={len(keyframes)}, '
        f'newest={max(keyframes) if keyframes else -1}, '
        f'failures={state["failures"]}, retry_after={state["retry_after"]}', tag='Frontend')


def initialize_from_frame_observation(owner, view):
    """Only an accepted metric registration may extend the dynamic-init window."""
    q = getattr(view, 'lio_registration_quality', None)
    if (q and q['frame'] == int(view.uid) and q['source'] == 'frame_to_frame_icp'
            and q['metric_translation'] and getattr(owner, 'lio_state', None) is not None):
        owner._lio_record_dynamic_init_pose(view, q['pose'])
        owner._lio_try_dynamic_initialize(view)
