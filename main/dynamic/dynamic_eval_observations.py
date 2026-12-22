"""Compact, current-observation evidence retained only for final evaluation.

This cache never supplies training masks, measured surfaces or pose authority.
It contains cropped packed masks and sparse observed depths, not LiDAR points.
"""
import numpy as np

from main.dynamic.dynamic_masks import reconstruction_mask_config


def current_eval_observations(camera):
    cache = getattr(camera, '_dynamic_eval_observations', None)
    if not isinstance(cache, dict):
        return None
    shape = (int(camera.image_height), int(camera.image_width))
    if (not isinstance(cache, dict) or cache.get('schema_version') != 1
            or cache.get('uid') != int(camera.uid)
            or tuple(cache.get('shape', ())) != shape
            or not isinstance(cache.get('objects'), dict)):
        return None
    return cache


def _numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)


def capture_eval_observations(camera, config=None):
    """Capture accepted current foreground before Camera.clean releases inputs.

    Repeated clean calls preserve the same UID's evidence. Reused cameras with
    another UID cannot inherit it, and poses alone never create observations.
    """
    boxes = getattr(camera, 'dynamic_boxes3d', None) or []
    if not boxes:
        camera._dynamic_eval_observations = None
        return None
    from main.dynamic.dynamic_object_metrics import observed_object_roi
    config = reconstruction_mask_config(config if config is not None else
        (getattr(camera, '_dynamic_reconstruction_config', {}) or {}))
    shape = (int(camera.image_height), int(camera.image_width))
    cache = dict(schema_version=1, uid=int(camera.uid), shape=shape,
                 object_ids_resolved=bool(getattr(camera, '_dynamic_objects_resolved', False)),
                 capture_config=config, objects={})
    grouped = {}
    for box in boxes:
        obj_id = int(box.get('id', -1))
        if obj_id >= 0:
            grouped.setdefault(obj_id, []).append(box)
    raw = getattr(camera, 'lidar_depth_raw', None)
    if raw is not None:
        raw = _numpy(raw)
        raw = raw.reshape(shape) if raw.size == shape[0] * shape[1] else None
    for obj_id, current in sorted(grouped.items()):
        mask, info = observed_object_roi(camera, current, config, use_cache=False)
        entry = dict(mask_info=info, roi_available=False, roi_bbox=None,
                     roi_bits=np.empty(0, np.uint8), metadata=[],
                     raw_depth_indices=np.empty(0, np.int32), raw_depth_m=np.empty(0, np.float32))
        for box in current:
            sources = box.get('source_track_ids', [box.get('track_id', obj_id)]) or []
            entry['metadata'].append(dict(id=obj_id,
                source_track_ids=sorted(set(int(source) for source in sources
                                           if source is not None and int(source) >= 0)),
                _dynamic_pose_quality=dict(status=box.get('_dynamic_pose_quality', {}).get(
                    'status', 'predicted' if box.get('predicted', False) else 'unspecified')),
                predicted=bool(box.get('predicted', False)),
                _observation_recovery_render_only=bool(box.get('_observation_recovery_render_only', False))))
        if mask is not None and np.asarray(mask).shape == shape:
            mask = np.asarray(mask, bool)
            ys, xs = np.nonzero(mask)
            entry['roi_available'] = True
            if len(xs):
                x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
                entry['roi_bbox'] = [x0, y0, x1, y1]
                entry['roi_bits'] = np.packbits(mask[y0:y1, x0:x1].reshape(-1))
                if raw is not None:
                    indices = np.flatnonzero(mask & np.isfinite(raw) & (raw > .1))
                    entry['raw_depth_indices'] = indices.astype(np.int32)
                    entry['raw_depth_m'] = raw.reshape(-1)[indices].astype(np.float32)
        cache['objects'][obj_id] = entry
    camera._dynamic_eval_observations = cache
    return cache


def retain_eval_observations(camera):
    """Release-time capture preserves an existing authoritative current cache."""
    cache = current_eval_observations(camera)
    return cache if cache is not None else capture_eval_observations(camera)


def cached_eval_boxes(camera):
    cache = current_eval_observations(camera)
    if cache is None or not cache.get('object_ids_resolved', False):
        return []
    return [dict(metadata, _dynamic_eval_cached_object_id=int(obj_id))
            for obj_id, entry in cache['objects'].items()
            for metadata in entry.get('metadata', [])]


def cached_object_roi(camera, obj_id):
    cache = current_eval_observations(camera)
    if cache is not None and not cache.get('object_ids_resolved', False):
        return None, dict(mask_source='none', mask_status='unresolved_observation_identity', sam2_boxes=0)
    entry = None if cache is None else cache['objects'].get(int(obj_id))
    if entry is None:
        return None, dict(mask_source='none', mask_status='no_current_observation', sam2_boxes=0)
    info = dict(entry['mask_info'])
    if not entry.get('roi_available', False):
        return None, info
    mask = np.zeros(tuple(cache['shape']), bool)
    bbox = entry.get('roi_bbox')
    if bbox is not None:
        x0, y0, x1, y1 = map(int, bbox)
        if not (0 <= x0 < x1 <= mask.shape[1] and 0 <= y0 < y1 <= mask.shape[0]):
            return None, dict(info, mask_status='invalid_cached_observation')
        bits = np.asarray(entry['roi_bits'], np.uint8)
        count = (y1 - y0) * (x1 - x0)
        if bits.size * 8 < count:
            return None, dict(info, mask_status='invalid_cached_observation')
        mask[y0:y1, x0:x1] = np.unpackbits(bits, count=count).reshape(y1 - y0, x1 - x0).astype(bool)
    return mask, info


def cached_raw_depth(camera, obj_id):
    cache = current_eval_observations(camera)
    if cache is not None and not cache.get('object_ids_resolved', False):
        return None
    entry = None if cache is None else cache['objects'].get(int(obj_id))
    if entry is None:
        return None
    return entry['raw_depth_indices'], entry['raw_depth_m']
