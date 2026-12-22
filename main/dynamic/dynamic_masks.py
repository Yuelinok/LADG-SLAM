"""Reconstruction masks from observed foreground, separate from tracking masks.

Camera LiDAR/depth arrays are immutable observations. Static reconstruction and
object supervision each retain one CPU mask, invalidated when observations,
box indices, calibration, or options change.
"""
import cv2
import numpy as np


MASK_DEFAULTS = dict(use_dynamic_reconstruction_mask=False,
    use_sam2_dynamic=False,
    dynamic_reconstruction_mask_dilate=2,
    dynamic_reconstruction_depth_abs_tolerance=0.3,
    dynamic_reconstruction_depth_rel_tolerance=0.03,
    dynamic_reconstruction_prune_distance=0.3)


def reconstruction_mask_config(config):
    """Small picklable Camera payload; never retain the complete run config."""
    training = config.get("Training", {}) if isinstance(config, dict) else {}
    return {"Training": {key: training.get(key, default) for key, default in MASK_DEFAULTS.items()}}


def _training(viewpoint, config):
    config = config if config is not None else getattr(viewpoint, "_dynamic_reconstruction_config", {})
    return config.get("Training", {}) if isinstance(config, dict) else {}


def _numpy(value, dtype=None):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _signature(value, content=False):
    if value is None:
        return None
    try:
        version = getattr(value, "_version", None)
    except RuntimeError:
        version = None
    if not content:
        return (id(value), tuple(getattr(value, "shape", ())),
                str(getattr(value, "dtype", "")), version)
    array = _numpy(value)
    return (id(value), array.shape, str(array.dtype), version, hash(array.tobytes()))


def _legacy(viewpoint, include_candidates, shape):
    result = None
    names = ("dynamic_image_mask", "dynamic_init_image_mask") if include_candidates else ("dynamic_image_mask",)
    for name in names:
        value = getattr(viewpoint, name, None)
        if value is None:
            continue
        value = _numpy(value, bool)
        while value.ndim > 2 and value.shape[0] == 1:
            value = value[0]
        if value.shape != shape:
            continue
        result = value.copy() if result is None else result | value
    return result


def _calibration(viewpoint):
    transform = _numpy(getattr(viewpoint, "lidar_extrinsic", None), np.float64)
    intrinsics = np.array([getattr(viewpoint, key) for key in ("fx", "fy", "cx", "cy")], float)
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-3)
            or np.linalg.det(transform[:3, :3]) <= 0
            or not np.isfinite(intrinsics).all() or min(intrinsics[:2]) <= 0):
        raise ValueError("invalid_calibration")
    return transform, intrinsics


def reconstruction_dynamic_mask(viewpoint, config=None, *, object_ids=None, include_candidates=True):
    """Return tight ``bool[H,W]`` foreground or a conservative legacy fallback.

    Each object's *observed* LiDAR points form its own hull. Known raw depths
    outside that object's depth interval preserve observed foreground/background
    surfaces. Missing depth leaves the foreground silhouette masked. Object ID
    selection never incorporates unregistered candidate IDs into modeled loss.
    ``None`` means neither valid tight metadata nor a legacy mask is available.
    """
    training = _training(viewpoint, config)
    shape = (int(viewpoint.image_height), int(viewpoint.image_width))
    sam_enabled = bool(training.get("use_sam2_dynamic", False))
    stats = dict(enabled=bool(training.get("use_dynamic_reconstruction_mask", False) or sam_enabled),
        status="disabled", fallback_reason="", used_legacy=False, boxes_total=0,
        boxes_projected=0, boxes_invalid=0, depth_cleared_pixels=0,
        depth_status="missing", mask_pixels=0, cache_hit=False, sam2_boxes=0)

    def finish(mask, status, reason=""):
        stats.update(status=status, fallback_reason=reason,
            used_legacy=status in ("disabled", "legacy_fallback") and mask is not None,
            mask_pixels=int(mask.sum()) if mask is not None else 0)
        viewpoint._dynamic_reconstruction_mask_stats = dict(stats)
        return mask

    if not stats["enabled"]:
        return finish(_legacy(viewpoint, include_candidates, shape), "disabled")
    ids = None if object_ids is None else tuple(sorted(set(map(int, object_ids))))
    cache_name = ("_dynamic_reconstruction_mask_cache" if ids is None else
                  "_dynamic_reconstruction_object_mask_cache")
    boxes = list(getattr(viewpoint, "dynamic_boxes3d", None) or [])
    if include_candidates and ids is None:
        boxes.extend(getattr(viewpoint, "dynamic_init_boxes3d", None) or [])
    if ids is not None:
        boxes = [box for box in boxes if int(box.get("id", -1)) in ids
                 and not box.get('_observation_recovery_render_only', False)]
    has_metadata = hasattr(viewpoint, "dynamic_boxes3d") or hasattr(viewpoint, "dynamic_init_boxes3d")
    if not has_metadata:
        return finish(_legacy(viewpoint, include_candidates, shape), "legacy_fallback", "missing_boxes")
    stats["boxes_total"] = len(boxes)
    if not boxes:
        key = ("empty", shape, ids, bool(include_candidates))
        cached = getattr(viewpoint, cache_name, None)
        if cached is not None and cached[0] == key:
            viewpoint._dynamic_reconstruction_mask_stats = dict(cached[2], cache_hit=True)
            return cached[1]
        result = finish(np.zeros(shape, bool), "empty")
        setattr(viewpoint, cache_name, (key, result, dict(stats)))
        return result
    try:
        raw_value = getattr(viewpoint, "lidar", None)
        if getattr(raw_value, "ndim", 0) != 2 or raw_value.shape[1] < 3:
            raise ValueError("invalid_lidar")
        transform, intrinsics = _calibration(viewpoint)
        radius = max(0, int(training.get("dynamic_reconstruction_mask_dilate", 2)))
        absolute = float(training.get("dynamic_reconstruction_depth_abs_tolerance", .3))
        relative = float(training.get("dynamic_reconstruction_depth_rel_tolerance", .03))
        if not np.isfinite([absolute, relative]).all() or min(absolute, relative) < 0:
            raise ValueError("invalid_depth_tolerance")
        depth_value = getattr(viewpoint, "lidar_depth_raw", None)
        frame_uid = int(getattr(viewpoint, 'uid', -1))
        key = (ids, bool(include_candidates), shape, radius, absolute, relative, sam_enabled, frame_uid,
            _signature(raw_value), _signature(depth_value),
            _signature(getattr(viewpoint, "lidar_extrinsic", None), True), tuple(intrinsics),
            tuple((int(box.get("id", -1)), _signature(box.get("point_indices"), True),
                (_signature(box.get('sam2_mask_bits')), repr(box.get('sam2_mask_shape', ())),
                 box.get('sam2_mask_uid'), bool(box.get('sam2_mask_valid', False)))
                if sam_enabled or box.get('_observation_recovery_render_only', False) else None)
                for box in boxes))
        cached = getattr(viewpoint, cache_name, None)
        if cached is not None and cached[0] == key:
            viewpoint._dynamic_reconstruction_mask_stats = dict(cached[2], cache_hit=True)
            return cached[1]
        raw = _numpy(raw_value)
        depth = None
        if depth_value is not None:
            candidate = _numpy(depth_value, np.float32)
            while candidate.ndim > 2 and candidate.shape[0] == 1:
                candidate = candidate[0]
            if candidate.shape == shape:
                depth = candidate
                stats["depth_status"] = "raw_depth"
            else:
                stats["depth_status"] = "invalid_shape"
        mask = np.zeros(shape, bool)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)) if radius else None
        for box in boxes:
            foreground = None
            if sam_enabled or box.get('_observation_recovery_render_only', False):
                from main.dynamic.sam2_geometry import unpack_instance_mask
                foreground = unpack_instance_mask(box, shape=shape, uid=frame_uid)
            indices = _numpy(box.get("point_indices", []), np.int64).reshape(-1)
            minimum = 1 if foreground is not None else 3
            if len(indices) < minimum or np.any((indices < 0) | (indices >= len(raw))):
                stats["boxes_invalid"] += 1
                continue
            points = np.asarray(raw[indices, :3], np.float64) @ transform[:3, :3].T + transform[:3, 3]
            points = points[np.isfinite(points).all(axis=1) & (points[:, 2] > .1)]
            if len(points) < minimum:
                stats["boxes_invalid"] += 1
                continue
            if foreground is None:
                uv = points[:, :2] / points[:, 2:3] * intrinsics[:2] + intrinsics[2:]
                if uv[:, 0].max() < 0 or uv[:, 0].min() >= shape[1] or uv[:, 1].max() < 0 or uv[:, 1].min() >= shape[0]:
                    continue
                uv = np.clip(uv, [0, 0], [shape[1] - 1, shape[0] - 1]).astype(np.int32)
                foreground = np.zeros(shape, np.uint8)
                cv2.fillConvexPoly(foreground, cv2.convexHull(uv), 1)
                if kernel is not None:
                    foreground = cv2.dilate(foreground, kernel)
                foreground = foreground.astype(bool)
            else:
                stats['sam2_boxes'] += 1
            if depth is not None:
                tolerance = absolute + relative * float(points[:, 2].max())
                outside = np.isfinite(depth) & (depth > 0) & (
                    (depth < points[:, 2].min() - tolerance) | (depth > points[:, 2].max() + tolerance))
                stats["depth_cleared_pixels"] += int((foreground & outside).sum())
                foreground &= ~outside
            mask |= foreground
            stats["boxes_projected"] += 1
        if stats["boxes_invalid"]:
            # Missing point evidence must not silently admit dynamic returns.
            # Model-specific loss can safely skip unsupported boxes rather than
            # supervising unrelated objects through a broad global legacy mask.
            fallback = _legacy(viewpoint, include_candidates, shape) if ids is None else np.zeros(shape, bool)
            return finish(fallback, "legacy_fallback", "invalid_box_point_indices")
        result = finish(mask, "tight")
        setattr(viewpoint, cache_name, (key, result, dict(stats)))
        return result
    except (AttributeError, TypeError, ValueError, RuntimeError, OverflowError) as error:
        return finish(_legacy(viewpoint, include_candidates, shape) if ids is None else np.zeros(shape, bool),
                      "legacy_fallback", str(error) or "invalid_metadata")


def reconstruction_dynamic_prune_mask(viewpoint, points_lidar, config=None):
    """Gate AABB pruning by true dynamic evidence; enabled missing evidence skips.

    A malformed/missing raw label mask falls back to observed box point indices,
    never to every raw return inside the expanded AABB. ``None`` preserves the
    legacy behavior only while the reconstruction feature is disabled.
    """
    training = _training(viewpoint, config)
    if not training.get("use_dynamic_reconstruction_mask", False):
        return None
    candidate = _numpy(points_lidar, np.float64).reshape(-1, 3)
    keep = np.zeros(len(candidate), bool)
    stats = dict(status="skip_missing_evidence", candidates=len(candidate), supported=0)
    try:
        raw = _numpy(getattr(viewpoint, "lidar", None), np.float64)
        if raw.ndim != 2 or raw.shape[1] < 3:
            raise ValueError("invalid_lidar")
        labels = getattr(viewpoint, "dynamic_lidar_mask", None)
        if labels is not None and _numpy(labels).shape == (len(raw),):
            evidence = raw[_numpy(labels, bool), :3]
            stats["evidence_source"] = "raw_labels"
        else:
            boxes = list(getattr(viewpoint, "dynamic_boxes3d", None) or [])
            boxes.extend(getattr(viewpoint, "dynamic_init_boxes3d", None) or [])
            indices = [_numpy(box.get("point_indices", []), np.int64).reshape(-1) for box in boxes]
            indices = np.unique(np.concatenate(indices)) if indices else np.empty(0, np.int64)
            indices = indices[(indices >= 0) & (indices < len(raw))]
            evidence = raw[indices, :3]
            stats["evidence_source"] = "box_point_indices"
        evidence = evidence[np.isfinite(evidence).all(axis=1)]
        if not len(evidence):
            raise ValueError("missing_dynamic_evidence")
        distance = float(training.get("dynamic_reconstruction_prune_distance", .3))
        if not np.isfinite(distance) or distance <= 0:
            raise ValueError("invalid_prune_distance")
        from scipy.spatial import cKDTree
        finite = np.isfinite(candidate).all(axis=1)
        keep[finite] = cKDTree(evidence).query(candidate[finite], k=1)[0] <= distance
        mask = reconstruction_dynamic_mask(viewpoint, config)
        transform, intrinsics = _calibration(viewpoint)
        points = candidate @ transform[:3, :3].T + transform[:3, 3]
        positive = finite & (points[:, 2] > .1)
        uv = np.zeros((len(points), 2), np.int64)
        uv[positive] = np.rint(points[positive, :2] / points[positive, 2:3] * intrinsics[:2] + intrinsics[2:]).astype(np.int64)
        visible = positive & (uv[:, 0] >= 0) & (uv[:, 0] < viewpoint.image_width) & (uv[:, 1] >= 0) & (uv[:, 1] < viewpoint.image_height)
        image_gate = np.zeros(len(points), bool)
        if mask is not None:
            image_gate[visible] = mask[uv[visible, 1], uv[visible, 0]]
        keep &= image_gate
        stats.update(status="evidence_gate", supported=int(keep.sum()))
    except (AttributeError, TypeError, ValueError, RuntimeError, OverflowError) as error:
        keep[:] = False
        stats["reason"] = str(error)
    viewpoint._dynamic_reconstruction_prune_stats = stats
    return keep
