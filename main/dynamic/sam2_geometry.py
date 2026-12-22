"""CPU geometry and per-instance masks for MotionBEV-guided SAM2.

This module does not import SAM2/PyTorch or read MotionBEV membership labels.
It cannot create depth: every returned integer indexes the supplied raw scan.
The geometry gates are chosen without held-out object labels. A caller may
withhold some original seeds for evaluation, but must pass only its input seeds.

Required observation keys: ``lidar`` (N,3/4), and either ``xyz_camera`` or
``lidar_extrinsic``/``extrinsic``. Precomputed ``uv`` and ``depth`` are preferred;
otherwise ``K`` or the rectified projection/intrinsics provide projection.
Ground estimation assumes KITTI LiDAR +Z is up. It uses visible nearby returns
outside the supplied mask, and is skipped unless a broad horizontal plane has
enough support. Original finite, positive-depth seeds are always preserved,
including seeds outside the supplied silhouette; gates apply to *new* points.
"""

from collections import deque
from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree


DEPTH_MARGIN_METERS = .45
CONNECTIVITY_RADIUS_METERS = .35
ZBUFFER_TOLERANCE_METERS = .10
GROUND_MIN_CLEARANCE_METERS = .12


def _numpy(value, dtype=None):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _training(config):
    return config.get('Training', {}) if isinstance(config, dict) else {}


def _option(config, key, default, minimum, maximum):
    value = float(_training(config).get(key, default))
    if not np.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError('invalid SAM2 geometry option: ' + key)
    return value


def _observation(camera):
    if isinstance(camera, Mapping) or isinstance(camera, (str, Path)):
        return _read(camera)
    observation = {}
    for name in ('lidar', 'xyz_camera', 'lidar_extrinsic', 'extrinsic', 'uv', 'depth',
                 'K', 'lidar_projection', 'fx', 'fy', 'cx', 'cy'):
        value = getattr(camera, name, None)
        if value is not None:
            # Camera.depth may be an image; projected per-return depth is
            # instead computed from calibration for ordinary Camera objects.
            if name == 'depth' and getattr(value, 'ndim', 0) != 1:
                continue
            observation[name] = _numpy(value)
    return observation


def _read(observation):
    if isinstance(observation, (str, Path)):
        with np.load(str(observation), allow_pickle=False) as packet:
            # Deliberately do not load labels, dynamic_mask, or obj_* fields.
            return {key: packet[key] for key in (
                "lidar", "xyz_camera", "lidar_extrinsic", "extrinsic", "uv",
                "depth", "K", "lidar_projection", "fx", "fy", "cx", "cy"
            ) if key in packet.files}
    return observation


def _project(observation, shape):
    raw = np.asarray(observation["lidar"], np.float64)
    if raw.ndim != 2 or raw.shape[1] < 3:
        raise ValueError("lidar must have shape (N, >=3)")
    raw = raw[:, :3]
    n = len(raw)
    if "xyz_camera" in observation:
        camera = np.asarray(observation["xyz_camera"], np.float64)
    else:
        transform = observation.get("lidar_extrinsic", observation.get("extrinsic"))
        if transform is None:
            raise ValueError("xyz_camera or a LiDAR-to-camera extrinsic is required")
        transform = np.asarray(transform, np.float64)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("invalid LiDAR-to-camera extrinsic")
        camera = raw @ transform[:3, :3].T + transform[:3, 3]
    if camera.shape != (n, 3):
        raise ValueError("xyz_camera must have shape (N,3)")
    depth = np.asarray(observation.get("depth", camera[:, 2]), np.float64).reshape(-1)
    if depth.shape != (n,):
        raise ValueError("depth must have shape (N,)")
    if "uv" in observation:
        uv = np.asarray(observation["uv"], np.float64)
    else:
        intrinsics = observation.get("K")
        if intrinsics is None and "lidar_projection" in observation:
            intrinsics = np.asarray(observation["lidar_projection"])[:3, :3]
        if intrinsics is None and all(key in observation for key in ("fx", "fy", "cx", "cy")):
            intrinsics = [[float(observation["fx"]), 0, float(observation["cx"])],
                          [0, float(observation["fy"]), float(observation["cy"])], [0, 0, 1]]
        if intrinsics is None:
            raise ValueError("uv, K, or intrinsics are required")
        projected = camera @ np.asarray(intrinsics, np.float64).T
        with np.errstate(invalid="ignore", divide="ignore"):
            uv = projected[:, :2] / projected[:, 2:3]
    if uv.shape != (n, 2):
        raise ValueError("uv must have shape (N,2)")
    finite = (np.isfinite(raw).all(1) & np.isfinite(camera).all(1)
              & np.isfinite(depth) & (depth > .1))
    pixel = np.zeros((n, 2), np.int64)
    valid_uv = np.isfinite(uv).all(1)
    # Avoid undefined float-to-int conversions on malformed observations.
    bounded = valid_uv & (np.abs(uv).max(1) < 2 ** 30)
    pixel[bounded] = np.rint(uv[bounded]).astype(np.int64)
    height, width = shape
    visible = (finite & bounded & (pixel[:, 0] >= 0) & (pixel[:, 0] < width)
               & (pixel[:, 1] >= 0) & (pixel[:, 1] < height))
    flat_pixel = np.zeros(n, np.int64)
    flat_pixel[visible] = pixel[visible, 1] * width + pixel[visible, 0]
    return raw, depth, finite, visible, flat_pixel, uv


def _ground_plane(raw, visible, in_mask, seeds):
    """Estimate a supported local road plane without target/held-out labels."""
    info = dict(status="skipped", reason="insufficient_surrounding_returns",
                nearby_points=0, supporting_points=0, clearance=GROUND_MIN_CLEARANCE_METERS)
    if len(seeds) < 2:
        info["reason"] = "insufficient_seed_points"
        return None, info
    center = np.median(raw[seeds, :2], axis=0)
    radius = min(4., max(2.5, float(np.linalg.norm(np.ptp(raw[seeds, :2], axis=0))) + 1.))
    neighborhood = (visible & ~in_mask
                    & (np.linalg.norm(raw[:, :2] - center, axis=1) <= radius))
    points = raw[neighborhood]
    info.update(nearby_points=len(points), neighborhood_radius=radius)
    if len(points) < 30:
        return None, info
    # Start with the low horizontal layer; robustly refit only its supporting
    # measured returns, never with object-specific membership labels.
    low = points[:, 2] <= np.quantile(points[:, 2], .25) + .10
    if int(low.sum()) < 20:
        info["reason"] = "insufficient_low_layer"
        return None, info
    support = points[low]
    coefficients = None
    for _ in range(3):
        design = np.c_[support[:, :2], np.ones(len(support))]
        if np.linalg.matrix_rank(design) < 3:
            info["reason"] = "degenerate_plane_support"
            return None, info
        coefficients = np.linalg.lstsq(design, support[:, 2], rcond=None)[0]
        residual = np.abs(points[:, 2] - np.c_[points[:, :2], np.ones(len(points))] @ coefficients)
        support = points[residual <= .06]
        if len(support) < 25:
            info["reason"] = "insufficient_plane_inliers"
            return None, info
    span = np.ptp(support[:, :2], axis=0)
    covariance = np.cov(support[:, :2].T)
    if np.min(span) < .6 or np.linalg.eigvalsh(covariance)[0] < .02:
        info["reason"] = "narrow_plane_support"
        return None, info
    if float(np.linalg.norm(coefficients[:2])) > np.tan(np.deg2rad(12.)):
        info["reason"] = "plane_not_horizontal"
        return None, info
    seed_height = raw[seeds, 2] - np.c_[raw[seeds, :2], np.ones(len(seeds))] @ coefficients
    if np.median(seed_height) < .25 or np.quantile(seed_height, .1) < -.1:
        info["reason"] = "plane_not_below_seed_object"
        return None, info
    info.update(status="estimated", reason="supported_horizontal_surrounding_plane",
                supporting_points=len(support), support_fraction=len(support) / len(points),
                span_xy=span.tolist(), coefficients_z_eq_ax_by_c=coefficients.tolist(),
                median_seed_clearance=float(np.median(seed_height)))
    return coefficients, info


def complete_points(observation_npz_or_dict, mask, seed_indices, config=None):
    """Return sorted unique raw indices and JSON-serializable gate statistics.

    This function receives only the input seeds. Do not pass held-out indices as
    seeds: withheld recovery is measured by the caller after inference finishes.
    Empty/unsupported seeds cause zero new insertions, not guessed 3D depth.
    """
    mask = np.asarray(mask)
    while mask.ndim > 2 and mask.shape[0] == 1:
        mask = mask[0]
    if mask.ndim != 2:
        raise ValueError("mask must have shape (H,W)")
    mask = mask.astype(bool, copy=False)
    observation = _observation(observation_npz_or_dict)
    raw, depth, finite, visible, pixels, _ = _project(observation, mask.shape)
    depth_margin = _option(config, 'sam2_completion_depth_margin', DEPTH_MARGIN_METERS, .01, 5.)
    connectivity = _option(config, 'sam2_completion_connectivity_radius', CONNECTIVITY_RADIUS_METERS, .01, 2.)
    zbuffer_tolerance = _option(config, 'sam2_completion_zbuffer_tolerance', ZBUFFER_TOLERANCE_METERS, 0., 1.)
    ground_clearance = _option(config, 'sam2_completion_ground_clearance', GROUND_MIN_CLEARANCE_METERS, 0., .5)
    supplied = np.asarray(seed_indices)
    if supplied.size and (not np.issubdtype(supplied.dtype, np.integer)):
        raise ValueError("seed_indices must contain integer raw scan indices")
    supplied = supplied.astype(np.int64, copy=False).reshape(-1)
    bounded_seed = np.unique(supplied[(supplied >= 0) & (supplied < len(raw))])
    seeds = bounded_seed[finite[bounded_seed]]
    in_mask = np.zeros(len(raw), bool)
    in_mask[visible] = mask.ravel()[pixels[visible]]
    zbuffer = np.full(mask.size, np.inf)
    # All raw returns compete before masking, label removal, or seed selection.
    np.minimum.at(zbuffer, pixels[visible], depth[visible])
    front = np.zeros(len(raw), bool)
    front[visible] = depth[visible] <= zbuffer[pixels[visible]] + zbuffer_tolerance
    anchors = seeds[in_mask[seeds] & front[seeds]]
    stats = dict(raw_points=len(raw), supplied_seed_count=len(supplied),
                 valid_seed_count=len(seeds), seed_points_in_mask=int(in_mask[seeds].sum()),
                 seed_anchor_count=len(anchors), input_seed_indices_only=True,
                 motionbev_labels_used_for_gating=False, synthetic_points_created=0,
                 mask_pixels=int(mask.sum()), visible_raw_points=int(visible.sum()),
                 in_mask_raw_points=int(in_mask.sum()), added_count=0,
                 accepted_count=len(seeds), parameters=dict(
                     depth_margin_m=depth_margin,
                     connectivity_radius_m=connectivity,
                     zbuffer_tolerance_m=zbuffer_tolerance,
                     ground_min_clearance_m=ground_clearance),
                 ground=dict(status="skipped", reason="no_masked_visible_seed_anchor"))
    if not len(anchors):
        stats["status"] = "seeds_preserved_without_supported_growth"
        return seeds, stats
    fresh = in_mask.copy()
    fresh[seeds] = False
    initial = int(fresh.sum())
    fresh &= front
    stats["rejected_occluded"] = initial - int(fresh.sum())
    lower, upper = np.quantile(depth[anchors], [.05, .95]) + [-depth_margin, depth_margin]
    stats["seed_depth_interval_m"] = [float(lower), float(upper)]
    before = int(fresh.sum())
    fresh &= (depth >= lower) & (depth <= upper)
    stats["rejected_depth_layer"] = before - int(fresh.sum())
    if _training(config).get('sam2_completion_ground_filter', True):
        plane, ground_stats = _ground_plane(raw, visible, in_mask, anchors)
    else:
        plane, ground_stats = None, dict(status='disabled', reason='configured_off')
    ground_stats['clearance'] = ground_clearance
    stats["ground"] = ground_stats
    before = int(fresh.sum())
    if plane is not None:
        rows = np.flatnonzero(fresh)
        clearance = raw[rows, 2] - np.c_[raw[rows, :2], np.ones(len(rows))] @ plane
        fresh[rows[clearance < ground_clearance]] = False
    stats["rejected_ground"] = before - int(fresh.sum())
    candidates = np.flatnonzero(fresh)
    all_rows = np.r_[anchors, candidates]
    # Breadth-first growth permits recovery of a connected visible surface,
    # with every graph edge bounded in 3D and no unmeasured interpolation.
    tree = cKDTree(raw[all_rows])
    visited = np.zeros(len(all_rows), bool)
    visited[:len(anchors)] = True
    pending = deque(range(len(anchors)))
    while pending:
        row = pending.popleft()
        neighbors = np.asarray(tree.query_ball_point(raw[all_rows[row]], connectivity), np.int64)
        new = neighbors[~visited[neighbors]]
        visited[new] = True
        pending.extend(new.tolist())
    recovered = candidates[visited[len(anchors):]]
    accepted = np.unique(np.r_[seeds, recovered]).astype(np.int64, copy=False)
    stats.update(status="measured_points_recovered", candidates_after_geometry=len(candidates),
                 rejected_connectivity=len(candidates) - len(recovered),
                 added_count=len(recovered), accepted_count=len(accepted))
    return accepted, stats


def pack_instance_mask(mask, uid):
    """Compact immutable per-object Camera payload, with explicit frame identity."""
    mask = _numpy(mask, bool)
    if mask.ndim != 2 or min(mask.shape) <= 0:
        raise ValueError('SAM2 instance mask must have nonempty shape (H,W)')
    return dict(sam2_mask_bits=np.packbits(mask.reshape(-1)),
                sam2_mask_shape=tuple(map(int, mask.shape)), sam2_mask_uid=int(uid),
                sam2_mask_valid=bool(mask.any()))


def unpack_instance_mask(box, shape=None, uid=None):
    """Return an independent bool mask; stale/malformed packets are not masks."""
    try:
        if not bool(box.get('sam2_mask_valid', False)):
            return None
        stored_shape = tuple(map(int, box.get('sam2_mask_shape', ())))
        if (len(stored_shape) != 2 or min(stored_shape) <= 0
                or (shape is not None and stored_shape != tuple(shape))
                or (uid is not None and int(box.get('sam2_mask_uid', -1)) != int(uid))):
            return None
        bits = _numpy(box.get('sam2_mask_bits'))
        count = int(np.prod(stored_shape))
        if bits.dtype != np.uint8 or bits.ndim != 1 or len(bits) != (count + 7) // 8:
            return None
        return np.unpackbits(bits, count=count).reshape(stored_shape).astype(bool)
    except (TypeError, ValueError, OverflowError):
        return None


def copy_instance_mask_fields(box):
    """Preserve only well-formed SAM payloads when backend IDs are remapped."""
    mask = unpack_instance_mask(box)
    if mask is None:
        return {}
    return pack_instance_mask(mask, box.get('sam2_mask_uid', -1))


def merge_instance_mask_fields(box_a, box_b):
    """Union matching current-frame instances; never combine different frames."""
    a, b = unpack_instance_mask(box_a), unpack_instance_mask(box_b)
    if a is None:
        return copy_instance_mask_fields(box_b)
    if b is None:
        return copy_instance_mask_fields(box_a)
    uid_a, uid_b = int(box_a.get('sam2_mask_uid', -1)), int(box_b.get('sam2_mask_uid', -1))
    if uid_a != uid_b or a.shape != b.shape:
        # Keeping an arbitrary source would silently drop one member of the
        # merged target. Force its established LiDAR-hull fallback instead.
        return {}
    return pack_instance_mask(a | b, uid_a)


def sam2_surface_ground_keep(points_lidar, box, frame_uid, training):
    """Current-frame SAM surface floor without changing association boxes.

    ``None`` leaves the caller's legacy ground logic active. Current valid SAM
    packets use a measured road plane, or the lower of association-box and
    accepted-measurement minima when no sufficiently supported plane exists.
    """
    if not training.get('use_sam2_dynamic', False) or unpack_instance_mask(box, uid=frame_uid) is None:
        return None
    points = _numpy(points_lidar, np.float64).reshape(-1, 3)
    if not training.get('dynamic_filter_ground_points', True):
        return np.ones(len(points), bool)
    plane = _numpy(box.get('sam2_ground_plane', []), np.float64).reshape(-1)
    if plane.shape == (3,) and np.isfinite(plane).all():
        clearance = float(training.get('sam2_completion_ground_clearance', GROUND_MIN_CLEARANCE_METERS))
        if not np.isfinite(clearance) or clearance < 0:
            return np.zeros(len(points), bool)
        heights = points[:, 2] - (points[:, :2] @ plane[:2] + plane[2])
        return np.isfinite(points).all(1) & (heights >= clearance)
    bounds = _numpy(box.get('box_min', []), np.float64).reshape(-1)
    geometry = _numpy(box.get('sam2_geometry_min', []), np.float64).reshape(-1)
    floors = [value[2] for value in (bounds, geometry) if value.shape == (3,) and np.isfinite(value).all()]
    if not floors:
        return None
    margin = float(training.get('dynamic_lidar_ground_filter_margin', .25))
    if margin <= 0:
        return np.ones(len(points), bool)
    return np.isfinite(points).all(1) & (points[:, 2] > min(floors) + margin)


def _seed_rows(indices, finite, visible=None):
    values = _numpy(indices, np.int64).reshape(-1)
    values = np.unique(values[(values >= 0) & (values < len(finite))])
    keep = finite[values]
    if visible is not None:
        keep &= visible[values]
    return values[keep]


def _spread_sample(uv, rows, limit):
    rows = np.asarray(rows, np.int64)
    if not len(rows) or limit <= 0:
        return np.empty(0, np.int64)
    if len(rows) > 2048:
        rows = rows[np.unique(np.linspace(0, len(rows) - 1, 2048).astype(np.int64))]
    points = uv[rows]
    selected = [int(np.argmin(np.linalg.norm(points - np.median(points, axis=0), axis=1)))]
    distance = np.linalg.norm(points - points[selected[0]], axis=1)
    while len(selected) < min(int(limit), len(rows)):
        distance[selected] = -1
        index = int(distance.argmax())
        selected.append(index)
        distance = np.minimum(distance, np.linalg.norm(points - points[index], axis=1))
    return rows[selected]


def prompt_from_camera(camera, box, config):
    """Well-spread projected foreground and independently evidenced negatives.

    MotionBEV non-dynamic labels are deliberately not negative evidence. A new
    source must have image separation plus depth separation or measured road
    support. A partial seed cloud's lowest point does not define the ground.
    """
    shape = (int(camera.image_height), int(camera.image_width))
    observation = _observation(camera)
    raw, depth, finite, visible, pixels, uv = _project(observation, shape)
    # Preserve the detector seeds even if this box has already accumulated SAM
    # completion, so prompts cannot recursively reinforce their own additions.
    seed_input = box.get('motionbev_point_indices', box.get('point_indices', []))
    seeds = _seed_rows(seed_input, finite)
    visible_seeds = seeds[visible[seeds]]
    count = int(_option(config, 'sam2_prompt_positive_points', 16, 1, 64))
    positive = _spread_sample(uv, visible_seeds, count)
    negative = np.empty(0, np.int64)
    ground = dict(status='skipped', reason='no_visible_seed')
    if len(visible_seeds):
        low, high = uv[visible_seeds].min(0), uv[visible_seeds].max(0)
        guard = np.zeros(shape, np.uint8)
        points = np.rint(uv[visible_seeds]).astype(np.int32)
        if len(points) >= 3:
            cv2.fillConvexPoly(guard, cv2.convexHull(points), 1)
        else:
            guard.ravel()[pixels[visible_seeds]] = 1
        guard = cv2.dilate(guard, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
        outside = np.ones(len(raw), bool)
        outside[visible] = guard.ravel()[pixels[visible]] == 0
        local = ((uv >= low - [70, 60]) & (uv <= high + [70, 60])).all(1)
        separate_depth = (depth < depth[visible_seeds].min() - 1.5) | (depth > depth[visible_seeds].max() + 1.5)
        plane, ground = _ground_plane(raw, visible, guard.astype(bool).ravel()[pixels].reshape(-1), visible_seeds)
        on_ground = np.zeros(len(raw), bool)
        if plane is not None:
            height = raw[:, 2] - (raw[:, :2] @ plane[:2] + plane[2])
            on_ground = np.abs(height) <= .06
        # Being below partial head/shoulder seeds does not prove ground: doing
        # so would turn the missing legs into destructive negative prompts.
        candidates = np.flatnonzero(visible & outside & local & (separate_depth | on_ground))
        candidates = np.setdiff1d(candidates, seeds)
        negative_count = int(_option(config, 'sam2_prompt_negative_points', 8, 0, 32))
        negative = _spread_sample(uv, candidates, negative_count)
    coords = np.r_[uv[positive], uv[negative]].astype(np.float32)
    labels = np.r_[np.ones(len(positive)), np.zeros(len(negative))].astype(np.int32)
    return dict(points=coords, labels=labels, seed_indices=seeds,
                pool_indices=visible_seeds, positive_indices=positive, negative_indices=negative,
                stats=dict(seed_count=len(seeds), visible_seed_count=len(visible_seeds),
                           raw_seed_points=len(seeds), visible_seed_points=len(visible_seeds),
                           positive_count=len(positive), negative_count=len(negative),
                           negative_ground_evidence_status=ground['status'],
                           negative_membership_labels_used=False))


def clean_instance_mask(mask, camera, seed_indices, config, *, previous=None):
    """Keep seed-connected image components and reject unsupported scene masks.

    A tiny LiDAR hull never defines a maximum allowed object area. With no
    current visible seed this returns no reconstruction mask; raw SAM memory
    can still continue 2D tracking in the worker without creating 3D evidence.
    """
    shape = (int(camera.image_height), int(camera.image_width))
    mask = _numpy(mask, bool)
    while mask.ndim > 2 and mask.shape[0] == 1:
        mask = mask[0]
    stats = dict(valid=False, reason='invalid_mask_shape', seed_count=int(np.asarray(seed_indices).size),
                 visible_seed_count=0, input_mask_pixels=int(mask.sum()),
                 mask_pixels=0, removed_unanchored_pixels=0, depth_cleared_pixels=0)
    if mask.shape != shape:
        return None, stats
    if not mask.any():
        stats['reason'] = 'empty_mask'
        return None, stats
    observation = _observation(camera)
    raw, depth, finite, visible, pixels, uv = _project(observation, shape)
    seeds = _seed_rows(seed_indices, finite)
    anchors = seeds[visible[seeds]]
    stats.update(seed_count=len(seeds), visible_seed_count=len(anchors))
    if not len(anchors):
        stats['reason'] = 'no_visible_seed_anchor'
        return None, stats
    radius = int(_option(config, 'sam2_mask_seed_radius', 3, 0, 16))
    seed_map = np.zeros(shape, np.uint8)
    seed_map.ravel()[pixels[anchors]] = 1
    if radius:
        seed_map = cv2.dilate(seed_map, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1)))

    def anchored_components(value):
        count, components = cv2.connectedComponents(value.astype(np.uint8), connectivity=8)
        keep = np.unique(components[seed_map.astype(bool) & value])
        keep = keep[keep > 0]
        return np.isin(components, keep) if len(keep) else np.zeros(shape, bool), len(keep), count-1

    cleaned, kept_components, components = anchored_components(mask)
    stats.update(input_components=components, kept_components=kept_components,
                 removed_unanchored_pixels=int(mask.sum() - cleaned.sum()))
    raw_depth = getattr(camera, 'lidar_depth_raw', None)
    if raw_depth is not None:
        raw_depth = np.squeeze(_numpy(raw_depth, np.float32))
        if raw_depth.shape == shape:
            absolute = float(_training(config).get('dynamic_reconstruction_depth_abs_tolerance', .3))
            relative = float(_training(config).get('dynamic_reconstruction_depth_rel_tolerance', .03))
            tolerance = absolute + relative * float(depth[anchors].max())
            outside = np.isfinite(raw_depth) & (raw_depth > 0) & ((raw_depth < depth[anchors].min()-tolerance)
                                                                            | (raw_depth > depth[anchors].max()+tolerance))
            stats['depth_cleared_pixels'] = int((cleaned & outside).sum())
            cleaned &= ~outside
            cleaned, _, _ = anchored_components(cleaned)
    area = int(cleaned.sum())
    stats['mask_pixels'] = area
    if area == 0:
        stats['reason'] = 'no_seed_connected_component'
        return None, stats
    max_fraction = _option(config, 'sam2_mask_max_image_fraction', .35, .01, 1.)
    if area > mask.size * max_fraction:
        stats['reason'] = 'mask_exceeds_image_area_bound'
        return None, stats
    dilated = cv2.dilate(cleaned.astype(np.uint8), np.ones((2*radius+1, 2*radius+1), np.uint8)) if radius else cleaned
    coverage = float(dilated.ravel()[pixels[anchors]].mean())
    stats['seed_coverage'] = coverage
    if coverage < _option(config, 'sam2_mask_min_seed_coverage', .35, 0., 1.):
        stats['reason'] = 'insufficient_seed_coverage'
        return None, stats
    from main.dynamic.sam2_mask_quality import validate_mask_quality
    quality = validate_mask_quality(cleaned, camera, anchors, config, previous,
        projected=(uv[anchors], depth[anchors], pixels[anchors]))
    stats['quality'] = quality
    if not quality['valid']:
        stats['reason'] = quality['reason']
        return None, stats
    stats.update(valid=True, reason='seed_connected_depth_protected')
    return cleaned, stats
