"""CPU checks for reliable silhouettes and exclusive current-frame ownership.

LiDAR seeds are incomplete foreground evidence, not a silhouette. Geometry
therefore rejects grossly unsupported masks with a generous metric margin; it
never clips a valid object to its sparse convex hull. Temporal state contains
only masks that the caller has committed, not arbitrary video predictions.
"""
import cv2
import numpy as np


def _option(config, name, default, low, high):
    value = float(config.get('Training', {}).get(name, default))
    if not np.isfinite(value) or not low <= value <= high:
        raise ValueError('invalid SAM2 quality option: ' + name)
    return value


def seed_projection(camera, seed_indices):
    # Lazy import avoids a circular module dependency and any SAM/torch import.
    from main.dynamic.sam2_geometry import _observation, _project, _seed_rows
    shape = (int(camera.image_height), int(camera.image_width))
    _, depth, finite, visible, pixels, uv = _project(_observation(camera), shape)
    rows = _seed_rows(seed_indices, finite)
    rows = rows[visible[rows]]
    return uv[rows], depth[rows], pixels[rows]


def mask_history(mask, camera, seed_indices, *, quality=None):
    if quality is not None and 'seed_center' in quality:
        center, median_depth = np.asarray(quality['seed_center']), float(quality['seed_median_depth_m'])
    else:
        points, depth, _ = seed_projection(camera, seed_indices)
        if not len(points):
            return None
        center, median_depth = np.median(points, axis=0), float(np.median(depth))
    return dict(mask=np.asarray(mask, bool).copy(), uid=int(camera.uid),
                center=center, depth=median_depth)


def validate_mask_quality(mask, camera, seed_indices, config, previous=None, *, projected=None):
    """Return quality facts; no unknown-depth pixels become depth evidence."""
    stats = dict(valid=True, reason='quality_checks_disabled')
    if not config.get('Training', {}).get('sam2_mask_quality_enabled', True):
        return stats
    points, depth, _ = seed_projection(camera, seed_indices) if projected is None else projected
    if not len(points) or not np.any(mask):
        return dict(valid=False, reason='no_visible_seed_anchor')
    mask = np.asarray(mask, bool)
    yy, xx = np.nonzero(mask)
    low, high = points.min(0), points.max(0)
    median_depth = float(np.median(depth))
    metric_margin = _option(config, 'sam2_mask_geometry_margin_m', 2., .1, 20.)
    minimum_margin = _option(config, 'sam2_mask_geometry_min_margin_px', 12., 0., 256.)
    fx = abs(float(getattr(camera, 'fx', 0.)))
    fy = abs(float(getattr(camera, 'fy', fx)))
    if not np.isfinite([fx, fy]).all():
        raise ValueError('nonfinite camera focal length for SAM2 mask quality')
    # Partial heads/roofs and sparse distant returns can expand substantially.
    # Existing measured width/height also increases this uncertainty envelope.
    padding = np.maximum(np.maximum(minimum_margin,
        np.array([fx, fy]) * metric_margin / max(median_depth, .1)), (high-low) * .5)
    inside = ((xx >= low[0]-padding[0]) & (xx <= high[0]+padding[0])
              & (yy >= low[1]-padding[1]) & (yy <= high[1]+padding[1]))
    outside_fraction = float(1.-inside.mean())
    stats.update(reason='geometry_and_temporal_consistent',
        geometry_envelope_low=(low-padding).tolist(), geometry_envelope_high=(high+padding).tolist(),
        geometry_outside_fraction=outside_fraction, mask_pixels=int(mask.sum()),
        seed_center=np.median(points, axis=0).tolist(), seed_median_depth_m=median_depth)
    maximum_outside = _option(config, 'sam2_mask_max_unsupported_fraction', .25, 0., 1.)
    if outside_fraction > maximum_outside:
        stats.update(valid=False, reason='mask_exceeds_seed_geometry_envelope')
        return stats
    max_age = int(_option(config, 'sam2_mask_quality_history_frames', 5, 0, 100))
    if previous is None or not 0 < int(camera.uid)-int(previous['uid']) <= max_age:
        return stats
    old = np.asarray(previous['mask'], bool)
    if old.shape != mask.shape or not old.any():
        return stats
    # Follow measured image motion and expected perspective size. A translation
    # alone must not be mistaken for a switch or a low-overlap mask.
    scale = float(np.clip(previous['depth'] / max(median_depth, .1), .5, 2.))
    translation = np.median(points, axis=0) - scale*np.asarray(previous['center'])
    transform = np.array([[scale, 0., translation[0]], [0., scale, translation[1]]], np.float32)
    transported = cv2.warpAffine(old.astype(np.uint8), transform,
        (mask.shape[1], mask.shape[0]), flags=cv2.INTER_NEAREST).astype(bool)
    expected_area = int(transported.sum())
    if expected_area < 8:
        return stats
    ratio = float(mask.sum() / expected_area)
    union = int((mask | transported).sum())
    overlap = float((mask & transported).sum() / max(union, 1))
    stats.update(temporal_reference_uid=int(previous['uid']), temporal_area_ratio=ratio,
                 temporal_iou=overlap, temporal_depth_scale=scale)
    maximum_growth = _option(config, 'sam2_mask_max_temporal_growth', 3., 1., 100.)
    minimum_size = _option(config, 'sam2_mask_min_temporal_size', .25, 0., 1.)
    minimum_overlap = _option(config, 'sam2_mask_min_temporal_iou', .1, 0., 1.)
    if ratio > maximum_growth:
        stats.update(valid=False, reason='mask_temporal_area_spike')
    elif ratio < minimum_size:
        stats.update(valid=False, reason='mask_temporal_area_collapse')
    elif overlap < minimum_overlap:
        stats.update(valid=False, reason='mask_temporal_position_inconsistent')
    return stats


def exclusive_instance_masks(masks, camera, originals, config):
    """Assign overlap by nearest independent seed; ties stay unassigned.

    Original foreground pixels of another instance cannot be acquired through
    completion. Only overlapping pixels are changed; isolated silhouettes and
    their unknown-depth interior remain intact.
    """
    if not masks or not config.get('Training', {}).get('sam2_mask_exclusive_ownership', True):
        return {key: value.copy() for key, value in masks.items()}, {}
    shape = next(iter(masks.values())).shape
    count = np.zeros(shape, np.uint8)
    for value in masks.values():
        count += value.astype(np.uint8)
    overlap = count > 1
    result, statistics = {}, {}
    distances = {}
    seed_owners = {}
    from main.dynamic.sam2_geometry import _observation, _project, _seed_rows
    _, _, finite, visible, pixels, _ = _project(_observation(camera), shape)
    for source, indices in originals.items():
        rows = _seed_rows(indices, finite)
        seed_owners[source] = np.unique(pixels[rows[visible[rows]]])
    for source in masks:
        seed_map = np.ones(shape, np.uint8)
        pixels = seed_owners.get(source, np.empty(0, np.int64))
        seed_map.ravel()[pixels] = 0
        distances[source] = cv2.distanceTransform(seed_map, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    for source, value in masks.items():
        owned = value.copy()
        distance = distances[source]
        for other, other_mask in masks.items():
            if other != source:
                # Equal support is ambiguous; retaining both would duplicate
                # supervision and permit a shared LiDAR return in two models.
                owned &= ~(overlap & other_mask & (distances[other] <= distance + 1e-4))
        foreign = np.concatenate([pixels for other, pixels in seed_owners.items() if other != source]) \
            if len(seed_owners) > 1 else np.empty(0, np.int64)
        # Coincident projected seeds are ambiguous, even if their raw rows differ.
        owned.ravel()[foreign] = False
        statistics[source] = dict(removed_conflicting_pixels=int((value & ~owned).sum()),
            overlap_pixels=int((value & overlap).sum()), protected_foreign_seed_pixels=int(len(foreign)))
        result[source] = owned
    return result, statistics


def reserve_original_points(enriched, original, source, originals):
    """Completion never steals an independent detector's original returns."""
    foreign = [np.asarray(indices, np.int64) for other, indices in originals.items() if other != source]
    if not foreign:
        return np.unique(enriched).astype(np.int64)
    forbidden = np.setdiff1d(np.unique(np.concatenate(foreign)), original)
    return np.setdiff1d(np.unique(enriched), forbidden).astype(np.int64)
