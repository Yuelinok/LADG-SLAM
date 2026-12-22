"""CPU-only model seeds supported by current LiDAR planes and accepted SAM.

These ray/plane intersections are inferred rendering geometry, never measured
returns. No camera, raw scan, membership, pose or measurement ledger is changed.
The caller owns frame-wide admission and passes its remaining allowance through
``max_new_points``; this module also enforces finite per-object/frame ceilings.
"""
import math

import numpy as np
from scipy.spatial import cKDTree


def _numpy(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _supported_planes(points, raw_indices, *, seed, threshold, thickness, planarity):
    """Fit at most three connected measured planes with deterministic sampling.

    A plane's extent comes exclusively from its current real inliers. Fitting a
    larger physical patch avoids the single-scanline degeneracy of image-nearest
    neighbors, without changing the rank, thickness or depth safety conditions.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    rng = np.random.RandomState(seed & 0xffffffff)
    remaining = np.arange(len(points))
    minimum = max(30, int(math.ceil(.05 * len(points))))
    planes = []
    for _ in range(3):
        if len(remaining) < minimum:
            break
        cloud = points[remaining]
        best = None
        best_count = 0
        # 768 fixed hypotheses, evaluated in small matrix blocks.
        for _ in range(6):
            triples = rng.randint(0, len(cloud), size=(128, 3))
            samples = cloud[triples]
            normals = np.cross(samples[:, 1] - samples[:, 0], samples[:, 2] - samples[:, 0])
            lengths = np.linalg.norm(normals, axis=1)
            usable = lengths > 1e-6
            normals = normals[usable] / lengths[usable, None]
            anchors = samples[usable, 0]
            if not len(normals):
                continue
            residual = np.abs(cloud @ normals.T - (anchors * normals).sum(1)[None])
            counts = (residual <= threshold).sum(0)
            winner = int(np.argmax(counts))
            if int(counts[winner]) > best_count:
                best_count = int(counts[winner])
                best = residual[:, winner] <= threshold
        if best is None or best_count < minimum:
            break
        inliers = np.flatnonzero(best)
        # Disconnected coplanar returns do not jointly authorize an extension.
        pairs = cKDTree(cloud[inliers]).query_pairs(.35, output_type='ndarray')
        if len(pairs):
            graph = coo_matrix((np.ones(len(pairs), np.uint8), (pairs[:, 0], pairs[:, 1])),
                shape=(len(inliers), len(inliers)))
            _, labels = connected_components(graph, directed=False)
            largest = int(np.argmax(np.bincount(labels)))
            inliers = inliers[labels == largest]
        else:
            inliers = inliers[:1]
        if len(inliers) < minimum:
            remaining = np.delete(remaining, np.flatnonzero(best))
            continue
        # Refine within the same connected membership; no other object, model
        # center, old frame or inferred ray point ever enters this fit.
        for _ in range(3):
            sample = cloud[inliers]
            center = sample.mean(0)
            centered = sample - center
            eigenvalues, vectors = np.linalg.eigh(centered.T @ centered / len(sample))
            normal = vectors[:, 0]
            keep = np.abs(centered @ normal) <= threshold
            if bool(keep.all()):
                break
            inliers = inliers[keep]
            if len(inliers) < minimum:
                break
        if (len(inliers) >= minimum and eigenvalues[1] >= .05**2
                and eigenvalues[0].clip(0) <= planarity * eigenvalues[1]
                and math.sqrt(max(0., eigenvalues[0])) <= thickness):
            rows = remaining[inliers]
            planes.append(dict(normal=normal, center=center, rows=rows,
                raw_indices=raw_indices[rows], eigenvalues=eigenvalues,
                rms=math.sqrt(max(0., eigenvalues[0]))))
        remaining = np.delete(remaining, np.flatnonzero(best))
    return planes


def dynamic_image_surface_seeds(camera, box, config, *, max_new_points=None,
                                candidate_budget=None):
    """Return bounded ``xyz_camera/colors/pixels/source_indices`` model seeds.

    ``pixels`` contains integer x/y centers; ``source_indices`` identifies the
    K actual scan rows supporting each fitted plane. Colors are the current RGB
    samples in [0,1]. Only a current, measured, non-recovery object with accepted
    SAM metadata can authorize this operation. The result's provenance always
    says ``is_measured=False``. Empty/rejected requests use the same array schema.
    An explicit ``candidate_budget`` permits up to 4096 pre-dedup candidates;
    the caller must then apply the reported final_object_budget after comparing
    with its existing model. The normal call returns at most 2048 object seeds.
    """
    cfg = (config or {}).get('Training', {})
    uid = int(getattr(camera, 'uid', -1))
    diagnostics = dict(status='disabled', candidate_pixels=0, accepted_before_budget=0,
        added=0, support_points=0, rejected={})
    result = dict(xyz_camera=np.empty((0, 3), np.float32), colors=np.empty((0, 3), np.float32),
        pixels=np.empty((0, 2), np.int32), source_indices=np.empty((0, 0), np.int64),
        provenance=dict(kind='lidar_plane_model_completion', is_measured=False,
            frame_uid=uid, object_id=int(box.get('id', -1))), diagnostics=diagnostics)

    def stop(status):
        diagnostics['status'] = status
        return result

    if not cfg.get('use_dynamic_image_surface_completion', False):
        return result
    quality = box.get('_dynamic_pose_quality') or {}
    if (box.get('predicted', False) or box.get('_observation_recovery_render_only', False)
            or not isinstance(quality, dict) or quality.get('status') != 'measured'):
        return stop('untrusted_observation')

    def option(name, default, lower, upper, *, integer=False):
        value = float(cfg.get('dynamic_image_surface_' + name, default))
        if not math.isfinite(value) or value < lower:
            raise ValueError('invalid_' + name)
        value = min(value, upper)
        return int(value) if integer else value

    try:
        stride = option('pixel_stride', 4, 3, 4, integer=True)
        neighbors = option('neighbors', 16, 12, 24, integer=True)
        object_limit = option('max_new_points_per_object', 2048, 0, 2048, integer=True)
        frame_limit = option('max_new_points', 4096, 0, 4096, integer=True)
        limit = min(object_limit, frame_limit)
        if max_new_points is not None:
            remaining = float(max_new_points)
            if not math.isfinite(remaining) or remaining < 0:
                raise ValueError('invalid_remaining_budget')
            limit = min(limit, int(remaining))
        diagnostics['final_object_budget'] = limit
        if candidate_budget is not None:
            requested = float(candidate_budget)
            if not math.isfinite(requested) or requested < 0:
                raise ValueError('invalid_candidate_budget')
            output_limit = min(4096, int(requested))
        else:
            output_limit = limit
        diagnostics['budget'] = output_limit
        if not limit or not output_limit:
            return stop('budget_exhausted')
        pixel_radius = option('max_pixel_distance', 128., 0., 128.)
        extrapolation = option('max_extrapolation_m', 1.5, 0., 1.5)
        horizontal_extension = option('max_horizontal_extrapolation_m', .2, 0., .2)
        neighborhood_radius = option('neighborhood_radius_m', 1., 0., 1.)
        connection_radius = option('connection_radius_m', .35, 0., .35)
        depth_gap = option('max_neighbor_depth_gap_m', .3, 0., .3)
        planarity = option('max_planarity_ratio', .03, 0., .03)
        thickness = option('max_plane_thickness_m', .03, 0., .03)
        span = max(.02, option('min_surface_span_m', .02, 0., 1.))
        incidence = max(.15, option('min_incidence_cos', .15, 0., 1.))
        max_depth = option('max_depth', 80., .1, 80.)
        absolute = option('depth_abs_tolerance', .3, 0., .3)
        relative = option('depth_rel_tolerance', .03, 0., .03)
        shape = (int(camera.image_height), int(camera.image_width))
        from main.dynamic.sam2_geometry import unpack_instance_mask
        mask = unpack_instance_mask(box, shape=shape, uid=uid)
        if mask is None or not bool(mask.any()):
            return stop('invalid_current_sam')
        raw = _numpy(getattr(camera, 'lidar', None))
        transform = _numpy(getattr(camera, 'lidar_extrinsic', None)).astype(np.float64, copy=False)
        intrinsics = np.array([getattr(camera, key) for key in ('fx', 'fy', 'cx', 'cy')], np.float64)
        if (raw.ndim != 2 or raw.shape[1] < 3 or transform.shape != (4, 4)
                or not np.isfinite(transform).all() or not np.isfinite(intrinsics).all()
                or min(intrinsics[:2]) <= 0 or not np.allclose(transform[3], [0, 0, 0, 1])
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-3)
                or np.linalg.det(transform[:3, :3]) <= 0):
            return stop('invalid_geometry')
        indices_value = _numpy(box.get('point_indices', []))
        if indices_value.ndim != 1 or indices_value.dtype.kind not in 'iu':
            return stop('invalid_membership')
        indices = np.unique(indices_value.astype(np.int64, copy=False))
        if len(indices) < neighbors or bool(((indices < 0) | (indices >= len(raw))).any()):
            return stop('insufficient_or_invalid_membership')
        points = np.asarray(raw[:, :3], np.float64) @ transform[:3, :3].T + transform[:3, 3]
        finite = np.isfinite(points).all(1) & (points[:, 2] > .1) & (points[:, 2] <= max_depth)
        uv = np.zeros((len(points), 2), np.float64)
        uv[finite] = points[finite, :2] / points[finite, 2:3] * intrinsics[:2] + intrinsics[2:]
        integer = np.rint(uv).astype(np.int64)
        visible = finite & (integer[:, 0] >= 0) & (integer[:, 0] < shape[1])
        visible &= (integer[:, 1] >= 0) & (integer[:, 1] < shape[0])
        # The complete raw scan protects against an assigned return hidden by a
        # different foreground surface. No synthetic z is written into this map.
        raw_depth = np.full(shape, np.inf, np.float64)
        np.minimum.at(raw_depth.reshape(-1), integer[visible, 1] * shape[1] + integer[visible, 0], points[visible, 2])
        members_visible = visible[indices]
        members_visible &= mask[integer[indices, 1].clip(0, shape[0]-1), integer[indices, 0].clip(0, shape[1]-1)]
        members_visible &= points[indices, 2] <= raw_depth[integer[indices, 1].clip(0, shape[0]-1), integer[indices, 0].clip(0, shape[1]-1)] + .1
        indices = indices[members_visible]
        diagnostics['support_points'] = len(indices)
        if len(indices) < neighbors:
            return stop('insufficient_visible_surface')
        image = _numpy(getattr(camera, 'original_image', None))
        if image.shape == (3,) + shape:
            image = image.transpose(1, 2, 0)
        if image.shape != shape + (3,):
            return stop('invalid_rgb')
        image = image.astype(np.float64, copy=False)
        if image.max(initial=0.) > 1.:
            image = image / 255.
        supplied_depth = getattr(camera, 'lidar_depth_raw', None)
        if supplied_depth is not None:
            supplied_depth = _numpy(supplied_depth)
            if supplied_depth.size != int(np.prod(shape)):
                return stop('invalid_raw_depth_shape')
            supplied_depth = supplied_depth.reshape(shape)
        yy, xx = np.mgrid[0:shape[0]:stride, 0:shape[1]:stride]
        pixels = np.stack((xx.reshape(-1), yy.reshape(-1)), 1)
        pixels = pixels[mask[pixels[:, 1], pixels[:, 0]]]
        diagnostics['candidate_pixels'] = len(pixels)
        if not len(pixels):
            return stop('no_candidate_pixels')
        support = points[indices]
        distances, nearby = cKDTree(uv[indices]).query(pixels, k=neighbors)
        # Work in bounded chunks: no image-pixel x entire-scan distance matrix.
        accepted_xyz, accepted_pixels, accepted_sources, accepted_distance, accepted_planes = [], [], [], [], []
        local_accepted = np.zeros(len(pixels), bool)

        def reject(name, count):
            diagnostics['rejected'][name] = diagnostics['rejected'].get(name, 0) + int(count)

        for start in range(0, len(pixels), 512):
            pixel = pixels[start:start+512]
            rows = nearby[start:start+512]
            samples = support[rows]
            centroid = samples.mean(1)
            centered = samples - centroid[:, None]
            covariance = np.swapaxes(centered, 1, 2) @ centered / neighbors
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            normal = eigenvectors[:, :, 0]
            nearest = samples[:, 0]
            local = np.linalg.norm(samples - nearest[:, None], axis=-1).max(1) <= neighborhood_radius
            # Every source belongs to one connected current physical patch.
            pair_distances = np.linalg.norm(samples[:, :, None] - samples[:, None, :], axis=-1)
            connected = np.zeros((len(samples), neighbors), bool)
            connected[:, 0] = True
            adjacency = pair_distances <= connection_radius
            for _ in range(neighbors - 1):
                connected |= (adjacency & connected[:, :, None]).any(1)
            local &= connected.all(1)
            local &= np.diff(np.sort(samples[:, :, 2], axis=1), axis=1).max(1) <= depth_gap
            planar = (eigenvalues[:, 1] >= span**2)
            planar &= eigenvalues[:, 0].clip(0) <= planarity * eigenvalues[:, 1]
            planar &= np.sqrt(eigenvalues[:, 0].clip(0)) <= thickness
            rays = np.column_stack(((pixel - intrinsics[2:]) / intrinsics[:2], np.ones(len(pixel))))
            denominator = (rays * normal).sum(1)
            cosine = np.abs(denominator) / np.linalg.norm(rays, axis=1)
            safe = np.abs(denominator) > 1e-12
            depth = np.zeros(len(pixel))
            depth[safe] = (centroid[safe] * normal[safe]).sum(1) / denominator[safe]
            xyz = rays * depth[:, None]
            valid_depth = safe & np.isfinite(xyz).all(1) & (depth > .1) & (depth <= max_depth)
            extrapolated = np.linalg.norm(xyz - nearest, axis=1) <= extrapolation
            horizontal = (xyz[:, 0] >= samples[:, :, 0].min(1) - horizontal_extension)
            horizontal &= xyz[:, 0] <= samples[:, :, 0].max(1) + horizontal_extension
            near_pixel = distances[start:start+512, 0] <= pixel_radius
            known_raw = raw_depth[pixel[:, 1], pixel[:, 0]]
            consistent = ~np.isfinite(known_raw) | (np.abs(depth - known_raw) <= absolute + relative * known_raw)
            if supplied_depth is not None:
                known = supplied_depth[pixel[:, 1], pixel[:, 0]]
                consistent &= ~np.isfinite(known) | (known <= 0) | (np.abs(depth - known) <= absolute + relative * known)
            rgb_finite = np.isfinite(image[pixel[:, 1], pixel[:, 0]]).all(1)
            keep = local & planar & (cosine >= incidence) & valid_depth & extrapolated & horizontal & near_pixel & consistent & rgb_finite
            for reason, criterion in [('disconnected_surface', local), ('nonplanar_or_line', planar),
                    ('grazing_ray', cosine >= incidence), ('invalid_depth', valid_depth),
                    ('extrapolation', extrapolated), ('horizontal_extension', horizontal), ('pixel_distance', near_pixel),
                    ('raw_depth_conflict', consistent), ('nonfinite_rgb', rgb_finite)]:
                reject(reason, (~criterion).sum())
            accepted_xyz.append(xyz[keep])
            accepted_pixels.append(pixel[keep])
            accepted_sources.append(indices[rows[keep]])
            accepted_distance.append(distances[start:start+512, 0][keep])
            accepted_planes.append(np.full(int(keep.sum()), -1, np.int32))
            local_accepted[start:start+len(pixel)] = keep
        diagnostics['local_accepted'] = int(local_accepted.sum())
        diagnostics['plane_fallback_accepted'] = 0
        if cfg.get('dynamic_image_surface_plane_fallback', False) and not bool(local_accepted.all()):
            threshold = option('plane_inlier_distance_m', .04, 0., .05)
            planes = _supported_planes(support, indices, seed=uid * 1009 + int(box.get('id', 0)) * 9176,
                threshold=threshold, thickness=thickness, planarity=planarity)
            diagnostics['planes'] = [dict(inliers=len(p['rows']), rms_m=p['rms'],
                eigenvalues=p['eigenvalues'].tolist(), normal=p['normal'].tolist(),
                center=p['center'].tolist()) for p in planes]
            result['plane_source_indices'] = [p['raw_indices'].copy() for p in planes]
            if planes:
                fallback_pixels = pixels[~local_accepted]
                nearest_object_distance = distances[~local_accepted, 0]
                hypotheses = []
                for plane in planes:
                    distance, rows = cKDTree(uv[indices[plane['rows']]]).query(fallback_pixels, k=neighbors)
                    hypotheses.append((distance, plane['rows'][rows]))
                nearest_distances = np.column_stack([entry[0][:, 0] for entry in hypotheses])
                selected_plane = nearest_distances.argmin(1)
                sorted_distances = np.sort(nearest_distances, axis=1)
                ambiguous = np.zeros(len(fallback_pixels), bool)
                if len(planes) > 1:
                    ambiguous = (sorted_distances[:, 1] - sorted_distances[:, 0]) <= np.maximum(2., .1 * sorted_distances[:, 0])
                reject('plane_ambiguity', ambiguous.sum())
                for plane_id, plane in enumerate(planes):
                    selected = (selected_plane == plane_id) & ~ambiguous
                    pixel = fallback_pixels[selected]
                    if not len(pixel):
                        continue
                    pixel_distance, source_rows = hypotheses[plane_id]
                    pixel_distance, source_rows = pixel_distance[selected], source_rows[selected]
                    # A fitted side cannot claim a pixel closer to a different
                    # current object patch (for example its curved cab). Missing
                    # top pixels remain eligible when the same measured plane
                    # is also their closest physical source.
                    all_raw_distance = nearest_object_distance[selected]
                    physical_owner = pixel_distance[:, 0] <= all_raw_distance + np.maximum(3., .1 * all_raw_distance)
                    nearest = support[source_rows[:, 0]]
                    local_sources = support[source_rows]
                    local_radius_ok = np.linalg.norm(local_sources - nearest[:, None], axis=-1).max(1) <= neighborhood_radius
                    rays = np.column_stack(((pixel - intrinsics[2:]) / intrinsics[:2], np.ones(len(pixel))))
                    denominator = rays @ plane['normal']
                    safe = np.abs(denominator) > 1e-12
                    depth = np.zeros(len(pixel))
                    depth[safe] = float(plane['center'] @ plane['normal']) / denominator[safe]
                    xyz = rays * depth[:, None]
                    cosine = np.abs(denominator) / np.linalg.norm(rays, axis=1)
                    extrapolated = np.linalg.norm(xyz - nearest, axis=1) <= extrapolation
                    plane_x = support[plane['rows'], 0]
                    horizontal = (xyz[:, 0] >= plane_x.min() - horizontal_extension)
                    horizontal &= xyz[:, 0] <= plane_x.max() + horizontal_extension
                    known = raw_depth[pixel[:, 1], pixel[:, 0]]
                    consistent = ~np.isfinite(known) | (np.abs(depth - known) <= absolute + relative * known)
                    if supplied_depth is not None:
                        known = supplied_depth[pixel[:, 1], pixel[:, 0]]
                        consistent &= ~np.isfinite(known) | (known <= 0) | (np.abs(depth - known) <= absolute + relative * known)
                    keep = safe & np.isfinite(xyz).all(1) & (depth > .1) & (depth <= max_depth)
                    keep &= (cosine >= incidence) & extrapolated & (pixel_distance[:, 0] <= pixel_radius)
                    keep &= consistent & local_radius_ok & physical_owner & horizontal
                    keep &= np.isfinite(image[pixel[:, 1], pixel[:, 0]]).all(1)
                    reject('fallback_extrapolation', (~extrapolated).sum())
                    reject('fallback_raw_depth_conflict', (~consistent).sum())
                    reject('fallback_local_radius', (~local_radius_ok).sum())
                    reject('fallback_nearer_physical_patch', (~physical_owner).sum())
                    reject('fallback_horizontal_extension', (~horizontal).sum())
                    accepted_xyz.append(xyz[keep])
                    accepted_pixels.append(pixel[keep])
                    accepted_sources.append(indices[source_rows[keep]])
                    accepted_distance.append(pixel_distance[keep, 0])
                    accepted_planes.append(np.full(int(keep.sum()), plane_id, np.int32))
                    diagnostics['plane_fallback_accepted'] += int(keep.sum())
        xyz = np.concatenate(accepted_xyz)
        pixels = np.concatenate(accepted_pixels)
        sources = np.concatenate(accepted_sources)
        nearest_pixel_distance = np.concatenate(accepted_distance)
        plane_ids = np.concatenate(accepted_planes)
        diagnostics['accepted_before_budget'] = len(xyz)
        if not len(xyz):
            return stop('no_reliable_plane_support')
        if len(xyz) > output_limit:
            # Admit the least extrapolated image neighborhoods first; unlike
            # row-major truncation this does not favor the top or one side.
            selected = np.argsort(nearest_pixel_distance, kind='stable')[:output_limit]
            xyz, pixels, sources = xyz[selected], pixels[selected], sources[selected]
            plane_ids = plane_ids[selected]
        result.update(xyz_camera=xyz.astype(np.float32), pixels=pixels.astype(np.int32),
            colors=image[pixels[:, 1], pixels[:, 0]].clip(0., 1.).astype(np.float32),
            source_indices=sources.astype(np.int64, copy=False), plane_ids=plane_ids)
        diagnostics.update(status='completed', added=len(xyz))
        return result
    except (AttributeError, TypeError, ValueError, OverflowError, np.linalg.LinAlgError) as error:
        diagnostics['error'] = str(error)
        return stop('invalid_input')
