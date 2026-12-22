"""Observation-adaptive inverse-depth residual on a metric affine baseline."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from skimage.segmentation import slic


_MAX_NODES = 128
_FIXED_MODES = 12
_RANK_CANDIDATES = (0, 1, 2, 3, 6, 9, 12, 15, 18, 21, 24)
_RANK_TILE_WIDTH = 128
_RANK_ROW_GAP = 4
_MAX_NEIGHBORS = 10
_MIN_INVERSE_DEPTH = 1. / 150.
_AREA_RIDGE = .08


@dataclass
class _SurfaceGraph:
    rays: np.ndarray
    area: np.ndarray
    edges: np.ndarray
    labels: np.ndarray
    intrinsics: tuple
    neighbors: np.ndarray
    interpolation: np.ndarray

    def offsets(self, rows, columns, groups):
        fx, fy, cx, cy = self.intrinsics
        return ((columns - cx) / fx - self.rays[groups, 0],
                (rows - cy) / fy - self.rays[groups, 1])

    def measurement_rows(self, rows, columns):
        groups = self.labels[rows, columns]
        covered = groups >= 0
        index = np.zeros((len(rows), self.neighbors.shape[1]), dtype=np.int32)
        weights = np.zeros(index.shape, dtype=np.float64)
        if covered.any():
            labels = groups[covered]
            dx, dy = self.offsets(rows[covered], columns[covered], labels)
            basis = self.interpolation[labels]
            index[covered] = self.neighbors[labels]
            weights[covered] = basis[:, 0] + dx[:, None] * basis[:, 1] + dy[:, None] * basis[:, 2]
        anchor_count, stencil_size = index.shape
        matrix = csr_matrix((weights.ravel(), (np.repeat(np.arange(anchor_count), stencil_size), index.ravel())),
                            shape=(anchor_count, len(self.rays)))
        matrix.eliminate_zeros()
        return matrix

    def dense_residual(self, coefficients):
        local = np.einsum("nck,nk->nc", self.interpolation, coefficients[self.neighbors])
        result = np.zeros(self.labels.shape, dtype=np.float64)
        rows, columns = np.nonzero(self.labels >= 0)
        groups = self.labels[rows, columns]
        dx, dy = self.offsets(rows, columns, groups)
        result[rows, columns] = local[groups, 0] + local[groups, 1] * dx + local[groups, 2] * dy
        return result


def _control_regions(rgb, depth, valid):
    """Cluster native RGB and network log-depth at half resolution."""
    height, width = depth.shape
    sampled_valid = valid[::2, ::2]
    sampled_count = int(sampled_valid.sum())
    lab = cv2.cvtColor(np.ascontiguousarray(rgb[::2, ::2], dtype=np.float32) / 255., cv2.COLOR_RGB2LAB)
    log_depth = np.log(np.where(sampled_valid, depth[::2, ::2], 1.)).astype(np.float32)
    if sampled_count < 12:
        half = np.where(sampled_valid, 0, -1).astype(np.int32)
    else:
        features = np.dstack((lab / np.array([100., 110., 110.], dtype=np.float32),
                              2. * log_depth / np.log(80.)))
        half = slic(features, n_segments=min(_MAX_NODES, sampled_count // 4), compactness=.15,
                    max_num_iter=6, convert2lab=False, start_label=0, enforce_connectivity=True,
                    min_size_factor=.3, mask=sampled_valid)
    full = half.repeat(2, axis=0).repeat(2, axis=1)[:height, :width].copy()
    full[~valid] = -1
    labels, counts = np.unique(full[full >= 0], return_counts=True)
    if not len(labels):
        return np.where(valid, 0, -1).astype(np.int32), np.where(sampled_valid, 0, -1), lab, log_depth
    retained = np.sort(labels[np.argsort(-counts, kind="stable")[:_MAX_NODES]])
    lookup = np.full(int(labels.max()) + 2, -1, dtype=np.int32)
    lookup[retained + 1] = np.arange(len(retained))
    return lookup[full + 1], lookup[np.minimum(half + 1, len(lookup) - 1)], lab, log_depth


def _surface_contacts(labels, lab, log_depth, node_count):
    keys, jumps, colors = [], [], []
    for first, second in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        a, b = labels[first], labels[second]
        contact = (a >= 0) & (b >= 0) & (a != b)
        a, b = a[contact], b[contact]
        keys.append(np.minimum(a, b) * node_count + np.maximum(a, b))
        jumps.append(np.abs(log_depth[first][contact] - log_depth[second][contact]))
        colors.append(np.linalg.norm(lab[first][contact] - lab[second][contact], axis=1))
    pairs, inverse, total = np.unique(np.concatenate(keys), return_inverse=True, return_counts=True)
    jump, color = np.concatenate(jumps), np.concatenate(colors)
    smooth = jump < .095
    smooth_pair = inverse[smooth]
    contacts = np.bincount(smooth_pair, minlength=len(pairs))
    fraction = contacts / total
    selected = (contacts >= 2) & (fraction >= .70)
    jump_mean = np.bincount(smooth_pair, weights=jump[smooth], minlength=len(pairs)) / np.maximum(contacts, 1)
    color_mean = np.bincount(smooth_pair, weights=color[smooth], minlength=len(pairs)) / np.maximum(contacts, 1)
    weight = fraction[selected] * np.exp(-np.square(jump_mean[selected] / .065)
                                         - np.square(color_mean[selected] / 45.))
    a, b = pairs[selected] // node_count, pairs[selected] % node_count
    edges = np.zeros((node_count, node_count), dtype=np.float64)
    edges[a, b] = edges[b, a] = weight
    return edges


def _local_interpolation(rays, edges, low, high):
    node_count = len(rays)
    neighbors = np.zeros((node_count, _MAX_NEIGHBORS + 1), dtype=np.int32)
    basis = np.zeros((node_count, 3, _MAX_NEIGHBORS + 1), dtype=np.float64)
    for owner, weight in enumerate(edges):
        adjacent = np.flatnonzero(weight > 0.)
        adjacent = adjacent[np.argsort(-weight[adjacent], kind="stable")[:_MAX_NEIGHBORS]]
        nodes = np.r_[owner, adjacent]
        k = len(nodes)
        neighbors[owner, :k] = nodes
        basis[owner, 0, 0] = 1.
        if k < 3:
            continue
        offset = rays[nodes] - rays[owner]
        scale = max(float(np.linalg.norm(offset, axis=1).max()), 1e-12)
        design = np.column_stack((np.ones(k), offset / scale))
        root_weight = np.sqrt(np.r_[1., weight[adjacent]])
        weighted = design * root_weight[:, None]
        singular = np.linalg.svd(weighted, compute_uv=False)
        if singular[-1] / singular[0] < .045:
            continue
        fit = np.linalg.pinv(weighted) * root_weight[None, :]
        fit[1:] /= scale
        x0, y0 = low[owner] - rays[owner]
        x1, y1 = high[owner] - rays[owner]
        corners = np.array([[1, x0, y0], [1, x1, y0], [1, x0, y1], [1, x1, y1]])
        if float(np.abs(corners @ fit).sum(axis=1).max()) <= 3.:
            basis[owner, :, :k] = fit
    return neighbors, basis


def _build_graph(rgb, depth, valid, intrinsics):
    labels, half, lab, log_depth = _control_regions(rgb, depth, valid)
    node_count = int(labels.max()) + 1
    y, x = np.nonzero(labels >= 0)
    group = labels[y, x]
    fx, fy, cx, cy = intrinsics
    ray_x, ray_y = (x - cx) / fx, (y - cy) / fy
    count = np.bincount(group, minlength=node_count)
    rays = np.column_stack((np.bincount(group, weights=ray_x, minlength=node_count) / count,
                            np.bincount(group, weights=ray_y, minlength=node_count) / count))
    low, high = np.full((node_count, 2), np.inf), np.full((node_count, 2), -np.inf)
    for axis, coordinate in enumerate((ray_x, ray_y)):
        np.minimum.at(low[:, axis], group, coordinate)
        np.maximum.at(high[:, axis], group, coordinate)
    edges = _surface_contacts(half, lab, log_depth, node_count)
    neighbors, basis = _local_interpolation(rays, edges, low, high)
    return _SurfaceGraph(rays, count.astype(np.float64) / count.sum(), edges, labels,
                         intrinsics, neighbors, basis)


def _ray_affine_prior(graph):
    """Penalize deviations from a ray-affine residual within surface neighborhoods."""
    edges = graph.edges
    node_count = len(graph.rays)
    mass = graph.area * (node_count / graph.area.sum())
    roughness = np.zeros((node_count, node_count), dtype=np.float64)
    two_step = np.zeros_like(edges)
    for i in range(node_count):
        two_step[i] = np.max(edges[i, :, None] * edges, axis=0)
    np.fill_diagonal(two_step, 0.)
    proximity = np.maximum(edges, .5 * two_step)
    for i in range(node_count):
        order = np.argsort(-proximity[i], kind="stable")[:8]
        adjacent = order[proximity[i, order] > 0.]
        nodes = np.r_[i, adjacent]
        weight = np.sqrt(np.r_[1., proximity[i, adjacent]])
        offset = graph.rays[nodes] - graph.rays[i]
        scale = max(np.linalg.norm(offset, axis=1).max(), 1e-9)
        design = np.column_stack((offset / scale, np.ones(len(nodes))))
        u, s, _ = np.linalg.svd(weight[:, None] * design, full_matrices=False)
        u = u[:, s > 1e-7 * s[0]]
        if u.shape[1] < len(nodes):
            residual = np.eye(len(nodes)) - u @ u.T
            roughness[np.ix_(nodes, nodes)] += weight[:, None] * residual * weight[None, :]
    trace = float(np.trace(roughness))
    if trace > 1e-12:
        roughness *= node_count / trace
    return roughness + _AREA_RIDGE * np.diag(mass), mass


def _visual_surface_info(graph, inverse_base, visual_anchors, total_weight):
    rows, columns, depth = visual_anchors
    group = graph.labels[rows, columns]
    inverse = inverse_base[rows, columns]
    keep = np.zeros(len(depth), dtype=bool)
    for region in np.unique(group[group >= 0]):
        members = np.flatnonzero(group == region)
        if members.size < 12:
            continue
        residual = np.log(depth[members] * inverse[members])
        center = np.median(residual)
        spread = np.median(np.abs(residual - center))
        if spread < .15:
            keep[members] = np.abs(residual - center) < max(.06, 3 * spread)
    depth, inverse = depth[keep].astype(np.float64), inverse[keep]
    observation = graph.measurement_rows(rows[keep], columns[keep])
    sigma_m = np.maximum(.5, .05 * depth)
    robust = np.minimum(1., 2. / np.maximum(np.abs(1. / inverse - depth), 1e-12))
    weight = (depth * depth / sigma_m) ** 2 * robust
    if weight.sum() > 0:
        weight *= total_weight / weight.sum()
    return ((observation.T @ observation.multiply(weight[:, None])).toarray(),
            observation.T @ (weight * (1. / depth - inverse)), int(keep.sum()))


def _fit_modes(graph, inverse_base, measured, anchors, stats, prior_mass, max_modes,
               visual_anchors=None):
    rows, columns = np.nonzero(anchors)
    observation = graph.measurement_rows(rows, columns)
    if observation.nnz == 0:
        stats["surface_status"] = "no_graph_anchors"
        return None
    prior, mass = prior_mass
    depth = measured[rows, columns].astype(np.float64)
    inverse = inverse_base[rows, columns]
    sigma_m = np.maximum(.5, .05 * depth)
    robust = np.minimum(1., 1. / np.maximum(np.abs(1. / inverse - depth), 1e-12))
    weight = (depth * depth / sigma_m) ** 2 * robust
    weight *= mass.sum() / weight.sum()
    information = (observation.T @ observation.multiply(weight[:, None])).toarray()
    gradient = observation.T @ (weight * (1. / depth - inverse))
    if visual_anchors is not None:
        visual_h, visual_g, count = _visual_surface_info(graph, inverse_base, visual_anchors,
                                                         .65 * mass.sum())
        information += visual_h
        gradient += visual_g
        stats["surface_visual_anchors"] = count
    eigenvalues, eigenvectors = eigh(information, prior, check_finite=False)
    # Reverse the eigensolver output so every rank is a leading prefix.
    gamma = np.maximum(eigenvalues[::-1], 0.)
    rank = min(max_modes, len(gamma))
    basis = eigenvectors[:, ::-1][:, :rank]
    amplitudes = (basis.T @ gradient) / (1. + gamma[:rank])
    stats.update(surface_modes=rank, surface_observable_modes=int((gamma >= 1.).sum()))
    return basis, amplitudes


def _inverse_depth(depth, valid):
    inverse = np.full(depth.shape, _MIN_INVERSE_DEPTH, dtype=np.float64)
    inverse[valid] = 1. / np.clip(depth[valid].astype(np.float64), .1, 1. / _MIN_INVERSE_DEPTH)
    return inverse


def _safe_step(inverse, delta):
    negative = delta < 0.
    if negative.any():
        bound = float(np.min((inverse[negative] - _MIN_INVERSE_DEPTH) / -delta[negative]))
        if bound < 1.:
            return max(0., bound) * (1. - 1e-8)
    return 1.


def _upper_tile_holdout(eligible):
    """Reserve the highest usable quarter of spatially distributed LiDAR hits."""
    rows, columns = np.nonzero(eligible)
    # Divide the width evenly so the last tile is never just a few columns.
    tile_count = (eligible.shape[1] + _RANK_TILE_WIDTH - 1) // _RANK_TILE_WIDTH
    tile_ids = columns * tile_count // eligible.shape[1]
    train = eligible.copy()
    groups = np.full(eligible.shape, -1, dtype=np.int16)
    next_group = 0
    for tile_id in range(tile_count):
        tile = tile_ids == tile_id
        row, column = rows[tile], columns[tile]
        if len(row) < 120:
            continue
        quarter = len(row) // 4
        cutoff = np.partition(row, quarter)[quarter]
        hold = row <= cutoff
        guard = row <= cutoff + _RANK_ROW_GAP
        if int(hold.sum()) < 24 or int((~guard).sum()) < 40:
            continue
        groups[row[hold], column[hold]] = next_group
        train[row[guard], column[guard]] = False
        next_group += 1
    return train, groups, next_group


def _tile_mean_error(error, groups, counts):
    """Average per-tile MAE with equal weight across the supported tiles."""
    return float((np.bincount(groups, weights=error, minlength=len(counts)) / counts).mean())


def _select_upper_tile_rank(graph, predicted, measured, anchors, valid, prior_mass, stats):
    from main.depth.monocular_static_depth import _fit_metric_affine

    eligible = anchors & (graph.labels >= 0)
    train, hold_groups, tile_count = _upper_tile_holdout(eligible)
    hold = hold_groups >= 0
    stats.update(surface_rank_train_anchors=int(train.sum()),
                 surface_rank_holdout_anchors=int(hold.sum()),
                 surface_rank_holdout_tiles=tile_count,
                 surface_rank_guard_anchors=int((eligible & ~train & ~hold).sum()))
    if tile_count < 3:
        stats["surface_rank_selection_status"] = "insufficient_upper_holdout"
        return _FIXED_MODES
    fit, _ = _fit_metric_affine(predicted, measured, train)
    if fit is None:
        stats["surface_rank_selection_status"] = "invalid_training_affine"
        return _FIXED_MODES
    scale, bias = fit
    trial_depth = predicted * scale + bias
    trial_inverse = _inverse_depth(trial_depth, valid)
    trial_stats = {}
    modes = _fit_modes(graph, trial_inverse, measured, train, trial_stats, prior_mass,
                       _RANK_CANDIDATES[-1])
    if modes is None:
        stats["surface_rank_selection_status"] = "invalid_training_modes"
        return _FIXED_MODES
    basis, amplitudes = modes
    rows, columns = np.nonzero(graph.labels >= 0)
    groups = graph.labels[rows, columns]
    dx, dy = graph.offsets(rows, columns, groups)
    support_inverse = trial_inverse[rows, columns]
    held_on_support = hold[rows, columns]
    held_inverse = support_inverse[held_on_support]
    held_truth = measured[hold]
    held_groups = hold_groups[hold]
    counts = np.bincount(held_groups, minlength=tile_count)
    affine_error = np.abs(trial_depth[hold] - held_truth)
    affine_score = _tile_mean_error(affine_error, held_groups, counts)
    validation = {0: affine_score} if np.isfinite(affine_score) else {}
    for rank in _RANK_CANDIDATES[1:]:
        if rank > len(amplitudes):
            break
        coefficients = basis[:, :rank] @ amplitudes[:rank]
        local = np.einsum("nck,nk->nc", graph.interpolation, coefficients[graph.neighbors])
        delta = local[groups, 0] + local[groups, 1] * dx + local[groups, 2] * dy
        if not np.isfinite(delta).all():
            continue
        step = _safe_step(support_inverse, delta)
        if step == 0.:
            if 0 in validation:
                validation[rank] = validation[0]
            continue
        held_depth = 1. / np.maximum(held_inverse + step * delta[held_on_support], _MIN_INVERSE_DEPTH)
        error = np.abs(held_depth - held_truth)
        if np.isfinite(error).all():
            validation[rank] = _tile_mean_error(error, held_groups, counts)

    if _FIXED_MODES not in validation:
        stats["surface_rank_selection_status"] = "fixed12_validation_unavailable"
        return _FIXED_MODES
    # With fixed 12 in the comparison, no rank with higher MAE can win.
    chosen = min(validation, key=lambda rank: (validation[rank], rank))
    stats.update(surface_rank_selection_status="upper_tile", surface_rank_choice=chosen,
                 surface_rank_validation_mae_m=validation,
                 surface_rank_trial_observable_modes=trial_stats["surface_observable_modes"])
    return chosen


def refine_metric_depth(rgb, predicted, affine_depth, measured_depth, anchor_mask, excluded, intrinsics,
                        *, visual_anchors=None, rank_policy=None):
    """Refine current depth from admitted LiDAR and optional screened temporal observations.

    RGB is native H×W×3 uint8 in RGB channel order. Other arrays share the
    H×W image shape. ``excluded`` masks sky and moving objects. The caller
    applies its mapping depth range after this metric result is returned.
    With ``rank_policy="upper_tile"``, one rank is selected for the valid image.
    """
    if rank_policy not in (None, "upper_tile"):
        raise ValueError(f"Unknown surface rank policy {rank_policy}")
    rgb = np.asarray(rgb)
    predicted = np.asarray(predicted)
    affine_depth = np.asarray(affine_depth)
    measured = np.asarray(measured_depth)
    anchors = np.asarray(anchor_mask, dtype=bool)
    excluded = np.asarray(excluded, dtype=bool)
    shape = predicted.shape
    if (predicted.ndim != 2 or rgb.shape != (*shape, 3) or rgb.dtype != np.uint8
            or any(array.shape != shape for array in (affine_depth, measured, anchors, excluded))):
        raise ValueError("Surface depth correction requires aligned native RGB, depth and masks")
    intrinsics = tuple(map(float, intrinsics))
    if len(intrinsics) != 4 or not np.isfinite(intrinsics).all() or min(intrinsics[:2]) <= 0.:
        raise ValueError("Surface depth correction requires finite positive camera focal lengths")
    stats = dict(surface_status="no_valid_anchors", surface_nodes=0, surface_modes=0,
                 surface_observable_modes=0, surface_step=0.)
    valid = (np.isfinite(predicted) & (predicted > .1) & np.isfinite(affine_depth) & ~excluded)
    anchors = anchors & valid & np.isfinite(measured) & (measured >= .5) & (measured <= 80.)
    if not anchors.any():
        return affine_depth, stats

    inverse_base = _inverse_depth(affine_depth, valid)
    try:
        graph = _build_graph(rgb, predicted, valid, intrinsics)
        stats["surface_nodes"] = len(graph.rays)
        prior_mass = _ray_affine_prior(graph)
        rank = _FIXED_MODES
        if rank_policy == "upper_tile":
            try:
                rank = _select_upper_tile_rank(graph, predicted, measured, anchors, valid, prior_mass, stats)
            except np.linalg.LinAlgError:
                stats["surface_rank_selection_status"] = "trial_linear_algebra_failure"
            if rank == 0:
                stats["surface_status"] = "affine_sufficient"
                return affine_depth, stats
        modes = _fit_modes(graph, inverse_base, measured, anchors, stats, prior_mass, rank, visual_anchors)
    except np.linalg.LinAlgError:
        stats["surface_status"] = "linear_algebra_failure"
        return affine_depth, stats
    if modes is None:
        return affine_depth, stats
    basis, amplitudes = modes
    coefficients = basis @ amplitudes
    if not np.isfinite(coefficients).all():
        stats.update(surface_status="nonfinite_solution", surface_modes=0, surface_observable_modes=0)
        return affine_depth, stats
    delta = graph.dense_residual(coefficients)
    if not np.isfinite(delta[valid]).all():
        stats["surface_status"] = "nonfinite_solution"
        return affine_depth, stats
    step = _safe_step(inverse_base[valid], delta[valid])
    stats["surface_step"] = step
    if step == 0.:
        stats["surface_status"] = "zero_safe_step"
        return affine_depth, stats
    refined = affine_depth.astype(np.float64, copy=True)
    refined[valid] = 1. / np.maximum(inverse_base[valid] + step * delta[valid], _MIN_INVERSE_DEPTH)
    stats["surface_status"] = "applied"
    return refined, stats
