"""Road-object registration with a fixed up axis and measured correspondences.

The initial object rotation defines a world basis. Only yaw in that basis and
3D translation are fitted; a partial vehicle side cannot acquire arbitrary
roll/pitch from a rank-deficient 3D SVD. Correspondences query model -> current
returns so a small first model does not need to explain an entire new vehicle.
"""
import math

import torch


def _yaw_fit(source, target, basis, origin):
    """Fit canonical -> world with rotation=basis @ Rz(yaw)."""
    target_basis = (target - origin) @ basis
    source_center = source.mean(0)
    target_center = target_basis.mean(0)
    a = source[:, :2] - source_center[:2]
    b = target_basis[:, :2] - target_center[:2]
    source_energy, target_energy = a.square().sum(), b.square().sum()
    # A vertical line/coincident cloud has no measurable yaw. Horizontal
    # rank-one data is useful: yaw is still observable for a vertical panel.
    if float(source_energy) <= 1e-8 or float(target_energy) <= 1e-8:
        return None
    cosine = (a * b).sum()
    sine = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()
    magnitude = torch.hypot(cosine, sine)
    if float(magnitude) <= max(1e-8, float(torch.sqrt(source_energy * target_energy)) * 1e-5):
        return None
    cosine, sine = cosine / magnitude, sine / magnitude
    yaw = torch.eye(3, device=source.device, dtype=source.dtype)
    yaw[0, 0], yaw[0, 1] = cosine, -sine
    yaw[1, 0], yaw[1, 1] = sine, cosine
    translation = target_center - source_center @ yaw.T
    rotation = basis @ yaw
    center = origin + translation @ basis.T
    if not bool(torch.isfinite(rotation).all() & torch.isfinite(center).all()):
        return None
    return rotation, center


@torch.no_grad()
def upright_icp_pose_world(source_local, target_world, init_rotation, init_center,
                           *, iters=8, min_points=20, max_correspondence=1.2,
                           min_fitness=.25, max_rmse=.8, trim_fraction=.85,
                           diagnostics=None):
    """Return a validated yaw+translation pose, or None without mutating inputs.

    Fitness is gated source-model support / all finite model points. RMSE is
    evaluated after the fit over the robust source correspondences. A finite
    correspondence radius and a trimmed residual tail reject unseen surfaces
    and nearby background; these checks do not create geometric measurements.
    """
    stats = diagnostics if diagnostics is not None else {}
    stats.update(mode="upright_source_to_target", status="invalid_inputs",
                 source_points=0, target_points=0, iterations=0)
    parameters = (max_correspondence, min_fitness, max_rmse, trim_fraction)
    if not all(math.isfinite(float(x)) for x in parameters):
        return None
    if (max_correspondence <= 0 or max_rmse < 0 or not 0 <= min_fitness <= 1
            or not 0 < trim_fraction <= 1 or min_points < 3 or iters < 1):
        return None
    if (source_local.ndim != 2 or source_local.shape[1] != 3
            or target_world.ndim != 2 or target_world.shape[1] != 3
            or tuple(init_rotation.shape) != (3, 3) or tuple(init_center.shape) != (3,)):
        return None
    device, dtype = source_local.device, source_local.dtype
    if dtype not in (torch.float32, torch.float64):
        return None
    target_world = target_world.to(device=device, dtype=dtype)
    basis = init_rotation.detach().to(device=device, dtype=dtype)
    origin = init_center.detach().to(device=device, dtype=dtype)
    if not bool(torch.isfinite(basis).all() & torch.isfinite(origin).all()):
        return None
    identity = torch.eye(3, device=device, dtype=dtype)
    if not bool(torch.allclose(basis.T @ basis, identity, atol=1e-3, rtol=1e-3)):
        return None
    if float(torch.linalg.det(basis)) <= 0:
        return None
    source_local = source_local[torch.isfinite(source_local).all(1)]
    target_world = target_world[torch.isfinite(target_world).all(1)]
    stats.update(source_points=len(source_local), target_points=len(target_world))
    if len(source_local) < min_points or len(target_world) < min_points:
        stats["status"] = "insufficient_points"
        return None
    rotation, center = basis.clone(), origin.clone()
    # cdist's matrix formula loses small distances when world coordinates are
    # large. Subtract the same fixed origin from both sets before matching.
    target_relative = target_world - origin
    best = None
    best_rmse = float("inf")
    gate2 = float(max_correspondence) ** 2

    def correspondences(current_rotation, current_center):
        world = source_local @ current_rotation.T + (current_center - origin)
        distances2 = torch.cdist(world, target_relative).square()
        nearest_distance2, nearest_indices = distances2.min(1)
        supported = torch.nonzero(nearest_distance2 < gate2).flatten()
        support_count = len(supported)
        if support_count < min_points:
            return None, support_count
        keep_count = min(support_count, max(min_points, math.ceil(support_count * trim_fraction)))
        if keep_count < support_count:
            supported = supported[torch.topk(nearest_distance2[supported], keep_count,
                                             largest=False, sorted=False).indices]
        return (supported, nearest_indices[supported]), support_count

    for iteration in range(int(iters)):
        pairs, supported_count = correspondences(rotation, center)
        stats.update(iterations=iteration + 1, supported_points=supported_count,
                     fitness=supported_count / len(source_local))
        if pairs is None:
            stats["status"] = "insufficient_correspondences"
            break
        rows, target_rows = pairs
        fitted = _yaw_fit(source_local[rows], target_world[target_rows], basis, origin)
        if fitted is None:
            stats["status"] = "unobservable_yaw"
            break
        next_rotation, next_center = fitted
        evaluated, support_count = correspondences(next_rotation, next_center)
        if evaluated is None:
            stats["status"] = "insufficient_fitted_correspondences"
            break
        rows, target_rows = evaluated
        residual = (source_local[rows] @ next_rotation.T + (next_center - origin)
                    - target_relative[target_rows])
        rmse = float(torch.sqrt(residual.square().sum(1).mean()))
        fitness = support_count / len(source_local)
        stats.update(supported_points=support_count, trimmed_points=len(rows),
                     fitness=fitness, rmse=rmse)
        if fitness >= min_fitness and rmse <= max_rmse and rmse < best_rmse:
            best = (next_rotation.clone(), next_center.clone())
            best_rmse = rmse
            stats["accepted_fitness"], stats["accepted_rmse"] = fitness, rmse
        difference = torch.max((next_rotation - rotation).abs()) + torch.max((next_center - center).abs())
        rotation, center = next_rotation, next_center
        if float(difference) < 1e-6:
            break
    stats["status"] = "accepted" if best is not None else stats.get("status", "rejected")
    if best is None and stats["status"] == "invalid_inputs":
        stats["status"] = "fitness_or_rmse_rejected"
    return best
