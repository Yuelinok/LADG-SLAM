"""Select low-opacity static Gaussians with repeated training-view sky evidence."""

import math

import torch

from main.runtime.fixed_camera import fixed_camera_matrices
from main.mapping.mapping_loss import _static_mask, measured_sky_depth, sky_free_space_mask


def _project(xyz, view):
    # Use the render pose including any pending camera update. The row-vector
    # matrix is cached on real mapping cameras by the fixed-pose renderer.
    matrix, _, _ = fixed_camera_matrices(view, xyz)
    camera = xyz @ matrix[:3, :3] + matrix[3, :3]
    z = camera[:, 2]
    return (camera[:, 0] * float(view.fx) / z.clamp_min(1e-6) + float(view.cx),
            camera[:, 1] * float(view.fy) / z.clamp_min(1e-6) + float(view.cy), z)


def _lidar_surface_match(depth, u, v, z, absolute, relative):
    """Protect centers supported by a measured return within one pixel."""
    height, width = depth.shape
    x, y = u.round().long(), v.round().long()
    match = torch.zeros_like(z, dtype=torch.bool)
    for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1),
                   (-1, -1), (-1, 1), (1, -1), (1, 1)):
        ix, iy = x + dx, y + dy
        inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height) & (z > 0)
        sample = depth[iy.clamp(0, height-1), ix.clamp(0, width-1)]
        match |= inside & (sample > .01) & ((z-sample).abs() <= absolute + relative*z)
    return match


def _footprint_test(sky, u, v, z, radius):
    """Test a conservative bounding square, including off-center visible tails."""
    height, width = sky.shape
    # Extra pixels cover center rounding and the calibrated rasterizer pixel shift.
    r = radius.long().clamp_min(0) + 2
    x, y = u.round().long(), v.round().long()
    x0, x1 = (x-r).clamp(0, width), (x+r+1).clamp(0, width)
    y0, y1 = (y-r).clamp(0, height), (y+r+1).clamp(0, height)
    integral = torch.nn.functional.pad((~sky).int().cumsum(0).cumsum(1), (1, 0, 1, 0))
    outside = integral[y1, x1] - integral[y1, x0] - integral[y0, x1] + integral[y0, x0]
    present = (z > 0) & (radius > 0) & (x1 > x0) & (y1 > y0)
    center_inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    return present & center_inside & (outside == 0), present & (outside > 0)


def build_sky_prune_mask(gaussians, viewpoints, training_cfg, render_view, *, protected_rows=None):
    """Return a full-length resident-row mask and counts, without changing any map state.

    Call between optimizer/topology steps on a single stable resident row population.
    render_view(view, colors) must natively composite all resident Gaussians using
    the differentiable Nx3 color override. Two gradient channels measure incoming
    transmittance times splat alpha summed over sky and non-sky pixels respectively.
    No camera colors are read. A render dict may also provide native per-row radii.
    """
    xyz = gaussians.get_xyz.detach()
    opacity = gaussians.get_opacity.detach().reshape(-1)
    n = len(xyz)
    if len(opacity) != n:
        raise ValueError("Sky pruning requires aligned resident opacity and xyz rows")
    result = torch.zeros(n, dtype=torch.bool, device=xyz.device)
    stats = dict(sky_prune_views=0, sky_prune_low_alpha=0, sky_prune_multiview=0,
                 sky_prune_surface_veto=0, sky_prune_geometry_only=0, sky_prune_selected=0)
    threshold = float(training_cfg.get("sky_prune_alpha_threshold", .03))
    min_views = max(3, int(training_cfg.get("sky_prune_min_views", 3)))
    min_mass = float(training_cfg.get("sky_prune_min_view_mass", .01))
    min_ratio = float(training_cfg.get("sky_prune_sky_ratio", .95))
    absolute = float(training_cfg.get("sky_prune_surface_depth_abs", .20))
    relative = float(training_cfg.get("sky_prune_surface_depth_rel", .01))
    if not (0 < threshold <= 1 and 0 < min_ratio <= 1 and math.isfinite(min_mass)
            and min_mass > 0 and math.isfinite(absolute) and absolute >= 0
            and math.isfinite(relative) and relative >= 0):
        raise ValueError("Invalid sky pruning opacity, contribution or depth thresholds")
    low = (opacity < threshold) & torch.isfinite(opacity) & torch.isfinite(xyz).all(1)
    for name, values in (("dygs", getattr(gaussians, "dygs", None)),
                         ("dynamic_obj_ids", getattr(gaussians, "dynamic_obj_ids", None)),
                         ("protected_rows", protected_rows)):
        if values is None:
            continue
        values = torch.as_tensor(values, device=xyz.device).reshape(-1)
        if not values.numel() and name != "protected_rows":
            continue
        if values.numel() != n:
            raise ValueError(f"Sky pruning {name} does not match current resident rows")
        is_protected = values >= 0 if name == "dynamic_obj_ids" else values.bool()
        low &= ~is_protected
    ids = low.nonzero().flatten()
    stats["sky_prune_low_alpha"] = ids.numel()
    if not ids.numel():
        return result, stats
    unique = {int(v.uid): v for v in viewpoints if v is not None}
    if len(unique) < min_views:
        return result, stats

    mass_sky = opacity.new_zeros(len(ids))
    mass_non_sky = torch.zeros_like(mass_sky)
    votes = torch.zeros_like(mass_sky, dtype=torch.int32)
    geometric_votes = torch.zeros_like(votes)
    saw_non_sky_footprint = torch.zeros_like(votes, dtype=torch.bool)
    surface = torch.zeros_like(saw_non_sky_footprint)
    finite = torch.ones_like(surface)
    positions = xyz[ids]
    for view in unique.values():
        depth = measured_sky_depth(view)
        if depth is None:
            continue
        depth = torch.as_tensor(depth, device=xyz.device).detach()
        if depth.ndim == 3 and depth.shape[0] == 1:
            depth = depth[0]
        if depth.ndim != 2 or not (torch.isfinite(depth) & (depth > .01)).any():
            continue
        sky = sky_free_space_mask(depth).reshape(depth.shape)
        static = _static_mask(view, depth)
        if static is not None:
            sky = sky & static.reshape_as(sky)
        u, v, z = _project(positions, view)
        surface |= _lidar_surface_match(depth, u, v, z, absolute, relative)
        # Positive, equal channel values; source geometry/opacity stays unmodified.
        with torch.enable_grad():
            colors = xyz.new_full((n, 3), .5, requires_grad=True)
            package = render_view(view, colors)
            rgb = package["render"] if isinstance(package, dict) else package
            if rgb.shape != (3, *depth.shape):
                raise ValueError("Sky pruning render and training depth shapes differ")
            probe = rgb[0, sky].sum() + rgb[1, ~sky].sum()
            g = torch.autograd.grad(probe, colors)[0].detach()[ids]
        finite &= torch.isfinite(g).all(1)
        sky_contribution = g[:, 0].clamp_min(0)
        mass_sky += sky_contribution
        mass_non_sky += g[:, 1].clamp_min(0)
        votes += (sky_contribution >= min_mass).int()
        # An opacity below the rasterizer's 1/255 threshold has no composited
        # evidence. Its footprint must lie entirely in sky in several cameras
        # and never intersect a non-sky pixel in any inspected camera.
        radii = package.get("radii") if isinstance(package, dict) else None
        if radii is None:
            saw_non_sky_footprint.fill_(True)
        else:
            if radii.numel() != n:
                raise ValueError("Sky pruning radii do not match current resident rows")
            contained, overlaps = _footprint_test(sky, u, v, z, radii.detach().reshape(-1)[ids])
            geometric_votes += contained.int()
            saw_non_sky_footprint |= overlaps
        stats["sky_prune_views"] += 1

    repeated = votes >= min_views
    attributed = repeated & (mass_sky >= min_ratio * (mass_sky + mass_non_sky))
    faded = ((opacity[ids] <= 1./255) & (geometric_votes >= min_views)
             & ~saw_non_sky_footprint & ~attributed)
    result[ids] = (attributed | faded) & finite & ~surface
    stats.update(sky_prune_multiview=int(repeated.sum().item()),
                 sky_prune_surface_veto=int(((attributed | faded) & surface).sum().item()),
                 sky_prune_geometry_only=int((faded & finite & ~surface).sum().item()),
                 sky_prune_selected=int(result.sum().item()))
    return result, stats
