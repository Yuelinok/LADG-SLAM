"""Optional per-view nominal projected-size limit for static Gaussians.

The bounded quantity is max(world principal sigma) * max(fx, fy) / camera_z.
It is a nominal size, not a strict upper bound on the off-axis 2-D covariance
Jacobian. Means and view matrices must be the exact inputs sent to native
rasterization, including camera-delta proxy geometry or fixed-camera folding.
No parameter, opacity, point ID or dynamic geometry is changed in place.
"""
import math

import torch


def limit_static_projected_scale(scales, covariance, means3D, view_matrix, fx, fy,
                                 max_pixel_sigma=0., *, dynamic=None,
                                 scaling_modifier=1.):
    """Return scales/packed covariance with an equivalent static size limit.

    Oversized rows receive a uniform factor, preserving principal-axis ratios
    and orientations. Covariance is xx,xy,xz,yy,yz,zz and already includes the
    renderer's scaling modifier; the scale branch accounts for that modifier
    here. Dynamic, invalid and camera_z<=.1 rows retain their original values.
    A zero limit returns the original tensor objects without other validation.
    """
    try:
        maximum = float(max_pixel_sigma)
    except (TypeError, ValueError) as error:
        raise ValueError('gaussian_render_max_static_pixel_sigma must be finite and nonnegative') from error
    if not math.isfinite(maximum) or maximum < 0.:
        raise ValueError('gaussian_render_max_static_pixel_sigma must be finite and nonnegative')
    if maximum == 0.:
        return scales, covariance
    focal = max(float(fx), float(fy))
    if (not math.isfinite(float(fx)) or not math.isfinite(float(fy))
            or min(float(fx), float(fy)) <= 0.):
        raise ValueError('Static projected scale limit requires finite positive focal lengths')
    if not torch.is_tensor(means3D) or means3D.ndim != 2 or means3D.shape[1] != 3:
        raise ValueError('Static projected scale limit requires means3D[N,3]')
    view = torch.as_tensor(view_matrix, device=means3D.device, dtype=means3D.dtype)
    if view.shape != (4, 4):
        raise ValueError('Static projected scale limit requires a row-vector view[4,4]')
    count = len(means3D)
    if dynamic is None or (torch.is_tensor(dynamic) and dynamic.numel() == 0):
        static = torch.ones(count, device=means3D.device, dtype=torch.bool)
    else:
        dynamic = torch.as_tensor(dynamic, device=means3D.device, dtype=torch.bool)
        if dynamic.shape != (count,):
            raise ValueError('Static projected scale limit requires row-aligned dynamic metadata')
        static = ~dynamic
    # Row-vector convention is the rasterizer's convention. Using the original
    # world centers with an un-folded camera delta would give the wrong depth.
    z = means3D @ view[:3, 2] + view[3, 2]
    valid_z = torch.isfinite(means3D).all(1) & torch.isfinite(z) & (z > .1)
    safe_z = torch.where(valid_z, z, torch.ones_like(z))
    cap = maximum * safe_z / focal
    tiny = torch.finfo(means3D.dtype).tiny
    if (scales is None) == (covariance is None):
        raise ValueError('Enabled static projected scale limit requires exactly one scale/covariance path')
    if scales is not None:
        if scales.ndim != 2 or len(scales) != count or scales.shape[1] not in (1, 3):
            raise ValueError('Static projected scale limit requires scales[N,1|3]')
        modifier = abs(float(scaling_modifier))
        if not math.isfinite(modifier):
            raise ValueError('Static projected scale limit requires a finite scaling modifier')
        finite = torch.isfinite(scales).all(1)
        safe = torch.where(finite[:, None], scales, torch.zeros_like(scales))
        largest = safe.amax(1) * modifier
        valid = finite & (safe >= 0.).all(1) & (largest > 0.) & torch.isfinite(largest)
        eligible = static & valid_z & valid
        factor = torch.minimum(torch.ones_like(largest), cap / largest.clamp_min(tiny))
        factor = torch.where(eligible, factor, torch.ones_like(factor))
        return torch.where(eligible[:, None], safe * factor[:, None], scales), covariance
    if covariance.ndim != 2 or covariance.shape != (count, 6):
        raise ValueError('Static projected scale limit requires packed covariance[N,6]')
    finite = torch.isfinite(covariance).all(1)
    safe = torch.where(finite[:, None], covariance, torch.zeros_like(covariance))
    matrix = safe[:, (0, 1, 2, 1, 3, 4, 2, 4, 5)].reshape(-1, 3, 3)
    eigenvalues = torch.linalg.eigvalsh(matrix)
    largest_variance = eigenvalues[:, -1]
    largest = largest_variance.clamp_min(tiny).sqrt()
    valid = (finite & torch.isfinite(eigenvalues).all(1)
             & (eigenvalues[:, 0] >= 0.) & (largest_variance > 0.))
    eligible = static & valid_z & valid
    factor = torch.minimum(torch.ones_like(largest), cap / largest.clamp_min(tiny))
    factor = torch.where(eligible, factor, torch.ones_like(factor))
    return scales, torch.where(eligible[:, None], safe * factor[:, None].square(), covariance)
