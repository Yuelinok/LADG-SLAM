"""Bound directional color without coupling the bound to a viewing direction.

Real spherical harmonics obey the addition theorem: the non-DC basis vector
has norm sqrt(((degree + 1)^2 - 1)/(4*pi)) in every unit direction. Bounding
each color channel's coefficient-vector norm therefore bounds its directional
RGB residual, and commutes with rigid rotations of the SH coefficients.
"""
import math

import torch


def color_residual_limit(config):
    value = (config or {}).get('Training', {}).get('gaussian_sh_max_color_residual', 0.)
    if isinstance(value, bool):
        raise ValueError('gaussian_sh_max_color_residual must be a nonnegative number')
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError('gaussian_sh_max_color_residual must be finite and nonnegative')
    return value


def _coefficient_radius(rest, config):
    limit = color_residual_limit(config)
    count = rest.shape[1]
    if limit == 0. or count == 0:
        return None
    degree = math.isqrt(count + 1) - 1
    if (degree + 1) ** 2 != count + 1 or degree < 1 or degree > 4:
        raise ValueError('SH residual bound requires complete degrees 0 through 4')
    return limit / math.sqrt(count / (4. * math.pi))


def effective_sh_rest(rest, config):
    """Smoothly limit each channel, preserving raw Parameters and SH rotation.

    This is the identity to first order at initialization. Scaling before the
    norm avoids float32 overflow for large but finite raw coefficients.
    Disabled/SH0 returns the original tensor and preserves the legacy path.
    """
    radius = _coefficient_radius(rest, config)
    if radius is None or rest.numel() == 0:
        return rest
    scale = rest.abs().amax(dim=1, keepdim=True).clamp_min(radius)
    normalized = rest / scale
    denominator = torch.sqrt((radius / scale).square() + normalized.square().sum(dim=1, keepdim=True))
    return normalized * (radius / denominator)


def restore_baked_sh_rest(rest, config, sidecar):
    """Invert our effective PLY representation before a guarded model loads it.

    Full checkpoints store raw coefficients. PLYs store effective coefficients
    for conventional viewers; their explicit sidecar prevents applying this
    parameterization twice. Old/unbounded PLYs retain their previous semantics.
    """
    if (sidecar.get('sh_coefficients') != 'effective'
            or float(sidecar.get('sh_max_color_residual', 0.)) <= 0.):
        return rest
    radius = _coefficient_radius(rest, config)
    if radius is None or rest.numel() == 0:
        return rest
    squared = rest.square().sum(dim=1, keepdim=True) / (radius * radius)
    if bool((squared > 1. + 1e-5).any()):
        raise ValueError('PLY appearance exceeds the configured SH color residual limit')
    # Float32 export/SH rotation can round an almost saturated vector to the
    # boundary. The margin changes its effective value by less than 1e-6.
    return rest / (1. - squared.clamp_max(1. - 1e-6)).sqrt()


def ply_appearance_metadata(config):
    return dict(sh_coefficients='effective',
                sh_max_color_residual=color_residual_limit(config))
