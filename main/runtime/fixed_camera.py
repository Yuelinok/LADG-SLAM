"""Cached, detached camera matrices for mapping with a fixed camera pose.

Pending increments are folded into the small camera matrices, never applied
to every Gaussian. Gaussian parameters still participate in autograd. The
cache follows tensor identity/version, including pose corrections and resets.
"""

import torch

from main.runtime.camera_delta_geometry import _exp_coefficients, _skew


def _tensor_signature(tensors, reference):
    keys = []
    for tensor in tensors:
        if tensor is None:
            keys.append(None)
        elif torch.is_tensor(tensor):
            try:
                keys.append((id(tensor), tensor._version, tuple(tensor.shape)))
            except RuntimeError:
                # Inference tensors have no version counter. Do not cache
                # values whose in-place changes cannot be detected.
                return None
        else:
            return None
    return (reference.device, reference.dtype, *keys)


@torch.no_grad()
def fixed_camera_matrices(camera, reference):
    """Return (row-vector view, full projection, center) without pose gradients.

Camera/BA mutations must use regular tensor operations or replace tensors;
unversioned external writes through ``.data`` cannot invalidate any versioned
cache. A nonzero detached increment is fully represented, not silently dropped.
"""
    rotation, translation = getattr(camera, 'R', None), getattr(camera, 'T', None)
    projection = getattr(camera, 'projection_matrix', None)
    theta, rho = getattr(camera, 'cam_rot_delta', None), getattr(camera, 'cam_trans_delta', None)
    direct = all(torch.is_tensor(value) for value in (rotation, translation, projection))
    if direct:
        sources = (rotation, translation, projection, theta, rho)
    else:
        base = camera.world_view_transform
        full = camera.full_proj_transform
        sources = (base, full, theta, rho)
    signature = _tensor_signature(sources, reference)
    cached = getattr(camera, '_fixed_render_camera_cache', None)
    if signature is not None and cached is not None and cached[0] == signature:
        return cached[1]

    if direct:
        base = torch.eye(4, device=reference.device, dtype=reference.dtype)
        base[:3, :3] = rotation.detach().to(reference).T
        base[3, :3] = translation.detach().to(reference).reshape(3)
        projection = projection.detach().to(reference)
    else:
        base = base.detach().to(reference)
        # Legacy camera-like objects may only expose a full projection. This
        # small inverse occurs only on a cache miss, never per Gaussian.
        projection = torch.linalg.solve(base, full.detach().to(reference))

    view = base
    if (torch.is_tensor(theta) and torch.is_tensor(rho)
            and theta.numel() == 3 and rho.numel() == 3):
        theta = theta.detach().to(reference).reshape(3)
        rho = rho.detach().to(reference).reshape(3)
        a, b, c, _, _ = _exp_coefficients(theta)
        skew = _skew(theta)
        squared_skew = skew @ skew
        change = a * skew + b * squared_skew
        delta = torch.zeros_like(base)
        delta[:3, :3] = change.T
        delta[3, :3] = rho + b * (skew @ rho) + c * (squared_skew @ rho)
        # Residual composition preserves exact zero-increment matrix entries.
        view = base + base @ delta
    matrices = (view, view @ projection, torch.linalg.inv(view)[3, :3])
    if signature is not None:
        # Retain the small source tensors to prevent Python id reuse while
        # cached. There are no Gaussian/image tensors or camera reference cycles.
        camera._fixed_render_camera_cache = (signature, matrices, sources)
    return matrices
