"""Rigid camera inversion without translation-dependent 4x4 LU roundoff."""
import torch


def camera_to_world_rigid(rotation, translation):
    """Invert validated W2C R,t; retain device/dtype and use FP64 for the center.

    Only small numerical departures from SO(3) are repairable. Reflections,
    nonfinite values and materially non-rigid inputs are errors, not poses.
    This runs at map insertion boundaries, not per Gaussian or tracking step.
    """
    if rotation.shape != (3, 3) or translation.shape != (3,):
        raise ValueError('camera R,t must have shapes (3,3) and (3,)')
    R, t = rotation.to(torch.float64), translation.to(torch.float64)
    identity = torch.eye(3, dtype=R.dtype, device=R.device)
    error = (R.T @ R - identity).abs().amax()
    determinant = torch.linalg.det(R)
    finite, drift, det = torch.stack((
        (torch.isfinite(R).all() & torch.isfinite(t).all()).to(R.dtype),
        error, determinant)).detach().cpu().tolist()
    if not finite or drift > 1e-4 or abs(det - 1.) > 1e-4:
        raise ValueError('camera W2C must be a finite proper rigid transform')
    if drift > 1e-5 or abs(det - 1.) > 1e-5:
        U, _, Vh = torch.linalg.svd(R)
        R = U @ Vh
    result = torch.eye(4, dtype=R.dtype, device=R.device)
    result[:3, :3] = R.T
    result[:3, 3] = -(R.T @ t)
    return result.to(dtype=rotation.dtype)
