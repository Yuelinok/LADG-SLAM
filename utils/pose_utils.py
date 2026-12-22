import numpy as np
import torch

from main.runtime.camera_delta_geometry import _exp_coefficients, _skew


def rt2mat(R, T):
    mat = np.eye(4)
    mat[0:3, 0:3] = R
    mat[0:3, 3] = T
    return mat


def skew_sym_mat(x):
    return _skew(x)


def SO3_exp(theta):
    W = skew_sym_mat(theta)
    a, b, _, _, _ = _exp_coefficients(theta)
    return torch.eye(3, device=theta.device, dtype=theta.dtype) + a * W + b * (W @ W)


def V(theta):
    W = skew_sym_mat(theta)
    _, b, c, _, _ = _exp_coefficients(theta)
    return torch.eye(3, device=theta.device, dtype=theta.dtype) + b * W + c * (W @ W)


def SE3_exp(tau):
    """The renderer's stable on-device exponential, without scalar readbacks."""
    rho = tau[:3]
    theta = tau[3:]
    a, b, c, _, _ = _exp_coefficients(theta)
    W = skew_sym_mat(theta)
    W2 = W @ W
    T = torch.eye(4, device=tau.device, dtype=tau.dtype)
    T[:3, :3] = torch.eye(3, device=tau.device, dtype=tau.dtype) + a * W + b * W2
    T[:3, 3] = rho + b * (W @ rho) + c * (W2 @ rho)
    return T


def update_pose(camera, converged_threshold=1e-4, source="unknown"):
    if getattr(camera, '_tracking_fixed_rotation', None) is not None:
        from tracking.gaussian_tracking_rotation import update_translation
        return update_translation(camera, converged_threshold, source)
    tau = torch.cat([camera.cam_trans_delta, camera.cam_rot_delta], axis=0)
    incremental_update = getattr(camera, "_update_RT_from_increment", None)
    if callable(incremental_update):
        return incremental_update(tau, converged_threshold=converged_threshold, source=source)

    # Compatibility for duck-typed/AST cameras: preserve their update_RT hook.
    T_w2c = torch.eye(4, device=tau.device, dtype=tau.dtype)
    T_w2c[0:3, 0:3] = camera.R
    T_w2c[0:3, 3] = camera.T
    new_w2c = SE3_exp(tau) @ T_w2c
    finite_tau, finite_pose, converged = torch.stack((
        torch.isfinite(tau).all(), torch.isfinite(new_w2c).all(),
        tau.norm() < converged_threshold,
    )).detach().cpu().tolist()
    if not finite_tau:
        print(
            f"Camera[{camera.uid}]: skipping pose update from {source} due to non-finite tau="
            f"{tau.detach().cpu().tolist()}"
        )
        camera.reset_pose_deltas()
        return False

    if not finite_pose:
        print(
            f"Camera[{camera.uid}]: skipping pose update from {source} due to non-finite new_w2c"
        )
        camera.reset_pose_deltas()
        return False

    new_R = new_w2c[0:3, 0:3]
    new_T = new_w2c[0:3, 3]

    updated = camera.update_RT(new_R, new_T, source=source)
    if not updated:
        camera.reset_pose_deltas()
        return False

    with torch.no_grad():
        camera.cam_rot_delta.zero_()
        camera.cam_trans_delta.zero_()
    return converged
