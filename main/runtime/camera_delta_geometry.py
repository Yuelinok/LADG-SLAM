"""Differentiable camera increments through the rasterizer's Gaussian inputs.

The CUDA ABI does not differentiate camera matrices. For a left camera-space
increment D and column-vector world-to-camera B, render B^-1 D B times the
Gaussians with the unchanged camera B. Centers AND covariances must transform.
"""

import torch


def _skew(vector):
    x, y, z = vector.unbind()
    zero = x * 0.0
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(3, 3)


def _exp_coefficients(theta):
    """Rodrigues/V/quaternion coefficients with finite derivatives at zero.

    Both branches are finite: torch.where alone does not guard a 0/0 backward.
    The decision stays on device instead of synchronizing for a Python branch.
    """
    squared = theta.square().sum()
    # The wider polynomial interval also avoids float32 cancellation in V.
    safe_squared = squared.clamp_min(1e-2)
    angle = safe_squared.sqrt()
    small = squared < 1e-2
    a = torch.where(small, 1 - squared / 6 + squared.square() / 120,
                    angle.sin() / angle)
    b = torch.where(small, .5 - squared / 24 + squared.square() / 720,
                    (1 - angle.cos()) / safe_squared)
    c = torch.where(small, 1 / 6 - squared / 120 + squared.square() / 5040,
                    (angle - angle.sin()) / (safe_squared * angle))
    qw = torch.where(small, 1 - squared / 8 + squared.square() / 384,
                     (angle * .5).cos())
    qv = torch.where(small, .5 - squared / 48 + squared.square() / 3840,
                     (angle * .5).sin() / angle)
    return a, b, c, qw, qv


class CameraDeltaGeometry:
    def __init__(self, base_view, theta, rho):
        # Stored view matrices use row vectors: base_view[:3,:3] == B.R.T.
        world_from_camera = base_view[:3, :3]
        base_translation = base_view[3, :3]
        a, b, c, qw, qv = _exp_coefficients(theta)
        skew = _skew(theta)
        squared_skew = skew @ skew
        rotation_delta = a * skew + b * squared_skew
        translation = rho + b * (skew @ rho) + c * (squared_skew @ rho)
        self.rotation_delta = world_from_camera @ rotation_delta @ world_from_camera.T
        self.translation = world_from_camera @ (rotation_delta @ base_translation + translation)
        self.quaternion = torch.cat((qw.reshape(1), qv * (world_from_camera @ theta)))
        # Pure camera rotation leaves the physical center unchanged. Radiance
        # must use this center and original world positions, not moved proxies.
        self.camera_center = -(world_from_camera @ base_translation) - world_from_camera @ (
            translation + rotation_delta.T @ translation)

    def means(self, means):
        # Residual form preserves the exact zero-delta forward values.
        return means + means @ self.rotation_delta.T + self.translation

    def rotations(self, rotations):
        """Left-compose scalar-first (w,x,y,z) Gaussian orientations."""
        w, x, y, z = self.quaternion.unbind()
        rw, rx, ry, rz = rotations.unbind(-1)
        return torch.stack((w * rw - x * rx - y * ry - z * rz,
                            w * rx + x * rw + y * rz - z * ry,
                            w * ry - x * rz + y * rw + z * rx,
                            w * rz + x * ry - y * rx + z * rw), dim=-1)

    def covariance(self, packed):
        """Rotate the rasterizer's xx,xy,xz,yy,yz,zz covariance representation."""
        xx, xy, xz, yy, yz, zz = packed.unbind(-1)
        covariance = torch.stack((xx, xy, xz, xy, yy, yz, xz, yz, zz), dim=-1).reshape(-1, 3, 3)
        change = self.rotation_delta @ covariance
        rotated = covariance + change + change.transpose(-1, -2) + change @ self.rotation_delta.T
        return torch.stack((rotated[:, 0, 0], rotated[:, 0, 1], rotated[:, 0, 2],
                            rotated[:, 1, 1], rotated[:, 1, 2], rotated[:, 2, 2]), dim=-1)


def camera_delta_geometry(viewpoint_camera, reference):
    """Return None only when the camera has no valid increment tensors.

    Nonzero increments mean the same thing under no_grad and for detached
    tensors, which also permits faithful finite-difference evaluation.
    """
    theta = getattr(viewpoint_camera, "cam_rot_delta", None)
    rho = getattr(viewpoint_camera, "cam_trans_delta", None)
    if not (torch.is_tensor(theta) and torch.is_tensor(rho)):
        return None
    if theta.numel() != 3 or rho.numel() != 3:
        return None
    theta = theta.to(device=reference.device, dtype=reference.dtype).reshape(3)
    rho = rho.to(device=reference.device, dtype=reference.dtype).reshape(3)
    base_view = viewpoint_camera.world_view_transform.to(device=reference.device, dtype=reference.dtype)
    return CameraDeltaGeometry(base_view, theta, rho)
