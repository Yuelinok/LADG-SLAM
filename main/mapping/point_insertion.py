"""Selection helpers for keyframe point insertion."""

from typing import Tuple

import torch


def select_rgb_residual_insertions(
    alpha_insert_mask: torch.Tensor,
    rgb_l1_error: torch.Tensor,
    rendered_depth: torch.Tensor,
    lidar_depth: torch.Tensor,
    rgb_threshold: float,
    depth_abs_tolerance: float,
    depth_rel_tolerance: float,
    max_extra_points: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the combined insertion mask and RGB-residual-only additions.

    RGB residuals may add a point at a high-alpha pixel when the rendered
    surface agrees with the LiDAR hit, or lies behind it.  A rendered surface
    in front of the LiDAR hit is deliberately not handled by adding another
    (occluded) point; free-space/opacity constraints must suppress that
    foreground geometry first.
    """

    alpha_insert_mask = alpha_insert_mask.bool().reshape(-1)
    rgb_l1_error = rgb_l1_error.reshape(-1)
    rendered_depth = rendered_depth.reshape(-1)
    lidar_depth = lidar_depth.reshape(-1)
    expected = alpha_insert_mask.numel()
    if not (
        rgb_l1_error.numel() == expected
        and rendered_depth.numel() == expected
        and lidar_depth.numel() == expected
    ):
        raise ValueError("insertion mask inputs must have the same number of elements")

    tolerance = torch.maximum(
        torch.full_like(lidar_depth, max(0.0, float(depth_abs_tolerance))),
        lidar_depth * max(0.0, float(depth_rel_tolerance)),
    )
    valid_depth = (
        torch.isfinite(rendered_depth)
        & torch.isfinite(lidar_depth)
        & (rendered_depth > 0.0)
        & (lidar_depth > 0.0)
    )
    depth_delta = rendered_depth - lidar_depth
    depth_consistent = torch.abs(depth_delta) <= tolerance
    rendered_surface_behind = depth_delta > tolerance
    depth_safe = valid_depth & (depth_consistent | rendered_surface_behind)

    residual_insert_mask = (
        ~alpha_insert_mask
        & torch.isfinite(rgb_l1_error)
        & (rgb_l1_error > max(0.0, float(rgb_threshold)))
        & depth_safe
    )

    max_extra_points = int(max_extra_points)
    residual_count = int(residual_insert_mask.count_nonzero().item())
    if max_extra_points > 0 and residual_count > max_extra_points:
        candidate_indices = torch.nonzero(
            residual_insert_mask, as_tuple=False
        ).flatten()
        candidate_errors = rgb_l1_error[candidate_indices]
        selected = torch.topk(
            candidate_errors,
            k=max_extra_points,
            largest=True,
            sorted=False,
        ).indices
        limited_mask = torch.zeros_like(residual_insert_mask)
        limited_mask[candidate_indices[selected]] = True
        residual_insert_mask = limited_mask

    return alpha_insert_mask | residual_insert_mask, residual_insert_mask
