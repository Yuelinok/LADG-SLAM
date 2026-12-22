"""Sparse corrected-monocular targets for online keyframe depth supervision."""

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def sky_mask_downward(sky, margin):
    original = torch.as_tensor(sky).detach().cpu().numpy().astype(bool, copy=False)
    expanded = original.copy()
    for offset in range(1, min(margin, original.shape[0] - 1) + 1):
        expanded[offset:] |= original[:-offset]
    return expanded


def cache_render_depth_targets(viewpoint, depth, candidate, measured_hits, stride, budget):
    """Sample accepted predictions outside the dilated measured-return mask."""
    occupied = cv2.dilate(measured_hits.astype(np.uint8), np.ones((7, 7), np.uint8))
    eligible = candidate & (occupied == 0)
    frame = int(viewpoint.uid)
    offset_y, offset_x = frame % stride, (frame // stride) % stride
    rows, columns = np.nonzero(eligible[offset_y::stride, offset_x::stride])
    if not rows.size:
        return
    if rows.size > budget:
        sample = np.arange(budget) * rows.size // budget
        rows, columns = rows[sample], columns[sample]
    rows, columns = rows * stride + offset_y, columns * stride + offset_x
    viewpoint.monocular_depth_indices = torch.from_numpy(rows * depth.shape[1] + columns)
    viewpoint.monocular_depth_targets = torch.from_numpy(depth[rows, columns].copy())


def monocular_render_depth_loss(package, viewpoint):
    """Huber relative depth error where native depth and opacity are valid."""
    rendered = package["depth"]
    if not rendered.requires_grad:
        raise RuntimeError("Online monocular supervision needs differentiable rendered depth")
    indices = viewpoint.monocular_depth_indices.to(device=rendered.device, non_blocking=True)
    target = viewpoint.monocular_depth_targets.to(
        device=rendered.device, dtype=rendered.dtype, non_blocking=True)
    prediction = rendered.reshape(-1)[indices]
    alpha = package["render_alpha"].detach().reshape(-1)[indices]
    valid = torch.isfinite(prediction) & (prediction > 0) & (alpha >= .10)
    error = (torch.where(valid, prediction, target) - target) / target
    robust_error = F.smooth_l1_loss(error, torch.zeros_like(error), beta=.10, reduction="sum")
    count = valid.sum()
    return robust_error / count.clamp_min(1), count
