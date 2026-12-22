"""Depth preprocessing ported from the upstream mapper (see THIRD_PARTY.md).

The TensorRT SPNet wrapper from upstream is intentionally not copied: it is a
runtime binding, not mapping logic, and its engine files are resolution-bound.
``complete_sparse_depth`` provides a deterministic, dependency-free fallback
that preserves measured depth and refuses to propagate across strong RGB
edges.
"""

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


def build_sky_like_depth_mask(
    depth: np.ndarray, max_depth: float, margin: int = 5
) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError("depth must have shape (H, W)")
    valid = np.isfinite(depth) & (depth > 0.0) & (depth <= float(max_depth))
    height, width = depth.shape
    top = np.full(width, -1, dtype=np.int32)
    for x in range(width):
        rows = np.flatnonzero(valid[:, x])
        if rows.size:
            top[x] = int(rows[0])

    known_columns = np.flatnonzero(top >= 0)
    mask = np.ones((height, width), dtype=bool)
    if known_columns.size == 0:
        return np.zeros_like(mask)

    left = np.full(width, -1, dtype=np.int32)
    right = np.full(width, -1, dtype=np.int32)
    nearest_row = -1
    for x in range(width):
        if top[x] >= 0:
            nearest_row = top[x]
        left[x] = nearest_row
    nearest_row = -1
    for x in range(width - 1, -1, -1):
        if top[x] >= 0:
            nearest_row = top[x]
        right[x] = nearest_row
    for x in np.flatnonzero(top < 0):
        if left[x] >= 0 and right[x] >= 0:
            top[x] = (left[x] + right[x]) // 2
        else:
            top[x] = max(left[x], right[x])
    for x in range(width):
        sky_bottom = max(0, int(top[x]) - int(margin))
        mask[:sky_bottom, x] = False
    return mask


def apply_depth_validity(
    depth: np.ndarray,
    min_depth: float,
    max_depth: float,
    region_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    result = np.asarray(depth, dtype=np.float32).copy()
    valid = (
        np.isfinite(result)
        & (result > float(min_depth))
        & (result <= float(max_depth))
    )
    if region_mask is not None:
        region_mask = np.asarray(region_mask, dtype=bool)
        if region_mask.shape != result.shape:
            raise ValueError("region_mask must have the same shape as depth")
        valid &= region_mask
    result[~valid] = 0.0
    return result


def complete_sparse_depth(
    depth: np.ndarray,
    image: Optional[np.ndarray] = None,
    iterations: int = 24,
    edge_threshold: float = 0.1,
    region_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Fill sparse holes with iterative nearest-neighbour propagation.

    Original measurements are copied back at the end.  When RGB is supplied,
    propagation is stopped at high-gradient pixels, mirroring the upstream mapper's
    rejection of completed depth near Sobel edges.
    """

    source = np.asarray(depth, dtype=np.float32)
    if source.ndim != 2:
        raise ValueError("depth must have shape (H, W)")
    device = torch.device("cpu")
    filled = torch.from_numpy(source.copy()).to(device=device).view(1, 1, *source.shape)
    known = torch.isfinite(filled) & (filled > 0)
    filled = torch.where(known, filled, torch.zeros_like(filled))

    allowed = torch.ones_like(known)
    if region_mask is not None:
        allowed &= torch.from_numpy(np.asarray(region_mask, dtype=bool)).view_as(known)
    if image is not None:
        rgb = np.asarray(image, dtype=np.float32)
        if rgb.ndim == 3 and rgb.shape[:2] == source.shape:
            gray = torch.from_numpy(rgb[..., :3].mean(axis=2)).view(1, 1, *source.shape)
            grad_x = F.pad(torch.abs(gray[..., :, 1:] - gray[..., :, :-1]), (1, 0, 0, 0))
            grad_y = F.pad(torch.abs(gray[..., 1:, :] - gray[..., :-1, :]), (0, 0, 1, 0))
            allowed &= torch.maximum(grad_x, grad_y) < float(edge_threshold)

    for _ in range(max(1, int(iterations))):
        if bool(torch.all(known | ~allowed)):
            break
        neighbours = F.max_pool2d(filled, kernel_size=3, stride=1, padding=1)
        can_fill = (~known) & allowed & (neighbours > 0)
        if not bool(torch.any(can_fill)):
            break
        filled = torch.where(can_fill, neighbours, filled)
        known |= can_fill

    result = filled[0, 0].numpy()
    measured = np.isfinite(source) & (source > 0)
    result[measured] = source[measured]
    return result.astype(np.float32, copy=False)
