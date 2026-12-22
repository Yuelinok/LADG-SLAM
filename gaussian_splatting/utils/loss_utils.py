#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from math import exp
from functools import lru_cache

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd import Variable


def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()


def l1_loss_weight(network_output, gt):
    image = gt.detach().cpu().numpy().transpose((1, 2, 0))
    rgb_raw_gray = np.dot(image[..., :3], [0.2989, 0.5870, 0.1140])
    sobelx = cv2.Sobel(rgb_raw_gray, cv2.CV_64F, 1, 0, ksize=5)
    sobely = cv2.Sobel(rgb_raw_gray, cv2.CV_64F, 0, 1, ksize=5)
    sobel_merge = np.sqrt(sobelx * sobelx + sobely * sobely) + 1e-10
    sobel_merge = np.exp(sobel_merge)
    sobel_merge /= np.max(sobel_merge)
    sobel_merge = torch.from_numpy(sobel_merge)[None, ...].to(gt.device)

    return torch.abs((network_output - gt) * sobel_merge).mean()


def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()


def gaussian(window_size, sigma):
    gauss = torch.Tensor(
        [
            exp(-((x - window_size // 2) ** 2) / float(2 * sigma**2))
            for x in range(window_size)
        ]
    )
    return gauss / gauss.sum()


def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(
        _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    )
    return window


def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)


@lru_cache(maxsize=16)
def _masked_ssim_windows(window_size, channels, device, dtype):
    """Small, bounded device cache; no per-step CPU window or GPU transfer."""
    offsets = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    weights = torch.exp(-offsets.square() / (2.0 * 1.5**2))
    weights = weights / weights.sum()
    horizontal = weights.view(1, 1, 1, -1).expand(channels, 1, 1, -1).contiguous()
    vertical = weights.view(1, 1, -1, 1).expand(channels, 1, -1, 1).contiguous()
    return horizontal, vertical


def masked_ssim(img1, img2, mask, window_size=11, size_average=True):
    """SSIM using only valid neighbors and valid window centers (NCHW).

    The local Gaussian moments are divided by the local valid-mask mass.
    Image boundaries and mask holes are therefore missing observations, not
    artificial black pixels. Only valid centers contribute to the final mean;
    an empty mask returns similarity 1 and hence zero DSSIM and zero gradients.
    Legacy ``ssim`` remains unchanged for callers using its padding convention.
    """
    if img1.ndim != 4 or img1.shape != img2.shape:
        raise ValueError("masked_ssim images must have matching NCHW shapes")
    if window_size < 1 or window_size % 2 != 1:
        raise ValueError("masked_ssim window_size must be a positive odd integer")
    if (mask.ndim != 4 or mask.shape[1] != 1
            or mask.shape[0] not in (1, img1.shape[0])
            or mask.shape[-2:] != img1.shape[-2:]):
        raise ValueError("masked_ssim mask must have shape (N or 1, 1, H, W)")
    if img1.device != img2.device or img1.dtype != img2.dtype:
        raise ValueError("masked_ssim images must have matching device and dtype")
    # Accumulate the moments in at least float32, including under autocast.
    dtype = torch.float32 if img1.dtype in (torch.float16, torch.bfloat16) else img1.dtype
    valid = mask.detach().to(device=img1.device, dtype=torch.bool).expand(img1.shape[0], -1, -1, -1)
    with torch.autocast(device_type=img1.device.type, enabled=False):
        first = torch.where(valid, img1.to(dtype), 0.0)
        second = torch.where(valid, img2.to(dtype), 0.0)
        weight = valid.to(dtype)
        channels = img1.shape[1]
        # Filter all five moments and their shared denominator together. The
        # Gaussian is separable: two 11-tap passes replace 121-tap convolutions.
        moments = torch.cat((first, second, first.square(), second.square(),
                             first * second, weight), dim=1)
        groups = 5 * channels + 1
        horizontal, vertical = _masked_ssim_windows(window_size, groups, img1.device, dtype)
        moments = F.conv2d(moments, horizontal, padding=(0, window_size // 2), groups=groups)
        moments = F.conv2d(moments, vertical, padding=(window_size // 2, 0), groups=groups)
        mass = moments[:, -1:].clamp_min(torch.finfo(dtype).eps)
        mu1, mu2, square1, square2, cross = (moments[:, :-1] / mass).split(channels, dim=1)
        variance1 = (square1 - mu1.square()).clamp_min(0.0)
        variance2 = (square2 - mu2.square()).clamp_min(0.0)
        covariance = cross - mu1 * mu2
        c1, c2 = 0.01**2, 0.03**2
        similarity = ((2 * mu1 * mu2 + c1) * (2 * covariance + c2)
                      / ((mu1.square() + mu2.square() + c1) * (variance1 + variance2 + c2)))
        # Tiny cancellation errors in nearly constant windows can exceed 1.
        similarity = similarity.clamp(-1.0, 1.0)
        dissimilarity = torch.where(valid, 1.0 - similarity, 0.0)
        if size_average:
            return 1.0 - dissimilarity.sum() / (weight.sum() * channels).clamp_min(1.0)
        return 1.0 - dissimilarity.sum(dim=(1, 2, 3)) / (
            weight.sum(dim=(1, 2, 3)) * channels).clamp_min(1.0)


def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = (
        F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    )
    sigma2_sq = (
        F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    )
    sigma12 = (
        F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel)
        - mu1_mu2
    )

    C1 = 0.01**2
    C2 = 0.03**2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)
