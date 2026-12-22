from pathlib import Path

import torch

from gaussian_splatting.utils.image_utils import psnr


def sam2_sky_mask_directory(config, save_dir, *, for_export=False):
    """Resolve a run-local output path or an absolute directory of existing masks."""
    setting = (config or {}).get("Results", {}).get("eval_rendering_sam2_sky_mask_dir")
    if not setting:
        return None
    directory = Path(setting)
    if directory.is_absolute():
        return None if for_export else directory
    if not directory.parts or ".." in directory.parts:
        raise ValueError("The relative SAM2 mask directory must be inside the run results")
    return Path(save_dir) / directory if save_dir is not None else None


def load_lidar_eval_mask(config, dataset, frame_idx, frame, device):
    """Build the LiDAR evaluation mask shared by final and periodic renders."""
    results_cfg = config.get("Results", {}) if config is not None else {}
    if not bool(results_cfg.get("eval_rendering_mask", False)):
        return None

    lidar_depth = getattr(frame, "lidar_depth", None)
    if lidar_depth is None and hasattr(dataset, "read_lidar_depthmap"):
        try:
            lidar_depth = dataset.read_lidar_depthmap(frame_idx, frame)
        except Exception:
            lidar_depth = None
    if lidar_depth is None:
        return None

    if isinstance(lidar_depth, torch.Tensor):
        lidar_depth = lidar_depth.to(device=device, dtype=torch.float32)
    else:
        lidar_depth = torch.as_tensor(
            lidar_depth, dtype=torch.float32, device=device
        )
    if lidar_depth.ndim == 3:
        lidar_depth = lidar_depth[0]
    if lidar_depth.ndim != 2 or lidar_depth.numel() == 0:
        return None

    depth_min = float(results_cfg.get("eval_rendering_mask_depth_min", 0.1))
    depth_max = results_cfg.get("eval_rendering_mask_depth_max", None)
    dataset_cfg = getattr(dataset, "config", {})
    dataset_depth_max = dataset_cfg.get("Dataset", {}).get(
        "lidar_depth_max", None
    )
    if depth_max is None or float(depth_max) <= 0.0:
        depth_max = dataset_depth_max
    else:
        depth_max = float(depth_max)

    eval_mask = lidar_depth > depth_min
    if depth_max is not None:
        eval_mask = torch.logical_and(eval_mask, lidar_depth < float(depth_max))

    dilate = max(0, int(results_cfg.get("eval_rendering_mask_dilate", 3)))
    if dilate > 0:
        kernel = 2 * dilate + 1
        eval_mask = torch.nn.functional.max_pool2d(
            eval_mask.float().unsqueeze(0).unsqueeze(0),
            kernel_size=kernel,
            stride=1,
            padding=dilate,
        )[0, 0] > 0.5
    if not torch.any(eval_mask):
        return None
    return eval_mask.float().unsqueeze(0)


def masked_psnr(pred, target, mask=None):
    """Calculate PSNR over all pixels or only pixels selected by ``mask``."""
    if mask is None:
        return float(psnr(pred.unsqueeze(0), target.unsqueeze(0)).item())
    mask_3 = mask.expand_as(pred)
    valid = mask_3 > 0.5
    if not torch.any(valid):
        return None
    mse = ((pred - target) ** 2)[valid].mean().clamp_min(1e-12)
    return float((20 * torch.log10(1.0 / torch.sqrt(mse))).item())


def select_render_eval_frame_ids(
    frame_ids,
    keyframe_ids,
    use_eval_mask,
    keyframes_only=False,
):
    """Select a deterministic evaluation frame set.

    Keyframe-only mode is the frame-set counterpart of periodic rendering.
    The legacy unmasked mode continues to sample non-keyframes every five
    frames, while masked evaluation defaults to all frames.
    """

    frame_ids = sorted(int(frame_idx) for frame_idx in frame_ids)
    keyframe_set = {int(frame_idx) for frame_idx in keyframe_ids}
    if keyframes_only:
        return [frame_idx for frame_idx in frame_ids if frame_idx in keyframe_set]
    if use_eval_mask:
        return frame_ids
    return [
        frame_idx
        for frame_idx in frame_ids
        if frame_idx % 5 == 0 and frame_idx not in keyframe_set
    ]
