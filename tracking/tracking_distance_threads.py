"""Opt-in CPU distance-only Torch thread scope; certification happens outside."""
from contextlib import contextmanager
import torch


def requested_threads(cfg):
    value = cfg.get('tracking_distance_cpu_threads', 1)
    if type(value) is not int or value < 1:
        raise ValueError('tracking_distance_cpu_threads must be a positive integer')
    return value


@contextmanager
def distance_cpu_thread_scope(model, mask, requested, certified_epoch):
    # Default 1 is legacy-noop: never force the caller's runtime down to one.
    if requested == 1:
        yield
        return
    xyz = getattr(model, '_xyz', None)
    scales = getattr(model, '_scaling', None)
    eligible = (certified_epoch is not None and type(xyz) is torch.Tensor
                and xyz.device.type == 'cpu' and xyz.ndim == 2 and xyz.shape[1] == 3
                and xyz.dtype in (torch.float32, torch.float64)
                and type(mask) is torch.Tensor and mask.device.type == 'cpu'
                and mask.dtype == torch.bool and mask.numel() == len(xyz)
                and getattr(model, 'active_dynamic_obj_poses', None) is None
                and (scales is None or (type(scales) is torch.Tensor
                     and scales.device.type == 'cpu' and scales.shape == xyz.shape
                     and scales.dtype == xyz.dtype
                     and getattr(model, 'scaling_activation', None) is torch.exp)))
    if not eligible:
        yield
        return
    previous = torch.get_num_threads()
    try:
        if previous != requested:
            torch.set_num_threads(requested)
        yield
    finally:
        if torch.get_num_threads() != previous:
            torch.set_num_threads(previous)
