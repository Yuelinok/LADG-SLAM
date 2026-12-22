"""One tracking call's immutable NumPy LiDAR-depth conversion.

The optimizer and checkpoint checks may share this tensor; its source is fixed
while tracking executes. Only conversion is cached, never a loss, opacity mask,
gradient, exposure or render. No camera/owner attribute retains CUDA storage.
"""

from contextvars import ContextVar
from functools import wraps


FLAG = 'use_tracking_depth_tensor_cache'
_ACTIVE = ContextVar('tracking_depth_tensor_cache', default=None)


class _FrameDepthCache:
    def __init__(self, view):
        self.view = view
        self.key = None
        self.source = None
        self.tensor = None

    def clear(self):
        self.key = self.source = self.tensor = self.view = None

    def convert(self, view, source, device, converter):
        # Read no array/device metadata on the disabled/foreign-camera path.
        if view is not self.view:
            return converter(source, device)
        import numpy as np
        import torch
        if not isinstance(source, np.ndarray):
            return converter(source, device)
        target_device = torch.device(device)
        if target_device.type == 'cuda' and target_device.index is None:
            target_device = torch.device('cuda', torch.cuda.current_device())
        # The source is immutable during this call. Replacing/reshaping the
        # array, switching device/dtype/layout or changing camera invalidates it.
        # Retaining source prevents identity/address reuse inside the scope.
        key = (id(view), id(source), source.shape, source.strides,
               source.dtype.str, int(source.__array_interface__['data'][0]),
               str(target_device), torch.float32)
        if self.key == key and self.source is source:
            return self.tensor
        tensor = converter(source, device)
        self.key, self.source, self.tensor = key, source, tensor
        return tensor


def lidar_depth_tensor(view, source, device, converter):
    """Use the exact established converter outside an opted-in tracking call."""
    cache = _ACTIVE.get()
    if cache is None:
        return converter(source, device)
    return cache.convert(view, source, device, converter)


def tracking_depth_scope(function):
    """Optional scope for FrontEnd.tracking, released even on early failure."""
    @wraps(function)
    def wrapped(owner, frame, view, *args, **kwargs):
        if not owner.config.get('Training', {}).get(FLAG, False):
            return function(owner, frame, view, *args, **kwargs)
        cache = _FrameDepthCache(view)
        token = _ACTIVE.set(cache)
        try:
            return function(owner, frame, view, *args, **kwargs)
        finally:
            _ACTIVE.reset(token)
            cache.clear()
    return wrapped
