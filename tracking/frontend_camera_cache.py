"""Frontend image residency, independent of map paging and training sampling."""

import copy
import time
from collections import OrderedDict

import torch

from main.runtime.history_payload_store import HistoryPayloadStore, memory_pressure_summary


PAYLOAD_FIELDS = (
    "original_image", "gray_image_uint8", "depth", "grad_mask", "lidar",
    "lidar_depth", "lidar_depth_raw", "lidar_depth_measured", "dynamic_lidar_mask",
    "dynamic_lidar_box_mask", "dynamic_init_image_mask", "dynamic_image_mask",
)


def move_camera_payload(camera, device):
    """Move large tensor attributes only; poses/parameters and NumPy stay put."""
    device = torch.device(device)
    moved = 0
    for name in PAYLOAD_FIELDS:
        value = getattr(camera, name, None)
        if not torch.is_tensor(value) or (
            value.device.type == device.type
            and (device.index is None or value.device.index == device.index)
        ):
            continue
        moved += value.numel() * value.element_size()
        # Synchronous transfers: the caller may immediately use/release data.
        setattr(camera, name, value.detach().to(device))
    return moved


def cpu_camera_snapshot(camera):
    """Freeze a queue message without creating intermediate CUDA clones.

    All tensor storage is copied to CPU before deepcopy, including pose
    parameters. This avoids shared CUDA storage lifetimes across processes.
    """
    memo = {}
    seen = set()

    def seed(value):
        if id(value) in seen:
            return
        seen.add(id(value))
        if torch.is_tensor(value):
            copied = value.detach().to("cpu", copy=True)
            if isinstance(value, torch.nn.Parameter):
                copied = torch.nn.Parameter(copied, requires_grad=value.requires_grad)
            memo[id(value)] = copied
        elif isinstance(value, dict):
            for item in value.values():
                seed(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                seed(item)
        elif hasattr(value, "__dict__"):
            seed(vars(value))

    seed(camera)
    result = copy.deepcopy(camera, memo)
    result._frontend_cpu_snapshot = True
    return result


def restore_backend_camera_message(data, device):
    """Hydrate CPU camera messages once, before either backend uses them."""
    if len(data) < 3 or not getattr(data[2], "_frontend_cpu_snapshot", False):
        return
    camera = data[2]
    # Registered pose/exposure parameters must remain Parameters for BA.
    if isinstance(camera, torch.nn.Module):
        camera.to(device)

    def move(value):
        if torch.is_tensor(value):
            return value.to(device)
        if isinstance(value, dict):
            return {key: move(item) for key, item in value.items()}
        if isinstance(value, list):
            return [move(item) for item in value]
        if isinstance(value, tuple):
            return tuple(move(item) for item in value)
        return value

    for name, value in list(vars(camera).items()):
        if name not in ("_parameters", "_buffers", "_modules"):
            setattr(camera, name, move(value))
    camera.device = device
    camera._frontend_cpu_snapshot = False


class FrontendCameraCache:
    def __init__(self, training):
        self.enabled = bool(training.get("use_frontend_cpu_history_view_cache", False))
        self.capacity = max(0, int(training.get("frontend_gpu_history_view_cache_size", 20)))
        self.log_every = max(1, int(training.get("frontend_history_view_cache_log_every", 100)))
        self.resident = OrderedDict()
        self.calls = 0
        self.h2d_bytes = self.d2h_bytes = 0
        self.host_ms = 0.0
        self.transport_calls = 0
        self.transport_ms = 0.0
        self.payload_store = (HistoryPayloadStore(training, PAYLOAD_FIELDS, "frontend")
                              if training.get("use_history_view_cpu_master", False) else None)

    def _move(self, camera, device):
        if self.payload_store is not None:
            return self.payload_store.move(camera, device)
        return move_camera_payload(camera, device)

    def maintain(self, cameras, protected_ids, device):
        """Call at frame boundaries; protected active views do not consume LRU slots."""
        if not self.enabled:
            return
        started = time.perf_counter()
        protected = {int(uid) for uid in protected_ids if uid is not None}
        for uid in sorted(protected):
            camera = cameras.get(uid)
            if camera is None:
                continue
            self.h2d_bytes += self._move(camera, device)
            self.resident.pop(uid, None)
            self.resident[uid] = camera
        extra = [uid for uid in self.resident if uid not in protected]
        for uid in extra[:max(0, len(extra) - self.capacity)]:
            self.d2h_bytes += self._move(self.resident.pop(uid), "cpu")
        self.calls += 1
        self.host_ms += (time.perf_counter() - started) * 1000.0

    def summary(self, cameras, protected_ids):
        gpu_bytes = cpu_bytes = gpu_views = cpu_views = 0
        for camera in cameras.values():
            gpu = cpu = 0
            for name in PAYLOAD_FIELDS:
                value = getattr(camera, name, None)
                if torch.is_tensor(value):
                    size = value.numel() * value.element_size()
                    if value.is_cuda:
                        gpu += size
                    else:
                        cpu += size
            gpu_views += int(gpu > 0)
            cpu_views += int(cpu > 0)
            gpu_bytes += gpu
            cpu_bytes += cpu
        gib = 1024 ** 3
        return (
            f"FrontendCameraCache protected={len(set(protected_ids))} "
            f"extra_capacity={self.capacity} gpu_views={gpu_views} cpu_views={cpu_views} "
            f"payload_gpu_gb={gpu_bytes/gib:.3f} payload_cpu_gb={cpu_bytes/gib:.3f} "
            f"h2d_gb={self.h2d_bytes/gib:.3f} d2h_gb={self.d2h_bytes/gib:.3f} "
            f"host_ms={self.host_ms:.2f} transport=cpu_snapshot "
            f"transport_calls={self.transport_calls} transport_ms={self.transport_ms:.2f} "
            + (self.payload_store.summary() + " " if self.payload_store is not None else "")
            + memory_pressure_summary()
        )
