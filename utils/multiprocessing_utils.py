import copy

import torch
import torch.multiprocessing as mp


class FakeQueue:
    def put(self, arg):
        del arg

    def get_nowait(self):
        raise mp.queues.Empty

    def qsize(self):
        return 0

    def empty(self):
        return True


def move_obj_to_device(obj, device, _memo=None):
    if _memo is None:
        _memo = set()

    if obj is None or isinstance(obj, (str, bytes, int, float, bool)):
        return obj

    if isinstance(obj, torch.Tensor):
        return obj.detach().to(device=device).clone()

    obj_id = id(obj)
    if obj_id in _memo:
        return obj
    _memo.add(obj_id)

    if isinstance(obj, torch.nn.Module):
        return obj.to(device)

    if isinstance(obj, dict):
        for key, value in list(obj.items()):
            obj[key] = move_obj_to_device(value, device, _memo)
        return obj

    if isinstance(obj, list):
        for idx, value in enumerate(obj):
            obj[idx] = move_obj_to_device(value, device, _memo)
        return obj

    if isinstance(obj, tuple):
        return tuple(move_obj_to_device(value, device, _memo) for value in obj)

    if isinstance(obj, torch.optim.Optimizer):
        return None

    if hasattr(obj, "__dict__"):
        for attr, value in list(obj.__dict__.items()):
            if attr == "_chunk_cache":
                setattr(obj, attr, None)
                continue
            if attr in ("optimizer", "xyz_optimizer", "dynamic_residual_optimizer"):
                setattr(obj, attr, None)
                continue
            if attr == "cpu_archive":
                # Archived Gaussians must stay on CPU; moving them back to CUDA
                # defeats archiving and can OOM the frontend during sync.
                setattr(obj, attr, move_obj_to_device(value, "cpu", _memo))
                continue
            if hasattr(obj.__class__, attr) and isinstance(
                getattr(obj.__class__, attr), property
            ):
                continue
            setattr(obj, attr, move_obj_to_device(value, device, _memo))
        return obj

    return obj


def clone_obj(obj, device=None):
    cache = getattr(obj, "_chunk_cache", None)
    if cache is not None:
        snapshot = cache.snapshot_cpu()
        return move_obj_to_device(snapshot, device) if device is not None else snapshot
    clone_obj = copy.deepcopy(obj)
    for attr in clone_obj.__dict__.keys():
        # check if its a property
        if hasattr(clone_obj.__class__, attr) and isinstance(
            getattr(clone_obj.__class__, attr), property
        ):
            continue
        if isinstance(getattr(clone_obj, attr), torch.Tensor):
            setattr(clone_obj, attr, getattr(clone_obj, attr).detach().clone())
    if device is not None:
        clone_obj = move_obj_to_device(clone_obj, device)
    return clone_obj


def inference_snapshot_cpu(obj):
    """Independent CPU snapshot without cloning CUDA training/runtime state.

Seed one shared deepcopy memo before traversing bound methods or nested model
metadata. This preserves method ownership and aliases, including dynamic MLPs.
"""
    from main.mapping.gaussian_chunk_cache import _seed_cpu_tensors

    result = copy.copy(obj)
    memo = {id(obj): result}
    excluded = {"optimizer", "xyz_optimizer", "dynamic_residual_optimizer", "_chunk_cache"}
    for name in excluded:
        value = getattr(obj, name, None)
        if value is not None:
            memo[id(value)] = None
        if hasattr(obj, name):
            setattr(result, name, None)
    seen = set()
    for name, value in vars(obj).items():
        if name not in excluded:
            _seed_cpu_tensors(value, memo, seen)
    for name, value in vars(obj).items():
        if name not in excluded:
            setattr(result, name, copy.deepcopy(value, memo))
    return result


@torch.no_grad()
def inference_subset(obj, rows, device):
    """Independent inference model: gather selected rows before any copying.

    Row order is preserved, including snapshot indices supplied by chunk mode.
    Seed the shared deepcopy memo first so aliases and bound activation methods
    cannot pull the full source model into the result. No optimizer/archive is
    copied. Source parameters and gradients are untouched.
    """
    from main.mapping.gaussian_chunk_cache import ROW_ATTRS, _seed_cpu_tensors

    rows = torch.as_tensor(rows, dtype=torch.long).reshape(-1)
    count = len(obj._xyz)
    if len(rows) and (int(rows.min()) < 0 or int(rows.max()) >= count):
        raise IndexError("Inference subset row outside source model")
    result = copy.copy(obj)
    memo = {id(obj): result}
    excluded = {"optimizer", "xyz_optimizer", "dynamic_residual_optimizer",
                "_chunk_cache", "cpu_archive", "_last_dynamic_residual", "ply_input"}
    for name in excluded:
        value = getattr(obj, name, None)
        if value is not None:
            memo[id(value)] = None
    row_devices = {}
    for name in ROW_ATTRS:
        value = getattr(obj, name, None)
        if not torch.is_tensor(value):
            continue
        if value.ndim and len(value) == count:
            if value.device not in row_devices:
                row_devices[value.device] = rows.to(value.device)
            ids = row_devices[value.device]
            # index_select owns its storage even when source/target are CPU.
            memo[id(value)] = value.detach().index_select(0, ids).to(device)
        elif value.numel() == 0:
            memo[id(value)] = value.detach().to(device, copy=True)
        else:
            raise ValueError("Misaligned inference row attribute: " + name)
    seen = set()
    for name, value in vars(obj).items():
        if name not in excluded:
            _seed_cpu_tensors(value, memo, seen)
    for identity, value in list(memo.items()):
        if torch.is_tensor(value) and value.device != torch.device(device):
            moved = value.to(device)
            if isinstance(value, torch.nn.Parameter):
                moved = torch.nn.Parameter(moved, requires_grad=value.requires_grad)
            memo[identity] = moved
    for name, value in vars(obj).items():
        setattr(result, name, None if name in excluded else copy.deepcopy(value, memo))
    if hasattr(result, "clear_cpu_archive"):
        result.clear_cpu_archive()
    if (hasattr(result, "filter_3D") and result.filter_3D.numel() != len(rows)
            and hasattr(result, "reset_3D_filter")):
        result.reset_3D_filter()
    return result
