"""Read-only storage attribution; no tensor copies, syncs or cache flushing."""

import bisect
from collections import defaultdict
import types

import torch


def tensor_inventory(roots):
    """Walk explicit owning roots, including module buffers, Adam and leaf grads.

    Attribute shared storage once to its first owner. Never evaluate properties
    or follow function closures, autograd nodes, process queues or global module state.
    Bound methods retain their owner, so include that owner with cycle guards.
    """
    objects, storages = set(), {}

    def visit(value, path, depth=0):
        if id(value) in objects or depth > 16:
            return
        objects.add(id(value))
        if isinstance(value, torch.Tensor):
            if value.device.type in ("cpu", "cuda") and value.layout == torch.strided:
                storage = value.untyped_storage()
                key = (str(value.device), storage.data_ptr())
                if storage.nbytes() and key not in storages:
                    storages[key] = dict(
                        path=path,
                        device=str(value.device),
                        address=storage.data_ptr(),
                        bytes=storage.nbytes(),
                        shape=list(value.shape),
                        dtype=str(value.dtype),
                        requires_grad=value.requires_grad,
                        grad_fn=type(value.grad_fn).__name__
                        if value.grad_fn is not None
                        else None,
                    )
            if value.is_leaf and value.grad is not None:
                visit(value.grad, path + ".grad", depth + 1)
        elif isinstance(value, dict):
            for key, child in value.items():
                # Optimizer state keys are Parameters: don't stringify tensors.
                label = str(key) if isinstance(key, (str, int)) else type(key).__name__
                visit(child, f"{path}.{label}", depth + 1)
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                visit(child, f"{path}[{index}]", depth + 1)
        elif isinstance(value, types.MethodType):
            visit(value.__self__, path + ".__self__", depth + 1)
        elif hasattr(value, "__dict__") and not isinstance(
            value, (type, types.ModuleType, types.FunctionType, types.MethodType)
        ):
            for name, child in vars(value).items():
                if name not in ("_chunk_cache", "config", "cfg"):
                    visit(child, path + "." + name, depth + 1)

    for name, root in roots.items():
        visit(root, name)
    return list(storages.values())


def summarize_inventory(records):
    totals = defaultdict(int)
    for item in records:
        # Group each camera field across all keyframes, preserving other roots.
        parts = item["path"].split(".")
        group = (
            ".".join([parts[0], *parts[2:]])
            if parts[0] == "views"
            else ".".join(parts[:2])
        )
        totals[group + ":" + item["device"]] += item["bytes"]
    return dict(sorted(totals.items(), key=lambda item: item[1], reverse=True))


def allocator_attribution(records, segments, device_index):
    """Match storage addresses to this process's live allocator blocks.

    Imported IPC/external storage is accessible but may not be charged to this
    allocator. Unmatched allocations may be C++/autograd owned, not leaks.
    """
    blocks = sorted(
        (
            dict(block)
            for segment in segments
            if segment["device"] == device_index
            for block in segment["blocks"]
            if block["state"] == "active_allocated"
        ),
        key=lambda block: block["address"],
    )
    addresses = [block["address"] for block in blocks]
    matched, external = set(), 0
    for item in records:
        if item["device"] != f"cuda:{device_index}":
            continue
        pos = bisect.bisect_right(addresses, item["address"]) - 1
        if pos >= 0 and item["address"] < blocks[pos]["address"] + blocks[pos]["size"]:
            matched.add(pos)
            blocks[pos].setdefault("owners", []).append(item["path"])
        else:
            external += item["bytes"]
    unknown = [block for i, block in enumerate(blocks) if i not in matched]
    sites = defaultdict(int)
    for block in unknown:
        frames = block.get("frames", [])
        # Prefer the nearest project frame over torch's allocation wrappers.
        frame = next(
            (f for f in frames if "/main/" in f.get("filename", "")),
            frames[0] if frames else None,
        )
        site = (
            f"{frame['filename']}:{frame['line']}:{frame['name']}"
            if frame
            else "stack_unavailable"
        )
        sites[site] += block["size"]
    return dict(
        allocator_live_bytes=sum(b["size"] for b in blocks),
        matched_block_bytes=sum(blocks[i]["size"] for i in matched),
        unmatched_block_bytes=sum(b["size"] for b in unknown),
        external_or_ipc_storage_bytes=external,
        unmatched_sites=dict(
            sorted(sites.items(), key=lambda item: item[1], reverse=True)
        ),
        largest_unmatched_blocks=sorted(unknown, key=lambda b: b["size"], reverse=True)[
            :20
        ],
    )
