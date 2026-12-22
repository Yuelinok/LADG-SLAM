"""Visibility row maintenance without repeated device transfers."""


def prune_visibility_masks(visibility, keep_mask, point_count, *, reuse_indices=False):
    """Prune every historical mask, preserving its device and row order.

    Device indices live only for this operation; a subsequent prune must use
    fresh indices. Return the number of cross-device index transfers.
    """
    device_indices = {keep_mask.device: keep_mask}
    transfers = 0
    for frame_idx, mask in list(visibility.items()):
        if mask is None or mask.numel() != point_count:
            visibility.pop(frame_idx, None)
            continue
        if reuse_indices:
            if mask.device not in device_indices:
                device_indices[mask.device] = keep_mask.to(device=mask.device)
                transfers += 1
            local_keep = device_indices[mask.device]
        else:
            local_keep = keep_mask.to(device=mask.device)
            transfers += int(mask.device != keep_mask.device)
        visibility[frame_idx] = mask[local_keep]
    return transfers


def snapshot_window_visibility(visibility, window):
    """Independent CPU payload: never share mutable mask storage with IPC."""
    return {
        int(uid): visibility[uid].detach().to(device="cpu", copy=True)
        for uid in window
        if visibility.get(uid) is not None
    }


class OnDemandVisibility(dict):
    """Only materialized masks live in the dict; discarded rows require a render.

    Consumers must use ensure/render at export boundaries. Training renders its
    selected view independently. No stale tensor is ever exposed by get/items.
    """

    def __init__(self):
        super().__init__()
        self.stale = set()
        self.invalidated = 0
        self.rebuilt = 0

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.stale.discard(key)

    def pop(self, key, *default):
        if key in self:
            self.stale.add(key)
            self.invalidated += 1
        return super().pop(key, *default)

    def clear(self):
        self.stale.update(self.keys())
        self.invalidated += len(self)
        super().clear()

    def invalidate_history(self, protected):
        protected = set(protected)
        for key in list(self):
            if key not in protected:
                self.pop(key)


def invalidate_history_visibility(visibility, protected):
    if isinstance(visibility, OnDemandVisibility):
        visibility.invalidate_history(protected)


def remap_visibility_masks(visibility, keep_mask, child_sources):
    """One gather per mask, one combined index transfer per target device."""
    import torch

    indices = torch.cat((torch.nonzero(keep_mask, as_tuple=False).flatten(),
                         child_sources.to(device=keep_mask.device, dtype=torch.long)))
    device_indices = {indices.device: indices}
    transfers = 0
    for key, mask in list(visibility.items()):
        if mask is None or mask.numel() != keep_mask.numel():
            visibility.pop(key, None)
            continue
        if mask.device not in device_indices:
            device_indices[mask.device] = indices.to(mask.device)
            transfers += 1
        visibility[key] = mask.index_select(0, device_indices[mask.device])
    return transfers
