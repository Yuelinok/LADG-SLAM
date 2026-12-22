"""Delayed removal of confidently identified top-edge sky seeds."""

from collections import deque

import numpy as np
import torch

from main.depth.online_sky_cleanup import sky_settings


def _color_signatures(rgb):
    rgb = rgb.astype(np.uint32, copy=False)
    return (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]


class DelayedSkySeedPruner:
    """Track immutable insertion colors only when unique to a source gap."""

    @classmethod
    def from_config(cls, config):
        sky = sky_settings(config)
        delay = sky.get("top_gap_prune_delay_mono_keyframes", 0)
        if type(delay) is not int or delay < 0:
            raise ValueError("top_gap_prune_delay_mono_keyframes must be a nonnegative integer")
        if not delay or not sky.get("enabled", False):
            return None
        training = config.get("Training", {})
        if any(training.get(option, False) for option in (
            "use_gaussian_chunk_cache", "use_gaussian_cpu_archive",
            "use_gaussian_memory_simplification", "use_gaussian_memory_periodic_merge",
        )):
            raise ValueError("Delayed top-gap pruning requires a resident map with unmerged seed colors")
        return cls(delay)

    def __init__(self, delay):
        self.delay = delay
        self.reset()

    def reset(self):
        """Discard source evidence when the backend starts a new map."""
        self._recent_owners = deque()
        self._ready = {}
        self._latest_owner = -1

    def record_owner(self, owner, rows, columns, rgb, raw_sky, measured_hits):
        """Record ownership after successful insertion, with the final sampled coordinates."""
        if owner <= self._latest_owner:
            # A repeated or out-of-order background batch could share a recorded color.
            self._recent_owners.clear()
            self._ready.clear()
            return

        self._latest_owner = owner
        signatures = ()
        if raw_sky.shape[0] >= 6:
            top = rows < 2
            if np.any(top):
                sky_above = raw_sky[2:6].all(axis=0)
                gap = np.zeros(len(rows), dtype=bool)
                y, x = rows[top], columns[top]
                gap[top] = sky_above[x] & ~raw_sky[y, x] & ~measured_hits[y, x]
                if np.any(gap):
                    colors = _color_signatures(rgb[rows, columns])
                    signatures = np.setdiff1d(colors[gap], colors[~gap])
        self._recent_owners.append((owner, signatures))
        if len(self._recent_owners) > self.delay:
            older_owner, older_signatures = self._recent_owners.popleft()
            if len(older_signatures):
                self._ready[older_owner] = older_signatures

    @torch.no_grad()
    def mark(self, model, prune_mask):
        """Add aged, still-static matching rows to the existing prune mask."""
        if not self._ready:
            return 0
        count = prune_mask.numel()
        base_rgb = getattr(model, "_base_rgb", None)
        if not torch.is_tensor(base_rgb) or base_rgb.shape != (count, 3):
            return 0
        metadata = tuple(getattr(model, name, None) for name in (
            "unique_kfIDs", "_monocular_depth_seed", "dygs", "dynamic_obj_ids",
            "surface_merged_once",
        ))
        if any(not torch.is_tensor(field) or field.device.type != "cpu"
               or field.shape != (count,) for field in metadata):
            return 0
        owners, monocular, dynamic, object_ids, merged = (field.numpy() for field in metadata)
        indices = np.flatnonzero((owners >= min(self._ready)) & (owners <= max(self._ready))
                                 & monocular & ~dynamic & (object_ids < 0) & ~merged)
        if not len(indices):
            self._ready.clear()
            return 0
        resident_owners = owners[indices]
        target_owners = np.isin(resident_owners, tuple(self._ready))
        indices, resident_owners = indices[target_owners], resident_owners[target_owners]
        if not len(indices):
            self._ready.clear()
            return 0
        selected = torch.as_tensor(indices, device=base_rgb.device)
        rgb = base_rgb.index_select(0, selected).clamp(0, 1).mul(255).round().to(torch.uint8)
        colors = _color_signatures(rgb.cpu().numpy())
        matched = np.zeros(len(indices), dtype=bool)
        for owner, signatures in self._ready.items():
            owned = resident_owners == owner
            matched[owned] = np.isin(colors[owned], signatures)
        self._ready.clear()
        prune_mask[torch.as_tensor(indices[matched], device=prune_mask.device)] = True
        return int(matched.sum())
