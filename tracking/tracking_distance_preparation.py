"""Static inputs for the existing per-frame distance gate.

Only a separately certified, owned CPU snapshot may use this cache. Camera
positions and the actual distance comparison are deliberately outside it.
"""
import math
import torch


def materialize_distance_inputs(model, mask, distance, margin, sigma):
    """Use the same operations and row order as TrackingDistanceFilter."""
    rows = mask.nonzero(as_tuple=False).flatten()
    xyz = model.get_xyz.detach()
    centers = xyz.index_select(0, rows.to(xyz.device)).cpu()
    limit = torch.full((len(rows),), distance + margin, dtype=centers.dtype)
    scales = getattr(model, '_scaling', None)
    if sigma and scales is not None:
        sampled = scales.detach().index_select(0, rows.to(scales.device))
        radius = model.scaling_activation(sampled).amax(dim=1).cpu()
        limit += sigma * radius
    return rows, centers, limit


def _token(value):
    if value is None:
        return None
    try:
        return (id(value), value._version, tuple(value.shape), value.dtype, value.device)
    except (AttributeError, RuntimeError):
        return None


def _same_bits(a, b):
    return (a.shape == b.shape and a.dtype == b.dtype
            and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))


class PreparedTrackingDistanceCache:
    def __init__(self):
        self.key = self.mask = self.inputs = None
        self.disabled_epoch = None
        self.queries = self.hits = self.misses = self.bypasses = 0
        self.shadows = self.shadow_failures = self.entry_bytes = 0
        self.invalidations = 0

    def invalidate_snapshot(self):
        """Release old snapshot data, preserving the run-wide audit budget."""
        self.key = self.mask = self.inputs = None
        self.entry_bytes = 0
        self.invalidations += 1

    @torch.no_grad()
    def get(self, model, mask, token, distance, margin, sigma, cfg, certified_epoch):
        self.queries += 1
        xyz = getattr(model, '_xyz', None)
        scales = getattr(model, '_scaling', None)
        supported = (certified_epoch is not None and certified_epoch != self.disabled_epoch
                     and torch.is_tensor(xyz) and xyz.device.type == 'cpu'
                     and xyz.ndim == 2 and xyz.shape[1] == 3
                     and mask.numel() == len(xyz)
                     and xyz.dtype in (torch.float32, torch.float64)
                     and _token(xyz) is not None)
        if sigma and scales is not None:
            supported = (supported and torch.is_tensor(scales)
                         and scales.device.type == 'cpu' and scales.ndim == 2
                         and len(scales) == len(xyz) and _token(scales) is not None
                         and getattr(model, 'scaling_activation', None) is torch.exp)
        if not supported:
            self.bypasses += 1
            return None
        # Upper bound assumes every row is selected, before allocating buffers.
        maximum = float(cfg.get('tracking_distance_prepare_cache_max_mib', 128.0)) * 1024**2
        needed = mask.numel() + len(xyz) * (8 + 4 * xyz.element_size())
        if not math.isfinite(maximum) or not 0 < needed <= maximum:
            self.bypasses += 1
            return None
        key = (certified_epoch, id(model), token, _token(xyz),
               _token(scales) if sigma else None, distance, margin, sigma)
        hit = key == self.key and torch.equal(mask, self.mask)
        if hit:
            initial = max(0, int(cfg.get('tracking_distance_prepare_shadow_initial', 3)))
            every = max(0, int(cfg.get('tracking_distance_prepare_shadow_every', 100)))
            strict = bool(cfg.get('tracking_distance_prepare_verify_each_hit', False))
            if strict or self.shadows < initial or (every and self.queries % every == 0):
                fresh = materialize_distance_inputs(model, mask, distance, margin, sigma)
                self.shadows += 1
                if not all(_same_bits(a, b) for a, b in zip(fresh, self.inputs)):
                    self.shadow_failures += 1
                    self.disabled_epoch = certified_epoch
                    self.key = self.mask = self.inputs = None
                    self.entry_bytes = 0
                    # Return the recomputed original result for this query.
                    return fresh
            self.hits += 1
            return self.inputs
        self.misses += 1
        inputs = materialize_distance_inputs(model, mask, distance, margin, sigma)
        self.mask = mask.clone()
        self.inputs, self.key = inputs, key
        self.entry_bytes = self.mask.numel() * self.mask.element_size() + sum(
            x.numel() * x.element_size() for x in inputs)
        return inputs

    def diagnostics(self):
        return dict(queries=self.queries, hits=self.hits, misses=self.misses,
                    bypasses=self.bypasses, shadows=self.shadows,
                    shadow_failures=self.shadow_failures, entry_bytes=self.entry_bytes,
                    invalidations=self.invalidations)
