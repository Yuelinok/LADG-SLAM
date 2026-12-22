"""Conservative world-distance gate, frozen for one frame's pose optimization."""
import math
import logging
import torch

from tracking.tracking_distance_preparation import PreparedTrackingDistanceCache
from tracking.tracking_distance_threads import requested_threads, distance_cpu_thread_scope


class TrackingDistanceFilter:
    def __init__(self):
        self.key = None
        self.mask = None
        self.stats = None
        self.prepared = PreparedTrackingDistanceCache()

    def invalidate_snapshot(self):
        """Drop frame/static inputs after sync; retain global shadow counters."""
        self.key = self.mask = self.stats = None
        self.prepared.invalidate_snapshot()

    @torch.no_grad()
    def select(self, model, view, mask, token, cfg, *, certified_epoch=None):
        cpu_threads = requested_threads(cfg)
        distance = float(cfg.get('tracking_render_max_distance', 100.0))
        margin = float(cfg.get('tracking_render_distance_margin', 5.0))
        sigma = float(cfg.get('tracking_render_distance_sigma', 3.0))
        if not all(math.isfinite(x) for x in (distance, margin, sigma)) or distance <= 0 or margin < 0 or sigma < 0:
            raise ValueError('Tracking render distance must be positive; margin and sigma must be nonnegative and finite')
        key = (int(view.uid), token, distance, margin, sigma)
        if key == self.key:
            return self.mask, self.stats
        with distance_cpu_thread_scope(model, mask, cpu_threads, certified_epoch):
            mask = mask.detach().to(device='cpu', dtype=torch.bool).reshape(-1)
            prepared = None
            enabled = bool(cfg.get('tracking_distance_prepare_cache', False))
            if enabled:
                failures = self.prepared.shadow_failures
                prepared = self.prepared.get(
                    model, mask, token, distance, margin, sigma, cfg, certified_epoch)
                if self.prepared.shadow_failures != failures:
                    logging.getLogger(__name__).warning(
                        'TrackingDistanceCache shadow mismatch: disabled this snapshot epoch; '
                        'using freshly recomputed original inputs')
            if prepared is None:
                # Preserve the original path and operation order when disabled or
                # when the caller cannot prove ownership/immutability.
                rows = mask.nonzero(as_tuple=False).flatten()
                xyz = model.get_xyz.detach()
                centers = xyz.index_select(0, rows.to(xyz.device)).cpu()
                camera = view.camera_center.detach().cpu().to(centers.dtype)
                limit = torch.full((len(rows),), distance + margin, dtype=centers.dtype)
                scales = getattr(model, '_scaling', None)
                if sigma and scales is not None:
                    sampled = scales.detach().index_select(0, rows.to(scales.device))
                    radius = model.scaling_activation(sampled).amax(dim=1).cpu()
                    limit += sigma * radius
            else:
                rows, centers, limit = prepared
                camera = view.camera_center.detach().cpu().to(centers.dtype)
            lengths = torch.linalg.norm(centers - camera, dim=1)
            # Nonfinite geometry is excluded; full-map tensors are never modified.
            keep = torch.isfinite(lengths) & (lengths <= limit)
            result = torch.zeros_like(mask)
            result[rows[keep]] = True
            self.stats = (len(rows), int(keep.sum()), distance, margin, sigma)
            self.key, self.mask = key, result
            return result, self.stats
