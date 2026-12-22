"""Bounded, deterministic sampling of the actual tracking render input.

Radius-positive is a raster candidate, not an occlusion/contribution test.
No tensors or render graphs are retained between calls.
"""
import json
import math
import time

import numpy as np
import torch


class TrackingSubsetDiagnostics:
    def __init__(self):
        self.last_frame = None
        self.last_report_frame = None
        self.previous_count = None
        self.previous_ref = None

    @torch.no_grad()
    def observe(self, owner, view, model, package):
        cfg = owner.config.get('Training', {})
        if not cfg.get('use_tracking_subset_diagnostics', False):
            return
        frame = int(view.uid)
        if frame == self.last_frame:
            return  # Only the first render of each input frame, not every iteration.
        if self.last_frame is not None and frame < self.last_frame:
            self.last_report_frame = None
            self.previous_count = None
        self.last_frame = frame
        count = len(model._xyz)
        ref = owner._tracking_keyframe_reference_idx()
        previous = self.previous_count
        interval = max(1, int(cfg.get('tracking_subset_diagnostics_interval', 100)))
        growth = (previous is not None and count - previous >= int(
            cfg.get('tracking_subset_diagnostics_growth_min_points', 100000))
            and count >= max(previous, 1) * float(
                cfg.get('tracking_subset_diagnostics_growth_ratio', 1.5)))
        due = self.last_report_frame is None or frame - self.last_report_frame >= interval
        previous_ref = self.previous_ref
        self.previous_count, self.previous_ref = count, ref
        if not due and not growth:
            return
        self.last_report_frame = frame
        started = time.perf_counter()
        size = min(count, max(1, int(cfg.get('tracking_subset_diagnostics_sample_points', 4096))))
        # CPU linspace does not touch the training random-number generators.
        rows = torch.from_numpy(np.linspace(0, count - 1, size, dtype=np.int64)) if size else torch.empty(0, dtype=torch.long)

        def sample(value):
            if not torch.is_tensor(value) or value.ndim == 0 or len(value) != count:
                return None
            return value.detach().index_select(0, rows.to(value.device)).cpu()

        def quantile(value):
            value = np.asarray(value, dtype=np.float64).reshape(-1)
            value = value[np.isfinite(value)]
            return [round(float(x), 4) for x in np.quantile(value, [.5, .95, 1.])] if len(value) else None

        def fraction(mask):
            return round(float(np.mean(mask)), 5) if len(mask) else None

        chunk = bool(cfg.get('use_gaussian_chunk_cache', False))
        result = dict(frame=frame, phase='first_render', trigger='growth' if growth else 'periodic',
                      mode='chunk' if chunk else ('reference_mask' if owner._use_tracking_visible_gaussian_gpu_subset() else 'full_map'),
                      ref_kf=ref, previous_ref=previous_ref, previous_points=previous,
                      points=count, total_points=len(owner.gaussians._xyz), sample_points=size,
                      quantiles='p50,p95,sample_max', geometry='base_centers', pose_center=view.camera_center.detach().cpu().tolist())
        xyz = sample(model._xyz)
        if xyz is not None and size:
            xyz = xyz.double()
            matrix = view.world_view_transform.detach().cpu().double()
            result['world_to_camera_rotation'] = matrix[:3, :3].T.tolist()
            camera_xyz = (torch.cat((xyz, torch.ones(size, 1)), dim=1) @ matrix)[:, :3].numpy()
            distance = np.linalg.norm(camera_xyz, axis=1)
            z = camera_xyz[:, 2]
            # Center-in-FOV is diagnostic only: splat extent can overlap from outside.
            center_in_fov = ((z > .2) & (np.abs(camera_xyz[:, 0]) <= z * math.tan(float(view.FoVx) / 2))
                             & (np.abs(camera_xyz[:, 1]) <= z * math.tan(float(view.FoVy) / 2)))
            result.update(distance_m=quantile(distance), depth_z_m=quantile(z),
                          distance_gt80_fraction=fraction(distance > 80),
                          distance_gt100_fraction=fraction(distance > 100),
                          behind_near_fraction=fraction(z <= .2),
                          center_in_current_fov_fraction=fraction(center_in_fov),
                          nonfinite_xyz_fraction=fraction(~np.isfinite(camera_xyz).all(axis=1)))
            ids = sample(getattr(model, 'unique_kfIDs', None))
            recent_count = max(1, int(cfg.get('tracking_subset_diagnostics_recent_keyframes', 200)))
            known = sorted({int(k) for k in owner.kf_indices if int(k) <= frame})
            recent = known[-recent_count:]
            old = None
            result.update(age_window_keyframes=recent_count, oldest_recent_kf=recent[0] if recent else None)
            if ids is not None:
                ids = ids.numpy().reshape(-1)
                valid = np.isin(ids, known)
                old = valid & ~np.isin(ids, recent)
                result.update(origin_kf=quantile(ids[valid]), old_origin_fraction=fraction(old),
                              unknown_origin_fraction=fraction(~valid))
            else:
                result['origin_metadata_missing'] = True
            radii = sample(package.get('radii'))
            if radii is not None:
                radii = radii.numpy().reshape(-1)
                active = radii > 0
                result.update(radius_px_positive=quantile(radii[active]),
                              radius_positive_fraction=fraction(active),
                              radius_gt64_fraction=fraction(radii > 64),
                              radius_gt256_fraction=fraction(radii > 256),
                              far100_and_radius_positive_fraction=fraction((distance > 100) & active),
                              old_and_radius_positive_fraction=fraction(old & active) if old is not None else None)
            scales = sample(getattr(model, '_scaling', None))
            if scales is not None:
                # Activate only sampled rows; avoid materializing full-map scales.
                scales = model.scaling_activation(scales).numpy()
                result['base_max_scale_m'] = quantile(scales.max(axis=1))
            opacity = sample(getattr(model, '_opacity', None))
            if opacity is not None:
                result['base_opacity'] = quantile(torch.sigmoid(opacity).numpy())
        result['diagnostic_ms'] = round((time.perf_counter() - started) * 1000, 3)
        from utils.logging_utils import Log
        def finite_json(value):
            if isinstance(value, float) and not math.isfinite(value):
                return None
            if isinstance(value, list):
                return [finite_json(v) for v in value]
            if isinstance(value, dict):
                return {k: finite_json(v) for k, v in value.items()}
            return value

        Log('TrackingSubsetDiag ' + json.dumps(finite_json(result), allow_nan=False), tag='Frontend')
