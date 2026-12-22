"""Use LiDAR submap planes where the Gaussian map has no valid plane."""
import json
import time

import numpy as np

from tracking.tracking_geometry import LocalPlaneSearch


class GaussianLidarPlaneSearch:
    """Fit each target independently and give each current return one residual."""

    def __init__(self, gaussian_points, lidar_points):
        self.gaussian = LocalPlaneSearch(gaussian_points)
        self.lidar = LocalPlaneSearch(lidar_points)
        self.gaussian.track_stage_ids = self.lidar.track_stage_ids = True
        self.last_counts = {}
        self.gaussian_matches = self.lidar_matches = self.iterations = 0

    def query(self, points, **limits):
        ids, normals, residuals = self.gaussian.query(points, **limits)
        unmatched = np.ones(len(points), dtype=bool)
        unmatched[ids] = False
        missing_ids = np.flatnonzero(unmatched)
        raw_ids, raw_normals, raw_residuals = self.lidar.query(points[missing_ids], **limits)
        self.gaussian_matches = len(ids)
        self.lidar_matches = len(raw_ids)
        self.iterations += 1
        self.last_counts = {
            key: len(np.union1d(rows, missing_ids[self.lidar.last_stage_ids[key]]))
            for key, rows in self.gaussian.last_stage_ids.items()
        }
        self.last_counts.update(source=len(points), finite_source=self.gaussian.last_counts["finite_source"])
        if not len(raw_ids):
            return ids, normals, residuals
        merged = np.concatenate((ids, missing_ids[raw_ids]))
        order = np.argsort(merged)
        return merged[order], np.concatenate((normals, raw_normals))[order], np.concatenate((residuals, raw_residuals))[order]


def try_fused_registration(owner, viewpoint, inputs, predicted_translation):
    start = time.perf_counter()
    raw = owner._lio_lidar_local_map_points(inputs["pred_T_w_c"], publish_diagnostics=False)
    raw_ready = raw is not None
    accepted, pose = False, None
    gaussian_matches = lidar_matches = iterations = gaussian_rows = 0
    if raw_ready:
        gaussian = owner._uniform_subsample_np(
            inputs["target_points"], int(owner.config["Training"].get("lio_direct_eskf_max_target_points", 20000))
        )
        search = GaussianLidarPlaneSearch(gaussian, raw)
        accepted, pose = owner._lio_direct_scan_to_map_once(
            viewpoint, inputs, predicted_translation, plane_search_override=search
        )
        gaussian_rows = len(gaussian)
        gaussian_matches, lidar_matches, iterations = search.gaussian_matches, search.lidar_matches, search.iterations
    record = dict(frame=int(viewpoint.uid), accepted=bool(accepted), raw_ready=raw_ready,
                  gaussian_rows=gaussian_rows, lidar_rows=len(raw) if raw_ready else 0,
                  gaussian_matches=gaussian_matches, lidar_matches=lidar_matches,
                  iterations=iterations, runtime_ms=1e3*(time.perf_counter()-start))
    print("GaussianLidarMapFusion " + json.dumps(record, allow_nan=False), flush=True)
    return accepted, pose
