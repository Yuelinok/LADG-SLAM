from datetime import datetime, timezone
import glob
import os

import cv2
import numpy as np
import torch
from PIL import Image

try:
    from scipy.spatial import cKDTree
except Exception:
    cKDTree = None

from gaussian_splatting.utils.graphics_utils import focal2fov
from main.mapping.mapping_config import sky_free_space_schedule
from main.depth.monocular_static_depth import dense_depth_enabled
from main.dynamic.dynamic_tracking import (
    ego_options, register_static_scans, static_scan_points,
)
from main.dynamic.dynamic_dataset_association import (
    canonical_candidates, global_assignment, initialise_motion, predict_track,
    transport_track, update_measurement,
)
from utils.logging_utils import Log


def _densify_lidar_depth(sparse_depth, method="inpaint"):
    """
    Convert sparse lidar depth map to dense by filling holes, respecting lidar FOV limits.
    
    Due to lidar's limited vertical FOV (typically ±15°), certain image regions may never
    receive valid lidar data. This function only densifies regions where lidar has coverage,
    avoiding waste computation and preserving true sensor geometry.
    
    Args:
        sparse_depth: (H, W) array with 0 for invalid, >0 for valid depth
        method: "inpaint" (OpenCV inpainting), "blur" (Gaussian blur + dilation), or "none"
    
    Returns:
        dense_depth: (H, W) array with filled depth values (only in coverage regions)
    """
    if sparse_depth is None or method == "none":
        return sparse_depth
    
    dense = sparse_depth.copy()
    
    # Compute coverage mask: regions where lidar has ANY valid data
    # This respects the vertical FOV limitation of the lidar
    valid_mask = (dense > 0).astype(np.uint8)
    if np.sum(valid_mask) == 0:  # All invalid
        return sparse_depth
    
    # Identify lidar coverage region by finding continuous rows with valid data
    # For each row, check if it has any valid lidar projection
    coverage_by_row = np.any(valid_mask > 0, axis=1)
    
    # Find min and max rows with valid data
    valid_rows = np.where(coverage_by_row)[0]
    if len(valid_rows) == 0:
        return sparse_depth
    
    min_row = valid_rows[0]+30 # 注意 YYL
    max_row = valid_rows[-1]
    
    # print(f"Lidar coverage rows: {min_row} to {max_row} (total {max_row - min_row + 1} rows)")
    
    # Create coverage mask: only between min_row and max_row (where lidar actually covers)
    coverage_mask = np.zeros_like(valid_mask)
    coverage_mask[min_row:max_row + 1, :] = 1
    
    # Slight dilation to smooth boundaries and include edge effects
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    coverage_mask = cv2.dilate(coverage_mask.astype(np.uint8), kernel, iterations=1)
    
    if method == "inpaint":
        inpaint_mask = (dense == 0).astype(np.uint8)
        
        try:
            # Telea's algorithm is faster; use it for real-time
            dense_float = dense.astype(np.float32)
            dense_filled = cv2.inpaint(dense_float, inpaint_mask, 3, cv2.INPAINT_TELEA)
            
            # Only apply densification within coverage_mask region
            # Outside coverage_mask, keep original sparse values (0)
            dense = np.where(coverage_mask > 0, np.maximum(dense, dense_filled), dense)
        except Exception:
            # Fallback: just return sparse if inpaint fails
            return sparse_depth
    
    elif method == "blur":
        # Gaussian blur + dilation approach, only in coverage region
        # Dilate valid region within coverage area
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask_dilated = cv2.dilate(valid_mask, kernel, iterations=2)
        
        # Gaussian blur to smooth
        dense_blurred = cv2.GaussianBlur(dense, (5, 5), 1.0)
        
        # Fill invalid regions with blurred values, but only in coverage_mask region
        dense = np.where(
            coverage_mask > 0,
            np.where(mask_dilated > 0, dense_blurred, dense),
            dense
        )
    
    return dense


def _read_index(directory, filename):
    """Read one timestamp/relative path per raw KITTI frame, including single-frame inputs."""
    path = os.path.join(directory, filename)
    rows = np.loadtxt(path, dtype=str, ndmin=2, usecols=(0, 1))
    if not len(rows):
        raise ValueError(f"Empty KITTI sensor index: {path}")
    return rows


def _camera_frames(image_dir, images):
    """Keep the legacy associations for KITTI drives with TUM-format sidecars."""
    pose_path = next(
        (os.path.join(image_dir, name) for name in ("groundtruth.txt", "pose.txt")
         if os.path.isfile(os.path.join(image_dir, name))),
        None,
    )
    poses = depths = None
    if pose_path:
        from trimesh.transformations import quaternion_matrix

        poses = np.loadtxt(pose_path, dtype=np.float64, skiprows=1, ndmin=2)
        if not len(poses):
            raise ValueError(f"No poses in camera pose index: {pose_path}")
        if os.path.isfile(os.path.join(image_dir, "depth.txt")):
            depths = _read_index(image_dir, "depth.txt")
            depth_times = depths[:, 0].astype(np.float64)

    previous = None
    for timestamp, filename in images:
        timestamp = float(timestamp)
        if previous is not None and timestamp - previous <= 1.0 / 32:
            continue
        pose = np.eye(4)
        depth_path = None
        if poses is not None:
            nearest = poses[np.argmin(np.abs(poses[:, 0] - timestamp))]
            if abs(nearest[0] - timestamp) >= 0.08:
                continue
            if depths is not None:
                depth_idx = np.argmin(np.abs(depth_times - timestamp))
                if abs(depth_times[depth_idx] - timestamp) >= 0.08:
                    continue
                depth_path = os.path.join(image_dir, depths[depth_idx, 1])
            camera_to_world = quaternion_matrix(np.roll(nearest[4:], 1))
            camera_to_world[:3, 3] = nearest[1:4]
            pose = np.linalg.inv(camera_to_world)
        previous = timestamp
        yield os.path.join(image_dir, filename), depth_path, pose


class KITTIDataset(torch.utils.data.Dataset):
    """Synchronized KITTI left camera, Velodyne and OXTS inputs."""

    def __init__(self, args, path, config):
        self.args = args
        self.path = path
        self.config = config
        self.device = "cuda:0"
        self.dtype = torch.float32
        dataset_cfg = config["Dataset"]
        if dataset_cfg.get("use_oxts_pose"):
            raise ValueError("KITTI uses OXTS for raw IMU only, not absolute poses")
        self.lidar_depth_densify_method = dataset_cfg.get(
            "lidar_depth_densify_method", "inpaint"
        )
        self.retain_sky_lidar_measurements = (
            dense_depth_enabled(config) or any(sky_free_space_schedule(config))
        )
        self.lidar_depth_max = dataset_cfg.get("lidar_depth_max")
        self._configure_camera(dataset_cfg["Calibration"])
        self._configure_dynamic_masks(dataset_cfg)
        self._load_sequence(dataset_cfg)

    def _configure_dynamic_masks(self, dataset_cfg):
        self.use_motionbev_dynamic_mask = dataset_cfg.get(
            "use_motionbev_dynamic_mask", False
        )
        self.motionbev_prediction_path = dataset_cfg.get(
            "motionbev_prediction_path", None
        )
        self.motionbev_sequence = dataset_cfg.get("motionbev_sequence", None)
        self.dynamic_label_threshold = dataset_cfg.get("dynamic_label_threshold", 250)
        self.dynamic_cluster_mode = str(
            dataset_cfg.get("dynamic_cluster_mode", "bev")
        ).lower()
        self.dynamic_box_min_points = int(dataset_cfg.get("dynamic_box_min_points", 3))
        self.dynamic_box_min_track_hits = int(
            dataset_cfg.get("dynamic_box_min_track_hits", 2)
        )
        self.dynamic_first_scan_min_points = int(dataset_cfg.get("dynamic_first_scan_min_points", 0))
        self.dynamic_box_max_misses = int(dataset_cfg.get("dynamic_box_max_misses", 1))
        self.dynamic_bev_cluster_eps = float(
            dataset_cfg.get("dynamic_bev_cluster_eps", 1.2)
        )
        self.dynamic_bev_cluster_min_points = int(
            dataset_cfg.get("dynamic_bev_cluster_min_points", 6)
        )
        self.dynamic_track_max_bev_distance = float(
            dataset_cfg.get("dynamic_track_max_bev_distance", 2.0)
        )
        self.dynamic_3d_cluster_eps = float(dataset_cfg.get("dynamic_3d_cluster_eps", 1.4))
        self.dynamic_3d_cluster_min_points = int(
            dataset_cfg.get("dynamic_3d_cluster_min_points", 6)
        )
        self.dynamic_track_max_3d_distance = float(
            dataset_cfg.get("dynamic_track_max_3d_distance", 2.2)
        )
        self.dynamic_track_bbox_smooth_alpha = float(
            dataset_cfg.get("dynamic_track_bbox_smooth_alpha", 0.65)
        )
        self.dynamic_image_mask_dilate = int(
            dataset_cfg.get(
                "dynamic_image_mask_dilate", dataset_cfg.get("dynamic_box_dilate", 0)
            )
        )
        self.dynamic_box3d_margin = self._as_float3(
            dataset_cfg.get("dynamic_box3d_margin", [0.3, 0.3, 0.2]),
            [0.3, 0.3, 0.2],
        )
        self.dynamic_box3d_min_size = self._as_float3(
            dataset_cfg.get("dynamic_box3d_min_size", [0.8, 0.6, 0.6]),
            [0.8, 0.6, 0.6],
        )
        self._dynamic_tracks = []
        self._dynamic_next_track_id = 1
        self._dynamic_last_frame = None
        self.dynamic_track_ego_options = ego_options(dataset_cfg)
        self.dynamic_track_ego_diagnostics = {}
        self._dynamic_previous_static_scan = None
        self._dynamic_last_ego_delta = None
        self._dynamic_last_ego_gap = None
        self._dynamic_last_boxes = []
        self._dynamic_last_ego_warning = None
        self._lidar_cache = {}
        self._motionbev_label_path_cache = {}
        self._lidar_dynamic_labels_cache = {}
        self._dynamic_candidates_cache = {}
        self._dynamic_boxes_cache = {}
        self._dynamic_candidate_boxes_cache = {}
        self._dynamic_image_mask_cache = {}
        self._dynamic_lidar_mask_cache = {}

    def _configure_camera(self, calibration):
        self.fx = calibration["fx"]
        self.fy = calibration["fy"]
        self.cx = calibration["cx"]
        self.cy = calibration["cy"]
        self.width = calibration["width"]
        self.height = calibration["height"]
        self.fovx = focal2fov(self.fx, self.width)
        self.fovy = focal2fov(self.fy, self.height)
        self.K = np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]]
        )
        # distortion parameters
        self.distorted = calibration["distorted"]
        self.dist_coeffs = np.array(
            [
                calibration["k1"],
                calibration["k2"],
                calibration["p1"],
                calibration["p2"],
                calibration["k3"],
            ]
        )
        self.map1x, self.map1y = cv2.initUndistortRectifyMap(
            self.K,
            self.dist_coeffs,
            np.eye(3),
            self.K,
            (self.width, self.height),
            cv2.CV_32FC1,
        )
        self.depth_scale = calibration.get("depth_scale")
        # Default scene scale
        nerf_normalization_radius = 5
        self.scene_info = {
            "nerf_normalization": {
                "radius": nerf_normalization_radius,
                "translation": np.zeros(3),
            },
        }

    def _load_sequence(self, dataset):
        image_dir = dataset["dataset_path"]
        lidar_dir = dataset["dataset_path_lidar"]
        images = _read_index(image_dir, "rgb.txt")
        # Keep the original full timestamp index for LiDAR matching. OXTS
        # timestamps replace it below only if they cover every selected frame.
        self.image_timestamps = images[:, 0].astype(np.float64).tolist()
        self.color_paths, self.depth_paths, self.poses = [], [], []
        for color_path, depth_path, pose in _camera_frames(image_dir, images):
            self.color_paths.append(color_path)
            self.depth_paths.append(depth_path)
            self.poses.append(pose)
        self.num_imgs = len(self.color_paths)
        if not self.num_imgs:
            raise ValueError(f"No matching KITTI camera frames in {image_dir}")

        self.lidar_paths = [None] * self.num_imgs
        lidar_data = _read_index(lidar_dir, "lidar.txt")
        self.lidar_time_offset = float(dataset.get("lidar_time_offset", 0.0))
        self.lidar_match_mode = dataset.get("lidar_match_mode", "time")
        if self.lidar_match_mode == "index":
            self._match_lidar_paths_by_index(lidar_data, lidar_dir)
        else:
            for i, timestamp in enumerate(self.image_timestamps[:self.num_imgs]):
                self.lidar_paths[i] = self._match_lidar_path(timestamp, lidar_data, lidar_dir)
        self.lidar_extrinsic, self.lidar_projection = self._load_kitti_lidar_calibration(lidar_dir)
        self._check_kitti_camera_calibration()

        self.oxts_path = dataset.get("oxts_path")
        self.oxts_packets = []
        self.oxts_timestamps = None
        self.oxts_timestamps_abs = None
        self.oxts_cam_from_imu = None
        self.oxts_cam_from_imu_calibrated = False

        if self.oxts_path:
            self._load_oxts_raw_imu(self.oxts_path, len(self.color_paths))
            if (
                self.oxts_timestamps_abs is not None
                and len(self.oxts_timestamps_abs) >= len(self.color_paths)
            ):
                self.image_timestamps = self.oxts_timestamps_abs[: len(self.color_paths)].tolist()

        if dataset.get("use_input_byte_cache", False):
            from itertools import chain
            from main.runtime.input_byte_cache import build
            self._input_byte_cache = build(
                chain(self.color_paths, self.lidar_paths), dataset
            )

    def __len__(self):
        return self.num_imgs

    def __getitem__(self, idx):
        color_path = self.color_paths[idx]
        pose = self.poses[idx]

        # 安全读取彩色图像，若无法打开则抛出友好错误
        byte_cache = getattr(self, "_input_byte_cache", None)
        payload = byte_cache.get(color_path) if byte_cache is not None else None
        if payload is None and not os.path.isfile(color_path):
            raise FileNotFoundError(f"color image not found: {color_path}")
        try:
            if payload is None:
                with Image.open(color_path) as img:
                    image = np.array(img)
            else:
                from io import BytesIO
                with Image.open(BytesIO(payload)) as img:
                    image = np.array(img)
        except Exception as e:
            raise RuntimeError(f"failed to open color image {color_path}: {e}")

        if self.distorted:
            image = cv2.remap(image, self.map1x, self.map1y, cv2.INTER_LINEAR)

        depth = None
        depth_path = self.depth_paths[idx]
        if self.depth_scale is not None and depth_path and os.path.isfile(depth_path):
            try:
                with Image.open(depth_path) as depth_img:
                    depth = np.array(depth_img) / self.depth_scale
            except (OSError, ValueError):
                depth = None

        image = (
            torch.from_numpy(image / 255.0)
            .clamp(0.0, 1.0)
            .permute(2, 0, 1)
            .to(device=self.device, dtype=self.dtype)
        )
        pose = torch.from_numpy(pose).to(device=self.device)
        return image, depth, pose

    @staticmethod
    def _as_float3(value, default):
        try:
            arr = np.asarray(value, dtype=np.float32).reshape(-1)
            if arr.size >= 3:
                return arr[:3]
        except Exception:
            pass
        return np.asarray(default, dtype=np.float32)

    @staticmethod
    def _dbscan(points, eps, min_points):
        points = np.asarray(points, dtype=np.float32)
        n_points = points.shape[0]
        labels = -np.ones(n_points, dtype=np.int32)
        if n_points == 0:
            return labels

        if cKDTree is None:
            visited = np.zeros(n_points, dtype=bool)
            cluster_id = 0
            eps2 = float(eps) * float(eps)

            for start_idx in range(n_points):
                if visited[start_idx]:
                    continue
                visited[start_idx] = True
                distances = np.sum((points - points[start_idx]) ** 2, axis=1)
                neighbors = np.flatnonzero(distances <= eps2)
                if neighbors.size < min_points:
                    continue

                labels[start_idx] = cluster_id
                seeds = list(neighbors.tolist())
                seed_pos = 0
                while seed_pos < len(seeds):
                    point_idx = seeds[seed_pos]
                    if not visited[point_idx]:
                        visited[point_idx] = True
                        distances = np.sum((points - points[point_idx]) ** 2, axis=1)
                        next_neighbors = np.flatnonzero(distances <= eps2)
                        if next_neighbors.size >= min_points:
                            for neighbor_idx in next_neighbors.tolist():
                                if neighbor_idx not in seeds:
                                    seeds.append(neighbor_idx)
                    if labels[point_idx] < 0:
                        labels[point_idx] = cluster_id
                    seed_pos += 1

                cluster_id += 1
            return labels

        radius = float(eps)
        tree = cKDTree(points)
        core_mask = tree.query_ball_point(points, r=radius, return_length=True) >= int(min_points)
        active_ids = np.arange(n_points, dtype=np.intp)
        remaining = n_points
        cluster_id = 0

        for start_idx in np.flatnonzero(core_mask):
            if labels[start_idx] >= 0:
                continue
            seeds = [int(start_idx)]
            labels[start_idx] = cluster_id
            remaining -= 1
            seed_pos = 0

            while seed_pos < len(seeds) and remaining:
                # A labeled point can no longer expand the current search:
                # every labeled core has already been queued in its cluster.
                if remaining * 2 < len(active_ids):
                    active_ids = np.flatnonzero(labels < 0)
                    tree = cKDTree(points[active_ids])
                local = tree.query_ball_point(points[seeds[seed_pos]], r=radius, return_sorted=True)
                neighbors = active_ids[np.asarray(local, dtype=np.intp)]
                unseen = neighbors[labels[neighbors] < 0]
                labels[unseen] = cluster_id
                remaining -= unseen.size
                seeds.extend(unseen[core_mask[unseen]].tolist())
                seed_pos += 1

            cluster_id += 1

        return labels

    @staticmethod
    def _box_corners(box_min, box_max):
        x0, y0, z0 = box_min
        x1, y1, z1 = box_max
        return np.asarray(
            [
                [x0, y0, z0],
                [x1, y0, z0],
                [x1, y1, z0],
                [x0, y1, z0],
                [x0, y0, z1],
                [x1, y0, z1],
                [x1, y1, z1],
                [x0, y1, z1],
            ],
            dtype=np.float32,
        )

    def _dynamic_track_distance(self, track, candidate):
        predicted = track.get("predicted_center", track["center"])
        if self.dynamic_cluster_mode == "3d":
            return np.linalg.norm(predicted - candidate["center"])
        return np.linalg.norm(predicted[:2] - candidate["center"][:2])

    def _dynamic_track_threshold(self):
        if self.dynamic_cluster_mode == "3d":
            return self.dynamic_track_max_3d_distance
        return self.dynamic_track_max_bev_distance

    def _reset_dynamic_tracks(self):
        self._dynamic_tracks = []
        self._dynamic_last_frame = None
        self._dynamic_previous_static_scan = None
        self._dynamic_last_ego_delta = None
        self._dynamic_last_ego_gap = None
        self._dynamic_last_boxes = []

    def _dynamic_compensate_ego(self, idx, frame_gap):
        """Bring every surviving track into this scan's LiDAR coordinate system."""
        options = self.dynamic_track_ego_options
        if not options["enabled"]:
            self.dynamic_track_ego_diagnostics = dict(
                frame=idx, previous_frame=self._dynamic_last_frame,
                accepted=False, reason="disabled", fallback="local_coordinates")
            return

        current, reason = static_scan_points(
            self.read_lidar(idx), self.read_lidar_dynamic_mask(idx), options)
        diagnostics = dict(accepted=False, reason="no_history")
        if self._dynamic_tracks:
            initial = None
            if self._dynamic_last_ego_delta is not None and self._dynamic_last_ego_gap == frame_gap:
                initial = self._dynamic_last_ego_delta
            transform, diagnostics = register_static_scans(
                self._dynamic_previous_static_scan, current, options,
                initial=initial, frame_gap=frame_gap)
            if current is None:
                diagnostics["reason"] = reason
            if transform is None:
                # Identity would silently compare boxes in different sensor frames.
                # Start fresh IDs instead; candidates can confirm a new track later.
                diagnostics["fallback"] = "reset_tracks"
                self._dynamic_tracks = []
                self._dynamic_last_ego_delta = None
                self._dynamic_last_ego_gap = None
                last_warning = self._dynamic_last_ego_warning
                if (last_warning is None or last_warning[0] != diagnostics["reason"]
                        or idx - last_warning[1] >= 30):
                    Log("Dynamic tracking ego compensation rejected: "
                        f"frame={idx}, previous={self._dynamic_last_frame}, "
                        f"reason={diagnostics['reason']}; resetting tracks", tag="Dataset")
                    self._dynamic_last_ego_warning = (diagnostics["reason"], idx)
            else:
                for track in self._dynamic_tracks:
                    transport_track(track, transform, self._box_corners)
                self._dynamic_last_ego_delta = transform
                self._dynamic_last_ego_gap = frame_gap
        elif current is None:
            diagnostics["reason"] = reason
        if not self._dynamic_tracks:
            self._dynamic_last_ego_delta = None
            self._dynamic_last_ego_gap = None
        self._dynamic_previous_static_scan = current
        diagnostics.update(frame=idx, previous_frame=self._dynamic_last_frame)
        self.dynamic_track_ego_diagnostics = diagnostics

    def _expand_dynamic_box(self, cluster_points):
        box_min = cluster_points.min(axis=0).astype(np.float32) - self.dynamic_box3d_margin
        box_max = cluster_points.max(axis=0).astype(np.float32) + self.dynamic_box3d_margin
        center = 0.5 * (box_min + box_max)
        size = np.maximum(box_max - box_min, self.dynamic_box3d_min_size)
        box_min = center - 0.5 * size
        box_max = center + 0.5 * size
        return box_min.astype(np.float32), box_max.astype(np.float32)

    def _dynamic_candidates(self, idx):
        if idx in self._dynamic_candidates_cache:
            return self._dynamic_candidates_cache[idx]
        dynamic_mask = self.read_lidar_dynamic_mask(idx)
        points = self.read_lidar(idx)
        if dynamic_mask is None or points is None or points.ndim != 2:
            self._dynamic_candidates_cache[idx] = []
            return self._dynamic_candidates_cache[idx]
        if dynamic_mask.shape[0] != points.shape[0]:
            self._dynamic_candidates_cache[idx] = []
            return self._dynamic_candidates_cache[idx]

        dynamic_indices = np.flatnonzero(dynamic_mask)
        if dynamic_indices.size < self.dynamic_box_min_points:
            self._dynamic_candidates_cache[idx] = []
            return self._dynamic_candidates_cache[idx]

        points_xyz = np.asarray(points[:, :3], dtype=np.float32)
        dynamic_points = points_xyz[dynamic_indices]
        if self.dynamic_cluster_mode == "3d":
            cluster_points = dynamic_points
            eps = self.dynamic_3d_cluster_eps
            min_points = self.dynamic_3d_cluster_min_points
        else:
            cluster_points = dynamic_points[:, :2]
            eps = self.dynamic_bev_cluster_eps
            min_points = self.dynamic_bev_cluster_min_points

        labels = self._dbscan(cluster_points, eps, min_points)
        candidates = []
        for label in sorted(np.unique(labels)):
            if label < 0:
                continue
            local_indices = np.flatnonzero(labels == label)
            if local_indices.size < self.dynamic_box_min_points:
                continue
            point_indices = dynamic_indices[local_indices]
            points_in_cluster = points_xyz[point_indices]
            box_min, box_max = self._expand_dynamic_box(points_in_cluster)
            center = 0.5 * (box_min + box_max)
            candidates.append(
                {
                    "center": center.astype(np.float32),
                    "box_min": box_min,
                    "box_max": box_max,
                    "point_indices": point_indices,
                    "point_count": int(point_indices.size),
                }
            )
        self._dynamic_candidates_cache[idx] = candidates
        return self._dynamic_candidates_cache[idx]

    def _update_dynamic_tracks(self, idx, candidates):
        if idx == self._dynamic_last_frame:
            return self._dynamic_last_boxes
        if self._dynamic_last_frame is not None and idx < self._dynamic_last_frame:
            self._reset_dynamic_tracks()
            # An uncached rewind starts a new tracking epoch. Future snapshots
            # from the previous epoch must not bypass its state updates.
            for cache in (self._dynamic_boxes_cache, self._dynamic_image_mask_cache,
                          self._dynamic_lidar_mask_cache):
                for frame in list(cache):
                    if frame >= idx:
                        del cache[frame]

        frame_gap = 1 if self._dynamic_last_frame is None else idx - self._dynamic_last_frame
        if frame_gap > 1:
            for track in self._dynamic_tracks:
                track["consecutive_hits"] = 0
                track["misses"] += frame_gap - 1
            self._dynamic_tracks = [track for track in self._dynamic_tracks
                                    if track["misses"] <= self.dynamic_box_max_misses]
        self._dynamic_compensate_ego(idx, frame_gap)

        threshold = self._dynamic_track_threshold()
        alpha = np.clip(self.dynamic_track_bbox_smooth_alpha, 0.0, 0.98)
        # DBSCAN label order must not decide identities or birth IDs. Motion
        # uses exact measurements in the current LiDAR frame, independently
        # of display box smoothing.
        candidates = canonical_candidates(candidates)
        self._dynamic_tracks.sort(key=lambda track: track["id"])
        for track in self._dynamic_tracks:
            track["_matched"] = False
            predict_track(self, track, self._dynamic_last_frame, idx)
        assignments = global_assignment(
            self._dynamic_tracks, candidates, threshold,
            use_3d=self.dynamic_cluster_mode == "3d")
        candidate_to_track = {column: row for row, column in assignments}

        for candidate_idx, candidate in enumerate(candidates):
            best_track_idx = candidate_to_track.get(candidate_idx)
            if best_track_idx is None:
                self._dynamic_tracks.append(
                    {
                        "id": self._dynamic_next_track_id,
                        "center": candidate["center"],
                        "box_min": candidate["box_min"],
                        "box_max": candidate["box_max"],
                        "hits": 1,
                        "consecutive_hits": 1,
                        "misses": 0,
                        "point_indices": candidate["point_indices"],
                        "point_count": candidate["point_count"],
                        "_matched": True,
                    }
                )
                initialise_motion(self._dynamic_tracks[-1], idx)
                self._dynamic_next_track_id += 1
                continue

            track = self._dynamic_tracks[best_track_idx]
            update_measurement(self, track, candidate, idx, alpha)
            track["hits"] += 1
            track["consecutive_hits"] = (
                track["consecutive_hits"] + 1 if track["misses"] == 0 and frame_gap == 1 else 1)
            track["misses"] = 0
            track["point_indices"] = candidate["point_indices"]
            track["point_count"] = candidate["point_count"]
            track["_matched"] = True

        for track in self._dynamic_tracks:
            if not track.pop("_matched", False):
                track["misses"] += 1
                track["consecutive_hits"] = 0

        self._dynamic_tracks = [
            track
            for track in self._dynamic_tracks
            if track["misses"] <= self.dynamic_box_max_misses
        ]
        self._dynamic_last_frame = idx

        boxes = []
        for track in self._dynamic_tracks:
            if track["misses"] != 0:
                continue
            if track["consecutive_hits"] < self.dynamic_box_min_track_hits:
                # At the first scan there is no temporal evidence yet. Allow
                # only well-supported measured clusters to seed the map.
                seed_points = self.dynamic_first_scan_min_points
                if idx != 0 or seed_points <= 0 or track["point_count"] < seed_points:
                    continue
            boxes.append(
                {
                    "id": track["id"],
                    "center": track["center"].copy(),
                    "box_min": track["box_min"].copy(),
                    "box_max": track["box_max"].copy(),
                    "corners": self._box_corners(track["box_min"], track["box_max"]),
                    "point_indices": track["point_indices"].copy(),
                    "point_count": track["point_count"],
                    "consecutive_hits": track["consecutive_hits"],
                }
            )
        self._dynamic_last_boxes = boxes
        return boxes

    def read_dynamic_boxes3d(self, idx):
        if not self.use_motionbev_dynamic_mask:
            return []
        if idx in self._dynamic_boxes_cache:
            return self._dynamic_boxes_cache[idx]

        candidates = self._dynamic_candidates(idx)
        boxes = self._update_dynamic_tracks(idx, candidates)
        self._dynamic_boxes_cache[idx] = boxes
        return boxes

    def read_dynamic_candidate_boxes3d(self, idx):
        if not self.use_motionbev_dynamic_mask:
            return []
        if idx in self._dynamic_candidate_boxes_cache:
            return self._dynamic_candidate_boxes_cache[idx]

        boxes = []
        for candidate in self._dynamic_candidates(idx):
            boxes.append(
                {
                    "id": -1,
                    "center": candidate["center"].copy(),
                    "box_min": candidate["box_min"].copy(),
                    "box_max": candidate["box_max"].copy(),
                    "corners": self._box_corners(
                        candidate["box_min"], candidate["box_max"]
                    ),
                    "point_indices": candidate["point_indices"].copy(),
                    "point_count": candidate["point_count"],
                }
            )
        self._dynamic_candidate_boxes_cache[idx] = boxes
        return self._dynamic_candidate_boxes_cache[idx]

    def _project_lidar_xyz_to_image(self, points_xyz):
        if not hasattr(self, "lidar_extrinsic") or self.lidar_extrinsic is None:
            return None
        if not hasattr(self, "lidar_projection") or self.lidar_projection is None:
            return None
        points_xyz = np.asarray(points_xyz, dtype=np.float32)
        if points_xyz.size == 0:
            return None

        points_h = np.concatenate(
            [points_xyz, np.ones((points_xyz.shape[0], 1), dtype=np.float32)], axis=1
        )
        cam_points = (self.lidar_extrinsic @ points_h.T).T
        cam_points_h = np.concatenate(
            [cam_points[:, :3], np.ones((cam_points.shape[0], 1), dtype=np.float32)],
            axis=1,
        )
        pts_img = (self.lidar_projection[:3, :4] @ cam_points_h.T).T
        z = pts_img[:, 2]
        valid = z > 0.1
        u = np.zeros_like(z, dtype=np.float32)
        v = np.zeros_like(z, dtype=np.float32)
        valid_z = np.abs(z) > 1e-6
        u[valid_z] = pts_img[valid_z, 0] / z[valid_z]
        v[valid_z] = pts_img[valid_z, 1] / z[valid_z]
        return u, v, z, valid

    def _lidar_mask_from_boxes(self, idx, boxes):
        points = self.read_lidar(idx)
        if points is None or points.ndim != 2:
            return None
        if not boxes:
            return np.zeros(points.shape[0], dtype=bool)

        points_xyz = np.asarray(points[:, :3], dtype=np.float32)
        mask = np.zeros(points_xyz.shape[0], dtype=bool)
        for box in boxes:
            box_min = box["box_min"]
            box_max = box["box_max"]
            inside = np.all(
                (points_xyz >= box_min[None, :]) & (points_xyz <= box_max[None, :]),
                axis=1,
            )
            mask = np.logical_or(mask, inside)
        return mask

    def read_lidar_box_dynamic_mask(self, idx):
        if idx in self._dynamic_lidar_mask_cache:
            return self._dynamic_lidar_mask_cache[idx]

        mask = self._lidar_mask_from_boxes(idx, self.read_dynamic_boxes3d(idx))
        if mask is None:
            return None
        self._dynamic_lidar_mask_cache[idx] = mask
        return mask

    def _image_mask_from_dynamic_boxes(self, boxes, cam):
        mask = np.zeros((cam.image_height, cam.image_width), dtype=np.uint8)
        for box in boxes:
            projected = self._project_lidar_xyz_to_image(box["corners"])
            if projected is None:
                continue
            u, v, _, valid = projected
            if np.count_nonzero(valid) < 3:
                continue
            u_valid = u[valid]
            v_valid = v[valid]
            if (
                u_valid.max() < 0
                or u_valid.min() >= cam.image_width
                or v_valid.max() < 0
                or v_valid.min() >= cam.image_height
            ):
                continue
            u_valid = np.clip(u_valid, 0, cam.image_width - 1)
            v_valid = np.clip(v_valid, 0, cam.image_height - 1)
            pts_2d = np.stack([u_valid, v_valid], axis=1).astype(np.int32)
            hull = cv2.convexHull(pts_2d)
            cv2.fillConvexPoly(mask, hull, 1)

        if self.dynamic_image_mask_dilate > 0 and mask.any():
            radius = self.dynamic_image_mask_dilate
            kernel_size = 2 * radius + 1
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
            )
            mask = cv2.dilate(mask, kernel, iterations=1)

        mask = mask.astype(bool)
        return mask

    def read_dynamic_image_mask(self, idx, cam):
        if idx in self._dynamic_image_mask_cache:
            return self._dynamic_image_mask_cache[idx]

        mask = self._image_mask_from_dynamic_boxes(self.read_dynamic_boxes3d(idx), cam)
        self._dynamic_image_mask_cache[idx] = mask
        return mask

    def read_dynamic_init_image_mask(self, idx, cam):
        return self._image_mask_from_dynamic_boxes(
            self.read_dynamic_candidate_boxes3d(idx), cam
        )

    def read_lidar_init_dynamic_mask(self, idx):
        return self._lidar_mask_from_boxes(idx, self.read_dynamic_candidate_boxes3d(idx))

    def read_lidar(self, idx):
        """Return lidar points for index `idx` if available.

        Expects `self.lidar_paths` to be a list of file paths or None.
        KITTI velodyne `.bin` files are expected as float32 x,y,z,intensity.
        """
        if idx in self._lidar_cache:
            return self._lidar_cache[idx]
        if not hasattr(self, "lidar_paths"):
            self._lidar_cache[idx] = None
            return self._lidar_cache[idx]
        if idx < 0 or idx >= len(self.lidar_paths):
            self._lidar_cache[idx] = None
            return self._lidar_cache[idx]
        lp = self.lidar_paths[idx]
        if lp is None:
            self._lidar_cache[idx] = None
            return self._lidar_cache[idx]
        byte_cache = getattr(self, "_input_byte_cache", None)
        payload = byte_cache.get(lp) if byte_cache is not None else None
        if payload is None and not os.path.isfile(lp):
            self._lidar_cache[idx] = None
            return self._lidar_cache[idx]
        try:
            if payload is None:
                points = np.fromfile(lp, dtype=np.float32)
            else:
                # fromfile ignores an incomplete trailing float. Keep that
                # behavior, and own writable storage like the original array.
                points = np.frombuffer(payload, dtype=np.float32,
                                       count=len(payload) // 4).copy()
            if points.size == 0:
                self._lidar_cache[idx] = None
                return self._lidar_cache[idx]
            try:
                points = points.reshape(-1, 4)
            except Exception:
                # If file doesn't have 4-columns, return raw array
                pass
            self._lidar_cache[idx] = points
            return self._lidar_cache[idx]
        except Exception:
            self._lidar_cache[idx] = None
            return self._lidar_cache[idx]

    def _motionbev_label_candidates(self, idx):
        if not self.motionbev_prediction_path:
            return []

        prediction_root = self.motionbev_prediction_path
        names = [f"{idx:06d}", f"{idx:010d}"]
        if hasattr(self, "lidar_paths") and 0 <= idx < len(self.lidar_paths):
            lidar_path = self.lidar_paths[idx]
            if lidar_path is not None:
                names.append(os.path.splitext(os.path.basename(lidar_path))[0])
        names = list(dict.fromkeys(names))

        sequence_names = []
        if self.motionbev_sequence is not None:
            sequence_names.append(str(self.motionbev_sequence))
        sequences_root = os.path.join(prediction_root, "sequences")
        if self.motionbev_sequence is None and os.path.isdir(sequences_root):
            sequence_names.extend(sorted(os.listdir(sequences_root)))
        sequence_names = list(dict.fromkeys(sequence_names))

        candidates = []
        for name in names:
            candidates.extend(
                [
                    os.path.join(prediction_root, f"{name}.label"),
                    os.path.join(prediction_root, "predictions", f"{name}.label"),
                ]
            )
            for seq in sequence_names:
                candidates.append(
                    os.path.join(
                        prediction_root, "sequences", seq, "predictions", f"{name}.label"
                    )
                )
        return candidates

    def _motionbev_label_path(self, idx):
        if idx in self._motionbev_label_path_cache:
            return self._motionbev_label_path_cache[idx]
        for label_path in self._motionbev_label_candidates(idx):
            if os.path.isfile(label_path):
                self._motionbev_label_path_cache[idx] = label_path
                return self._motionbev_label_path_cache[idx]
        self._motionbev_label_path_cache[idx] = None
        return self._motionbev_label_path_cache[idx]

    def read_lidar_dynamic_labels(self, idx):
        if not self.use_motionbev_dynamic_mask:
            return None
        if idx in self._lidar_dynamic_labels_cache:
            return self._lidar_dynamic_labels_cache[idx]

        label_path = self._motionbev_label_path(idx)
        if label_path is None:
            self._lidar_dynamic_labels_cache[idx] = None
            return self._lidar_dynamic_labels_cache[idx]

        try:
            labels = np.fromfile(label_path, dtype=np.uint32)
        except Exception:
            self._lidar_dynamic_labels_cache[idx] = None
            return self._lidar_dynamic_labels_cache[idx]
        if labels.size == 0:
            self._lidar_dynamic_labels_cache[idx] = None
            return self._lidar_dynamic_labels_cache[idx]
        self._lidar_dynamic_labels_cache[idx] = labels
        return self._lidar_dynamic_labels_cache[idx]

    def read_lidar_dynamic_mask(self, idx):
        labels = self.read_lidar_dynamic_labels(idx)
        if labels is None:
            return None

        points = self.read_lidar(idx)
        if points is not None and points.ndim == 2 and labels.shape[0] != points.shape[0]:
            Log(
                "MotionBEV label count does not match LiDAR points: "
                f"frame={idx}, labels={labels.shape[0]}, points={points.shape[0]}",
                tag="Dataset",
            )
            return None

        semantic_labels = labels & 0xFFFF
        return semantic_labels > int(self.dynamic_label_threshold)

    def _project_lidar_depthmap(self, idx, cam, exclude_dynamic):
        """Return the nearest measured camera depth at each projected pixel."""
        points = self.read_lidar(idx)
        if points is None:
            return None
        if not hasattr(self, "lidar_extrinsic") or self.lidar_extrinsic is None:
            return None
        if not hasattr(self, "lidar_projection") or self.lidar_projection is None:
            return None

        points_xyz = np.asarray(points[:, :3], dtype=np.float32)
        if points_xyz.size == 0:
            return None

        training_cfg = self.config.get("Training", {})
        use_dynamic_lidar_filter = self.use_motionbev_dynamic_mask and (
            training_cfg.get("use_dynamic_mask_for_initialization", True)
            or training_cfg.get("use_dynamic_mask_for_tracking", True)
            or training_cfg.get("use_dynamic_mask_for_mapping", True)
        )
        if exclude_dynamic and use_dynamic_lidar_filter:
            # Reconstruct from measured static returns around an object. Its
            # expanded 3D box is a conservative tracking exclusion, not evidence
            # that every wall/ground return inside the volume is moving.
            dynamic_lidar_mask = (self.read_lidar_dynamic_mask(idx)
                if training_cfg.get("use_dynamic_reconstruction_mask", False)
                else self.read_lidar_init_dynamic_mask(idx))
            if dynamic_lidar_mask is None:
                dynamic_lidar_mask = self.read_lidar_box_dynamic_mask(idx)
            if (
                dynamic_lidar_mask is not None
                and dynamic_lidar_mask.shape[0] == points_xyz.shape[0]
            ):
                points_xyz = points_xyz[~dynamic_lidar_mask]
                if points_xyz.size == 0:
                    return None

        points_h = np.concatenate(
            [points_xyz, np.ones((points_xyz.shape[0], 1), dtype=np.float32)], axis=1
        )
        cam_points = (self.lidar_extrinsic @ points_h.T).T
        cam_points_h = np.concatenate(
            [cam_points[:, :3], np.ones((cam_points.shape[0], 1), dtype=np.float32)],
            axis=1,
        )
        pts_img = (self.lidar_projection[:3, :4] @ cam_points_h.T).T
        z = pts_img[:, 2]
        valid = z > 0.1
        max_depth = getattr(self, "lidar_depth_max", None)
        if max_depth is not None:
            valid = np.logical_and(valid, z < max_depth)
        if not np.any(valid):
            return None

        pts_img = pts_img[valid]
        z = z[valid]
        u = np.round(pts_img[:, 0] / z).astype(np.int32)
        v = np.round(pts_img[:, 1] / z).astype(np.int32)

        in_bounds = (
            (u >= 0)
            & (u < cam.image_width)
            & (v >= 0)
            & (v < cam.image_height)
        )
        if not np.any(in_bounds):
            return None

        u = u[in_bounds]
        v = v[in_bounds]
        z = z[in_bounds]

        depth = np.full((cam.image_height, cam.image_width), np.inf, dtype=np.float32)
        flat_indices = v * cam.image_width + u
        np.minimum.at(depth.reshape(-1), flat_indices, z.astype(np.float32))
        depth[np.isinf(depth)] = 0.0
        return depth

    def read_lidar_depthmap(self, idx, cam, exclude_dynamic=True):
        depth = self._project_lidar_depthmap(idx, cam, exclude_dynamic)
        densify_method = getattr(self, "lidar_depth_densify_method", "inpaint")
        return _densify_lidar_depth(depth, method=densify_method)

    def read_lidar_depthmap_raw(self, idx, cam):
        return self.read_lidar_depthmap(idx, cam, exclude_dynamic=False)

    def read_lidar_depthmap_raw_and_measured(self, idx, cam):
        """Keep the measured, unfiltered returns before the usual depth fill."""
        measured = self._project_lidar_depthmap(idx, cam, exclude_dynamic=False)
        method = getattr(self, "lidar_depth_densify_method", "inpaint")
        return _densify_lidar_depth(measured, method=method), measured

    def _load_kitti_imu_to_velo_extrinsic(self, oxts_path):
        seq_root = os.path.dirname(os.path.normpath(oxts_path))
        calib_imu = None
        for candidate in (
            os.path.join(seq_root, "calib_imu_to_velo.txt"),
            os.path.join(os.path.dirname(seq_root), "calib_imu_to_velo.txt"),
        ):
            if os.path.isfile(candidate):
                calib_imu = candidate
                break

        if calib_imu is None:
            return None

        def parse_line_value(path, key):
            with open(path, "r") as f:
                for line in f:
                    if line.startswith(key):
                        return np.fromstring(line.split(":", 1)[1], sep=" ")
            return None

        tr = parse_line_value(calib_imu, "Tr_imu_to_velo")
        if tr is None:
            tr = parse_line_value(calib_imu, "Tr")
        if tr is None:
            r = parse_line_value(calib_imu, "R")
            t = parse_line_value(calib_imu, "T")
            if r is not None and t is not None and r.size == 9 and t.size == 3:
                tr = np.concatenate([r.reshape(3, 3), t.reshape(3, 1)], axis=1).reshape(-1)

        if tr is None or tr.size != 12:
            return None

        tr_4x4 = np.eye(4, dtype=np.float32)
        tr_4x4[:3, :4] = tr.reshape(3, 4)
        return tr_4x4

    def _load_oxts_raw_imu(self, oxts_path, num_expected):
        if not oxts_path or not os.path.isdir(oxts_path):
            return

        packet_files = sorted(glob.glob(os.path.join(oxts_path, "data", "*.txt")))
        if not packet_files:
            packet_files = sorted(
                f
                for f in glob.glob(os.path.join(oxts_path, "*.txt"))
                if os.path.basename(f)
                not in {"timestamps.txt", "poses.txt", "pose.txt"}
            )
        packets = []
        try:
            parse_workers = max(1, min(8, int(
                getattr(self, "config", {}).get("Dataset", {}).get("oxts_parse_workers", 1)
            )))
        except (TypeError, ValueError, OverflowError):
            parse_workers = 1
        if parse_workers > 1:
            from concurrent.futures import ThreadPoolExecutor

            def load_packet(packet_file):
                try:
                    packet = np.loadtxt(packet_file, dtype=np.float64).reshape(-1)
                except Exception:
                    return None
                return packet if packet.size >= 23 else None

            # map yields in the original sorted order, irrespective of which
            # file finishes first. Only independent file parsing is parallel;
            # truncation, timestamp association and calibration remain below.
            with ThreadPoolExecutor(max_workers=parse_workers) as executor:
                for packet in executor.map(load_packet, packet_files[:num_expected]):
                    if packet is not None:
                        packets.append(packet)
        else:
            for packet_file in packet_files[:num_expected]:
                try:
                    packet = np.loadtxt(packet_file, dtype=np.float64).reshape(-1)
                except Exception:
                    continue
                if packet.size >= 23:
                    packets.append(packet)
        self.oxts_packets = packets

        timestamp_file = os.path.join(oxts_path, "timestamps.txt")
        timestamps = []
        if os.path.isfile(timestamp_file):
            with open(timestamp_file, "r") as f:
                for line in f:
                    stamp = line.strip()
                    if not stamp:
                        continue
                    try:
                        dt = datetime.strptime(
                            stamp[:26], "%Y-%m-%d %H:%M:%S.%f"
                        ).replace(tzinfo=timezone.utc)
                    except ValueError:
                        try:
                            dt = datetime.strptime(
                                stamp, "%Y-%m-%d %H:%M:%S"
                            ).replace(tzinfo=timezone.utc)
                        except ValueError:
                            continue
                    timestamps.append(dt.timestamp())
        if timestamps:
            timestamps = np.asarray(timestamps[: len(packets)], dtype=np.float64)
            self.oxts_timestamps_abs = timestamps.copy()
            self.oxts_timestamps = timestamps - timestamps[0]
        else:
            self.oxts_timestamps_abs = None
            self.oxts_timestamps = None

        imu_to_velo = self._load_kitti_imu_to_velo_extrinsic(oxts_path)
        self.oxts_cam_from_imu_calibrated = imu_to_velo is not None and self.lidar_extrinsic is not None
        if imu_to_velo is None:
            imu_to_velo = np.eye(4, dtype=np.float32)
        cam_extrinsic = (
            self.lidar_extrinsic
            if self.lidar_extrinsic is not None
            else np.eye(4, dtype=np.float32)
        )
        self.oxts_cam_from_imu = (cam_extrinsic @ imu_to_velo).astype(np.float64)

    @staticmethod
    def _so3_exp_np(omega):
        theta = float(np.linalg.norm(omega))
        wx = np.array(
            [
                [0.0, -omega[2], omega[1]],
                [omega[2], 0.0, -omega[0]],
                [-omega[1], omega[0], 0.0],
            ],
            dtype=np.float64,
        )
        if theta < 1e-8:
            return np.eye(3, dtype=np.float64) + wx
        wx2 = wx @ wx
        return (
            np.eye(3, dtype=np.float64)
            + (np.sin(theta) / theta) * wx
            + ((1.0 - np.cos(theta)) / (theta * theta)) * wx2
        )

    @staticmethod
    def _oxts_vector(packet, vector_type):
        # KITTI OXTS fields:
        # ax/ay/az, af/al/au, wx/wy/wz, wf/wl/wu. The forward-left-up
        # fields are closest to a vehicle/body IMU convention.
        if vector_type in ("gyro_xyz", "wx_wy_wz", "imu_xyz"):
            return packet[17:20].astype(np.float64)
        if vector_type in ("accel_xyz", "ax_ay_az"):
            return packet[11:14].astype(np.float64)
        if vector_type in ("accel_flu", "af_al_au", "flu"):
            return packet[14:17].astype(np.float64)
        return packet[20:23].astype(np.float64)

    def get_oxts_raw_imu_delta(
        self,
        prev_idx,
        cur_idx,
        use_accel=False,
        gyro_fields="gyro_flu",
        accel_fields="accel_flu",
        gyro_scale=1.0,
        gyro_bias=None,
        fallback_dt=0.1,
        remove_first_accel_bias=True,
    ):
        if (
            self.oxts_packets is None
            or self.oxts_cam_from_imu is None
            or cur_idx <= prev_idx
            or cur_idx >= len(self.oxts_packets)
        ):
            return None

        T_prev_cur_imu = np.eye(4, dtype=np.float64)
        velocity_prev = np.zeros(3, dtype=np.float64)
        accel_bias = np.zeros(3, dtype=np.float64)
        gyro_bias = (
            np.zeros(3, dtype=np.float64)
            if gyro_bias is None
            else np.asarray(gyro_bias, dtype=np.float64).reshape(3)
        )
        if remove_first_accel_bias and self.oxts_packets:
            accel_bias = self._oxts_vector(self.oxts_packets[0], accel_fields)

        for idx in range(prev_idx, cur_idx):
            if idx + 1 >= len(self.oxts_packets):
                break
            if self.oxts_timestamps is not None and idx + 1 < len(self.oxts_timestamps):
                dt = float(self.oxts_timestamps[idx + 1] - self.oxts_timestamps[idx])
            else:
                dt = float(fallback_dt)
            if dt <= 0.0 or dt > 1.0:
                dt = float(fallback_dt)

            packet_a = self.oxts_packets[idx]
            packet_b = self.oxts_packets[idx + 1]
            gyro = 0.5 * (
                self._oxts_vector(packet_a, gyro_fields)
                + self._oxts_vector(packet_b, gyro_fields)
            )
            gyro = (gyro - gyro_bias) * float(gyro_scale)
            R_inc = self._so3_exp_np(gyro * dt)

            t_inc = np.zeros(3, dtype=np.float64)
            if use_accel:
                accel = 0.5 * (
                    self._oxts_vector(packet_a, accel_fields)
                    + self._oxts_vector(packet_b, accel_fields)
                )
                accel = accel - accel_bias
                t_inc = velocity_prev * dt + 0.5 * accel * dt * dt
                velocity_prev = velocity_prev + accel * dt

            T_inc = np.eye(4, dtype=np.float64)
            T_inc[:3, :3] = R_inc
            T_inc[:3, 3] = t_inc
            T_prev_cur_imu = T_prev_cur_imu @ T_inc

        imu_from_cam = np.linalg.inv(self.oxts_cam_from_imu)
        T_prev_cur_cam = self.oxts_cam_from_imu @ T_prev_cur_imu @ imu_from_cam
        return T_prev_cur_cam.astype(np.float32)

    def _check_kitti_camera_calibration(self):
        if self.lidar_projection is None:
            return

        p_rect = self.lidar_projection[:3, :4]
        calib_fx = float(p_rect[0, 0])
        calib_fy = float(p_rect[1, 1])
        calib_cx = float(p_rect[0, 2])
        calib_cy = float(p_rect[1, 2])
        configured = np.array([self.fx, self.fy, self.cx, self.cy], dtype=np.float64)
        calibrated = np.array([calib_fx, calib_fy, calib_cx, calib_cy], dtype=np.float64)
        if not np.allclose(configured, calibrated, rtol=1e-3, atol=1e-2):
            Log(
                "Camera intrinsics differ from KITTI P_rect_02: "
                f"config fx/fy/cx/cy={configured.tolist()}, "
                f"P_rect fx/fy/cx/cy={calibrated.tolist()}",
                tag="Dataset",
            )

    def _match_lidar_paths_by_index(self, lidar_data, dataset_path_lidar):
        """Match lidar scans to images by sequence index instead of timestamps.

        This is useful for KITTI synchronized sequences where the image and lidar
        streams are already aligned frame-by-frame, and timestamp nearest-neighbor
        matching can shift the first frame backward or forward.
        """
        if lidar_data is None or len(lidar_data) == 0:
            return

        n = min(len(self.color_paths), len(lidar_data))
        for i in range(n):
            self.lidar_paths[i] = os.path.join(dataset_path_lidar, lidar_data[i, 1])

    def _match_lidar_path(self, image_timestamp, lidar_data, dataset_path_lidar):
        """Match an image timestamp to the nearest lidar scan, with an optional time offset."""
        if lidar_data is None or len(lidar_data) == 0:
            return None

        lidar_timestamps = lidar_data[:, 0].astype(np.float64)
        target_timestamp = float(image_timestamp) + self.lidar_time_offset

        insert_idx = np.searchsorted(lidar_timestamps, target_timestamp)
        candidate_indices = []
        if 0 <= insert_idx < len(lidar_timestamps):
            candidate_indices.append(insert_idx)
        if insert_idx - 1 >= 0:
            candidate_indices.append(insert_idx - 1)

        if not candidate_indices:
            return None

        best_idx = min(
            candidate_indices,
            key=lambda j: abs(lidar_timestamps[j] - target_timestamp),
        )
        if abs(lidar_timestamps[best_idx] - target_timestamp) < 0.08:
            return os.path.join(dataset_path_lidar, lidar_data[best_idx, 1])
        return None

    def _load_kitti_lidar_calibration(self, dataset_path_lidar):
        """Load KITTI velodyne-to-camera extrinsic and rectified projection."""
        seq_root = os.path.dirname(os.path.normpath(dataset_path_lidar))
        calib_velo = None
        calib_cam = None
        for candidate in (
            os.path.join(seq_root, "calib_velo_to_cam.txt"),
            os.path.join(os.path.dirname(seq_root), "calib_velo_to_cam.txt"),
        ):
            if os.path.isfile(candidate):
                calib_velo = candidate
                break
        for candidate in (
            os.path.join(seq_root, "calib_cam_to_cam.txt"),
            os.path.join(os.path.dirname(seq_root), "calib_cam_to_cam.txt"),
        ):
            if os.path.isfile(candidate):
                calib_cam = candidate
                break

        
        if calib_velo is None or calib_cam is None:
            return None, None

        def parse_line_value(path, key):
            with open(path, "r") as f:
                for line in f:
                    if line.startswith(key):
                        return np.fromstring(line.split(":", 1)[1], sep=" ")
            return None        

        tr = parse_line_value(calib_velo, "Tr_velo_to_cam")
        if tr is None:
            tr = parse_line_value(calib_velo, "Tr")
        if tr is None:
            r = parse_line_value(calib_velo, "R")
            t = parse_line_value(calib_velo, "T")
            if r is not None and t is not None and r.size == 9 and t.size == 3:
                tr = np.concatenate([r.reshape(3, 3), t.reshape(3, 1)], axis=1).reshape(-1)
        r_rect = parse_line_value(calib_cam, "R_rect_00")

        if tr is None or tr.size != 12:
            return None, None
        if r_rect is None or r_rect.size != 9:
            r_rect = np.eye(3).reshape(-1)

        p_rect = parse_line_value(calib_cam, "P_rect_02")
        if p_rect is None or p_rect.size != 12:
            p_rect = parse_line_value(calib_cam, "P_rect_00")
        if p_rect is None or p_rect.size != 12:
            return None, None

        tr_4x4 = np.eye(4, dtype=np.float32)
        tr_4x4[:3, :4] = tr.reshape(3, 4)
        r_rect_4x4 = np.eye(4, dtype=np.float32)
        r_rect_4x4[:3, :3] = r_rect.reshape(3, 3)

        p_rect_3x4 = p_rect.reshape(3, 4).astype(np.float32)
        k_rect = p_rect_3x4[:3, :3]
        cam_offset = np.linalg.solve(k_rect, p_rect_3x4[:3, 3])
        cam_offset_4x4 = np.eye(4, dtype=np.float32)
        cam_offset_4x4[:3, 3] = cam_offset

        # Convert points into the same rectified image_02 camera frame used by
        # Open3D unprojection below. P_rect_02's fourth column is absorbed into
        # the extrinsic, leaving a pure pinhole K for projection.
        lidar_extrinsic = cam_offset_4x4 @ r_rect_4x4 @ tr_4x4

        lidar_projection = np.eye(4, dtype=np.float32)
        lidar_projection[:3, :3] = k_rect

        return lidar_extrinsic, lidar_projection


def load_dataset(args, path, config):
    dataset = config["Dataset"]
    if dataset.get("type") not in ("kitti", "tum") or not dataset.get("dataset_path_lidar"):
        raise ValueError("Only KITTI with RGB and Velodyne indices is supported")
    return KITTIDataset(args, path, config)
