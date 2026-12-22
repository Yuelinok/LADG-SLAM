import copy
import queue

import cv2
import numpy as np
import open3d as o3d
import torch

from gaussian_splatting.utils.general_utils import (
    build_scaling_rotation,
    strip_symmetric,
)
from utils.multiprocessing_utils import move_obj_to_device

cv_gl = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])


class Frustum:
    def __init__(self, line_set, view_dir=None, view_dir_behind=None, size=None):
        self.line_set = line_set
        self.view_dir = view_dir
        self.view_dir_behind = view_dir_behind
        self.size = size

    def update_pose(self, pose):
        points = np.asarray(self.line_set.points)
        points_hmg = np.hstack([points, np.ones((points.shape[0], 1))])
        points = (pose @ points_hmg.transpose())[0:3, :].transpose()

        base = np.array([[0.0, 0.0, 0.0]]) * self.size
        base_hmg = np.hstack([base, np.ones((base.shape[0], 1))])
        cameraeye = pose @ base_hmg.transpose()
        cameraeye = cameraeye[0:3, :].transpose()
        eye = cameraeye[0, :]

        base_behind = np.array([[0.0, -2.5, -30.0]]) * self.size
        base_behind_hmg = np.hstack([base_behind, np.ones((base_behind.shape[0], 1))])
        cameraeye_behind = pose @ base_behind_hmg.transpose()
        cameraeye_behind = cameraeye_behind[0:3, :].transpose()
        eye_behind = cameraeye_behind[0, :]

        center = np.mean(points[1:, :], axis=0)
        up = points[2] - points[4]

        self.view_dir = (center, eye, up, pose)
        self.view_dir_behind = (center, eye_behind, up, pose)

        self.center = center
        self.eye = eye
        self.up = up


def create_frustum(pose, frustum_color=[0, 1, 0], size=0.02):
    points = (
        np.array(
            [
                [0.0, 0.0, 0],
                [1.0, -0.5, 2],
                [-1.0, -0.5, 2],
                [1.0, 0.5, 2],
                [-1.0, 0.5, 2],
            ]
        )
        * size
    )

    lines = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [1, 3], [2, 4], [3, 4]]
    colors = [frustum_color for i in range(len(lines))]

    canonical_line_set = o3d.geometry.LineSet()
    canonical_line_set.points = o3d.utility.Vector3dVector(points)
    canonical_line_set.lines = o3d.utility.Vector2iVector(lines)
    canonical_line_set.colors = o3d.utility.Vector3dVector(colors)
    frustum = Frustum(canonical_line_set, size=size)
    frustum.update_pose(pose)
    return frustum


class GaussianPacket:
    def __init__(
        self,
        gaussians=None,
        keyframe=None,
        current_frame=None,
        gtcolor=None,
        gtdepth=None,
        lidar_depth=None,
        gtnormal=None,
        keyframes=None,
        finish=False,
        kf_window=None,
        lio_local_map_xyz=None,
        lio_source_scan_xyz=None,
        lio_local_map_rgb=None,
        lio_source_scan_rgb=None,
    ):
        self.has_gaussians = False
        if gaussians is not None:
            if getattr(gaussians, "_online_sky_scale", None) is not None:
                from main.depth.online_sky_cleanup import sky_inference_map

                gaussians = sky_inference_map(gaussians)
            self.has_gaussians = True
            self.get_xyz = gaussians.get_xyz.detach().clone()
            if hasattr(gaussians, "get_xyz_without_dynamic_residual"):
                self.get_xyz_without_dynamic_residual = (
                    gaussians.get_xyz_without_dynamic_residual.detach().clone()
                )
            else:
                self.get_xyz_without_dynamic_residual = self.get_xyz.detach().clone()
            self.active_sh_degree = gaussians.active_sh_degree
            self.get_opacity = gaussians.get_opacity.detach().clone()
            self.get_scaling = gaussians.get_scaling.detach().clone()
            self.get_rotation = gaussians.get_rotation.detach().clone()
            self.max_sh_degree = gaussians.max_sh_degree
            self.get_features = gaussians.get_features.detach().clone()

            self._rotation = gaussians._rotation.detach().clone()
            self.rotation_activation = torch.nn.functional.normalize
            self.unique_kfIDs = gaussians.unique_kfIDs.clone()
            self.n_obs = gaussians.n_obs.clone()
            self.dygs = gaussians.dygs.detach().clone()
            self.dynamic_obj_ids = gaussians.dynamic_obj_ids.detach().clone()
            self.dynamic_obj_local_xyz = gaussians.dynamic_obj_local_xyz.detach().clone()
            active_dynamic_poses = getattr(gaussians, "active_dynamic_obj_poses", None)
            if active_dynamic_poses:
                self.active_dynamic_obj_ids = torch.as_tensor(
                    sorted(int(obj_id) for obj_id in active_dynamic_poses.keys()),
                    dtype=torch.int,
                )
            else:
                self.active_dynamic_obj_ids = torch.empty(0, dtype=torch.int)

        self.keyframe = keyframe
        self.current_frame = current_frame
        current_dynamic_mask = getattr(current_frame, "dynamic_image_mask", None)
        if current_dynamic_mask is None:
            self.dynamic_visible = False
        elif isinstance(current_dynamic_mask, torch.Tensor):
            self.dynamic_visible = bool(current_dynamic_mask.any().item())
        else:
            self.dynamic_visible = bool(np.any(current_dynamic_mask))
        self.gtcolor = self.resize_img(gtcolor, 320)
        self.gtdepth = self.resize_img(gtdepth, 320)
        self.lidar_depth = self.resize_img(lidar_depth, 320)
        self.gtnormal = self.resize_img(gtnormal, 320)
        self.keyframes = keyframes
        self.finish = finish
        self.kf_window = kf_window
        self.lio_local_map_xyz = None
        if lio_local_map_xyz is not None:
            self.lio_local_map_xyz = np.asarray(lio_local_map_xyz, dtype=np.float32).copy()
        self.lio_local_map_rgb = None
        if lio_local_map_rgb is not None:
            self.lio_local_map_rgb = np.asarray(lio_local_map_rgb, dtype=np.float32).copy()
        self.lio_source_scan_xyz = None
        if lio_source_scan_xyz is not None:
            self.lio_source_scan_xyz = np.asarray(lio_source_scan_xyz, dtype=np.float32).copy()
        self.lio_source_scan_rgb = None
        if lio_source_scan_rgb is not None:
            self.lio_source_scan_rgb = np.asarray(lio_source_scan_rgb, dtype=np.float32).copy()

    def cpu_clone(self):
        packet = copy.deepcopy(self)
        return move_obj_to_device(packet, "cpu")

    def cuda_clone(self):
        packet = copy.deepcopy(self)
        return move_obj_to_device(packet, "cuda")

    def resize_img(self, img, width):
        if img is None:
            return None

        # check if img is numpy
        if isinstance(img, np.ndarray):
            height = int(width * img.shape[0] / img.shape[1])
            return cv2.resize(img, (width, height))
        height = int(width * img.shape[1] / img.shape[2])
        # img is 3xHxW
        img = torch.nn.functional.interpolate(
            img.unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False
        )
        return img.squeeze(0)

    def get_covariance(self, scaling_modifier=1):
        return self.build_covariance_from_scaling_rotation(
            self.get_scaling, scaling_modifier, self._rotation
        )

    def build_covariance_from_scaling_rotation(
        self, scaling, scaling_modifier, rotation
    ):
        L = build_scaling_rotation(scaling_modifier * scaling, rotation)
        actual_covariance = L @ L.transpose(1, 2)
        symm = strip_symmetric(actual_covariance)
        return symm


def get_latest_queue(q):
    message = None
    while True:
        try:
            message_latest = q.get_nowait()
            if message is not None:
                del message
            message = message_latest
        except queue.Empty:
            if q.qsize() < 1:
                break
    return message


class Packet_vis2main:
    flag_pause = None


class ParamsGUI:
    def __init__(
        self,
        pipe=None,
        background=None,
        gaussians=None,
        q_main2vis=None,
        q_vis2main=None,
    ):
        self.pipe = pipe
        self.background = background
        self.gaussians = gaussians
        self.q_main2vis = q_main2vis
        self.q_vis2main = q_vis2main
