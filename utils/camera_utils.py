import numpy as np
import torch
from torch import nn
import cv2

from gaussian_splatting.utils.graphics_utils import getProjectionMatrix2, getWorld2View2
from utils.slam_utils import image_gradient, image_gradient_mask


class Camera(nn.Module):
    @staticmethod
    def _sanitize_rt(R, t, device):
        if R is None or t is None:
            return None, None, "missing_rt"
        R = torch.as_tensor(R, dtype=torch.float32, device=device)
        t = torch.as_tensor(t, dtype=torch.float32, device=device).reshape(-1)
        if R.shape != (3, 3) or t.shape[0] != 3:
            return None, None, f"bad_shape_R{tuple(R.shape)}_t{tuple(t.shape)}"
        if not torch.isfinite(R).all() or not torch.isfinite(t).all():
            return None, None, "non_finite"
        try:
            U, S, Vh = torch.linalg.svd(R)
        except RuntimeError:
            return None, None, "svd_failed"
        if S.numel() != 3 or float(S.max().item()) <= 1e-8 or float(S.min().item()) <= 1e-8:
            return None, None, f"singular_values={S.detach().cpu().tolist()}"
        R_ortho = U @ Vh
        if torch.det(R_ortho) < 0:
            U = U.clone()
            U[:, -1] *= -1.0
            R_ortho = U @ Vh
        if not torch.isfinite(R_ortho).all():
            return None, None, "non_finite_ortho"
        return R_ortho.contiguous(), t.contiguous(), "ok"

    @staticmethod
    def _make_gray_image_uint8(color):
        if color is None:
            return None
        if isinstance(color, torch.Tensor):
            image_np = color.detach().cpu().numpy()
            if image_np.ndim == 3:
                image_np = np.transpose(image_np, (1, 2, 0))
        else:
            image_np = np.asarray(color)
        if image_np.ndim == 2:
            gray = image_np
        else:
            if image_np.shape[2] == 1:
                gray = image_np[..., 0]
            else:
                gray = cv2.cvtColor(
                    np.clip(image_np * 255.0, 0.0, 255.0).astype(np.uint8),
                    cv2.COLOR_RGB2GRAY,
                )
                return gray
        if gray.dtype != np.uint8:
            gray = np.clip(gray * 255.0, 0.0, 255.0).astype(np.uint8)
        return gray

    def __init__(
        self,
        uid,
        color,
        depth,
        gt_T,
        projection_matrix,
        fx,
        fy,
        cx,
        cy,
        fovx,
        fovy,
        image_height,
        image_width,
        device="cuda:0",
    ):
        super(Camera, self).__init__()
        self.uid = uid
        self.device = device

        T = torch.eye(4, device=device)
        self.R = T[:3, :3]
        self.T = T[:3, 3]
        self._last_valid_R = self.R.detach().clone()
        self._last_valid_T = self.T.detach().clone()
        self._pose_increment_steps = 0
        self._pose_increment_signature = (id(self.R), self.R._version, id(self.T), self.T._version)
        self.R_gt = gt_T[:3, :3]
        self.T_gt = gt_T[:3, 3]

        self.original_image = color
        self.gray_image_uint8 = self._make_gray_image_uint8(color)
        self.depth = depth
        self.grad_mask = None

        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.FoVx = fovx
        self.FoVy = fovy
        self.image_height = image_height
        self.image_width = image_width

        self.cam_rot_delta = nn.Parameter(
            torch.zeros(3, requires_grad=True, device=device)
        )
        self.cam_trans_delta = nn.Parameter(
            torch.zeros(3, requires_grad=True, device=device)
        )

        self.exposure_a = nn.Parameter(
            torch.tensor([0.0], requires_grad=True, device=device)
        )
        self.exposure_b = nn.Parameter(
            torch.tensor([0.0], requires_grad=True, device=device)
        )

        self.projection_matrix = projection_matrix.to(device=device)

    @staticmethod
    def init_from_dataset(dataset, idx, projection_matrix):
        gt_color, gt_depth, gt_pose = dataset[idx]
        cam = Camera(
            idx,
            gt_color,
            gt_depth,
            gt_pose,
            projection_matrix,
            dataset.fx,
            dataset.fy,
            dataset.cx,
            dataset.cy,
            dataset.fovx,
            dataset.fovy,
            dataset.height,
            dataset.width,
            device=dataset.device,
        )
        image_timestamps = getattr(dataset, "image_timestamps", None)
        if image_timestamps is not None and idx < len(image_timestamps):
            cam.timestamp = float(image_timestamps[idx])
        else:
            cam.timestamp = float(idx)
        # 尝试附加 lidar 数据（如果 dataset 提供）
        cam.lidar = None
        cam.lidar_depth = None
        cam.lidar_depth_raw = None
        cam.dynamic_lidar_mask = None
        cam.dynamic_lidar_box_mask = None
        cam.dynamic_boxes3d = []
        cam.dynamic_init_boxes3d = []
        cam.dynamic_init_image_mask = None
        cam.dynamic_image_mask = None
        cam.dynamic_obj_poses = {}
        cam.lidar_extrinsic = getattr(dataset, "lidar_extrinsic", None)
        try:
            if hasattr(dataset, "read_lidar") and callable(dataset.read_lidar):
                cam.lidar = dataset.read_lidar(idx)
        except Exception:
            cam.lidar = None

        try:
            if hasattr(dataset, "read_lidar_depthmap") and callable(
                dataset.read_lidar_depthmap
            ):
                cam.lidar_depth = dataset.read_lidar_depthmap(idx, cam)
        except Exception:
            cam.lidar_depth = None

        try:
            if getattr(dataset, "retain_sky_lidar_measurements", False):
                cam.lidar_depth_raw, measured = dataset.read_lidar_depthmap_raw_and_measured(idx, cam)
                # With sparse mapping depth the raw payload already is the measurement.
                if measured is None or measured is not cam.lidar_depth_raw:
                    cam.lidar_depth_measured = measured
            elif hasattr(dataset, "read_lidar_depthmap_raw") and callable(
                dataset.read_lidar_depthmap_raw
            ):
                cam.lidar_depth_raw = dataset.read_lidar_depthmap_raw(idx, cam)
        except Exception:
            cam.lidar_depth_raw = None
            if getattr(dataset, "retain_sky_lidar_measurements", False):
                cam.lidar_depth_measured = None

        try:
            if hasattr(dataset, "read_lidar_dynamic_mask") and callable(
                dataset.read_lidar_dynamic_mask
            ):
                cam.dynamic_lidar_mask = dataset.read_lidar_dynamic_mask(idx)
        except Exception:
            cam.dynamic_lidar_mask = None

        try:
            if hasattr(dataset, "read_dynamic_boxes3d") and callable(
                dataset.read_dynamic_boxes3d
            ):
                cam.dynamic_boxes3d = dataset.read_dynamic_boxes3d(idx)
        except Exception:
            cam.dynamic_boxes3d = []

        try:
            if hasattr(dataset, "read_dynamic_candidate_boxes3d") and callable(
                dataset.read_dynamic_candidate_boxes3d
            ):
                cam.dynamic_init_boxes3d = dataset.read_dynamic_candidate_boxes3d(idx)
        except Exception:
            cam.dynamic_init_boxes3d = []

        try:
            if hasattr(dataset, "read_lidar_box_dynamic_mask") and callable(
                dataset.read_lidar_box_dynamic_mask
            ):
                cam.dynamic_lidar_box_mask = dataset.read_lidar_box_dynamic_mask(idx)
        except Exception:
            cam.dynamic_lidar_box_mask = None

        try:
            if hasattr(dataset, "read_dynamic_image_mask") and callable(
                dataset.read_dynamic_image_mask
            ):
                cam.dynamic_image_mask = dataset.read_dynamic_image_mask(idx, cam)
        except Exception:
            cam.dynamic_image_mask = None

        try:
            if hasattr(dataset, "read_dynamic_init_image_mask") and callable(
                dataset.read_dynamic_init_image_mask
            ):
                cam.dynamic_init_image_mask = dataset.read_dynamic_init_image_mask(
                    idx, cam
                )
        except Exception:
            cam.dynamic_init_image_mask = None

        from main.dynamic.dynamic_masks import reconstruction_mask_config
        cam._dynamic_reconstruction_config = reconstruction_mask_config(getattr(dataset, "config", {}))
        return cam

    @staticmethod
    def init_from_gui(uid, T, FoVx, FoVy, fx, fy, cx, cy, H, W):
        projection_matrix = getProjectionMatrix2(
            znear=0.01, zfar=100.0, fx=fx, fy=fy, cx=cx, cy=cy, W=W, H=H
        ).transpose(0, 1)
        return Camera(
            uid, None, None, T, projection_matrix, fx, fy, cx, cy, FoVx, FoVy, H, W
        )

    @property
    def world_view_transform(self):
        try:
            return getWorld2View2(self.R, self.T).transpose(0, 1)
        except RuntimeError:
            sanitized_R, sanitized_T, _ = self._sanitize_rt(
                self._last_valid_R,
                self._last_valid_T,
                self.device,
            )
            if sanitized_R is None or sanitized_T is None:
                raise
            self.R = sanitized_R
            self.T = sanitized_T
            return getWorld2View2(self.R, self.T).transpose(0, 1)

    @property
    def full_proj_transform(self):
        return (
            self.world_view_transform.unsqueeze(0).bmm(
                self.projection_matrix.unsqueeze(0)
            )
        ).squeeze(0)

    @property
    def camera_center(self):
        return self.world_view_transform.inverse()[3, :3]

    def update_RT(self, R, t, source="unknown"):
        sanitized_R, sanitized_T, reason = self._sanitize_rt(R, t, self.device)
        if sanitized_R is None or sanitized_T is None:
            print(
                f"Camera[{self.uid}]: rejected invalid RT update from {source}, reason={reason}, keeping previous valid pose"
            )
            self.R = self._last_valid_R.detach().clone()
            self.T = self._last_valid_T.detach().clone()
            self._pose_increment_steps = 0
            self._pose_increment_signature = (id(self.R), self.R._version, id(self.T), self.T._version)
            return False
        self.R = sanitized_R
        self.T = sanitized_T
        self._last_valid_R = self.R.detach().clone()
        self._last_valid_T = self.T.detach().clone()
        self._pose_increment_steps = 0
        self._pose_increment_signature = (id(self.R), self.R._version, id(self.T), self.T._version)
        return True

    @torch.no_grad()
    def _update_RT_from_increment(self, tau, converged_threshold=1e-4, source="unknown"):
        """Commit an internal SE(3) step without projecting every step by SVD.

        Finite/convergence decisions share one device readback. External pose
        writes lose trust and go through update_RT; trusted rotations are
        checked every 32 steps and repaired only if orthogonality drifts.
        """
        from utils.pose_utils import SE3_exp

        signature = (id(self.R), self.R._version, id(self.T), self.T._version)
        trusted = signature == getattr(self, "_pose_increment_signature", None)
        steps = int(getattr(self, "_pose_increment_steps", 0))
        delta = SE3_exp(tau)
        rotation = delta[:3, :3] @ self.R
        translation = delta[:3, :3] @ self.T + delta[:3, 3]
        check_rotation = not trusted or (steps + 1) % 32 == 0
        if check_rotation:
            identity = torch.eye(3, device=rotation.device, dtype=rotation.dtype)
            orthogonality = (rotation.T @ rotation - identity).abs().amax()
            determinant = (rotation[:, 0] * torch.cross(rotation[:, 1], rotation[:, 2], dim=0)).sum()
            repair = (orthogonality > 1e-5) | ((determinant - 1.0).abs() > 1e-5)
        else:
            repair = tau.new_zeros((), dtype=torch.bool)
        finite_tau, finite_pose, converged, repair_needed = torch.stack((
            torch.isfinite(tau).all(),
            torch.isfinite(rotation).all() & torch.isfinite(translation).all(),
            tau.norm() < converged_threshold,
            repair,
        )).cpu().tolist()
        if not finite_tau or not finite_pose:
            reason = "tau" if not finite_tau else "new_w2c"
            print(f"Camera[{self.uid}]: skipping pose update from {source} due to non-finite {reason}")
            self.reset_pose_deltas()
            return False

        if not trusted or repair_needed:
            updated = self.update_RT(rotation, translation, source=source)
            if not updated:
                self.reset_pose_deltas()
                return False
        else:
            self.R = rotation.contiguous()
            self.T = translation.contiguous()
            self._last_valid_R = self.R.detach().clone()
            self._last_valid_T = self.T.detach().clone()
            self._pose_increment_signature = (id(self.R), self.R._version, id(self.T), self.T._version)
        self._pose_increment_steps = steps + 1
        self.reset_pose_deltas()
        # A host bool preserves the strict threshold decision without making
        # the tracking loop read the same convergence scalar from CUDA again.
        return converged

    @torch.no_grad()
    def reset_pose_deltas(self):
        if self.cam_rot_delta is not None:
            self.cam_rot_delta.zero_()
        if self.cam_trans_delta is not None:
            self.cam_trans_delta.zero_()

    def compute_grad_mask(self, config):
        edge_threshold = config["Training"]["edge_threshold"]

        gray_img = self.original_image.mean(dim=0, keepdim=True)
        gray_grad_v, gray_grad_h = image_gradient(gray_img)
        mask_v, mask_h = image_gradient_mask(gray_img)
        gray_grad_v = gray_grad_v * mask_v
        gray_grad_h = gray_grad_h * mask_h
        img_grad_intensity = torch.sqrt(gray_grad_v**2 + gray_grad_h**2)

        if config["Dataset"]["type"] == "replica":
            row, col = 32, 32
            multiplier = edge_threshold
            _, h, w = self.original_image.shape
            for r in range(row):
                for c in range(col):
                    block = img_grad_intensity[
                        :,
                        r * int(h / row) : (r + 1) * int(h / row),
                        c * int(w / col) : (c + 1) * int(w / col),
                    ]
                    th_median = block.median()
                    block[block > (th_median * multiplier)] = 1
                    block[block <= (th_median * multiplier)] = 0
            self.grad_mask = img_grad_intensity
        else:
            median_img_grad_intensity = img_grad_intensity.median()
            self.grad_mask = (
                img_grad_intensity > median_img_grad_intensity * edge_threshold
            )

    def clean(self):
        from main.dynamic.dynamic_eval_observations import retain_eval_observations
        retain_eval_observations(self)
        self.original_image = None
        self.depth = None
        self.grad_mask = None
        self.lidar = None
        self.lidar_depth = None
        self.lidar_depth_raw = None
        if hasattr(self, "lidar_depth_measured"):
            self.lidar_depth_measured = None
        self.dynamic_lidar_mask = None
        self.dynamic_lidar_box_mask = None
        self.dynamic_image_mask = None
        self.dynamic_init_image_mask = None
        self._dynamic_reconstruction_mask_cache = None
        self._dynamic_reconstruction_object_mask_cache = None
        self._dynamic_reconstruction_mask_stats = None
        self.dynamic_boxes3d = []
        self.dynamic_init_boxes3d = []
        # Object observations are pose metadata, needed by final rendering and
        # loop transport after the image/LiDAR payload has been released.
        self.dynamic_obj_poses = {
            obj_id: tuple(value.detach().cpu().clone() if torch.is_tensor(value) else value
                          for value in pose)
            for obj_id, pose in getattr(self, "dynamic_obj_poses", {}).items()
        }
        self.__dict__.pop("_dynamic_training_mask_cache", None)
        for name in ("_sam2_dynamic_stats", "_sam2_observed_uid", "_sam2_observed_epoch"):
            self.__dict__.pop(name, None)

        self.cam_rot_delta = None
        self.cam_trans_delta = None

        self.exposure_a = None
        self.exposure_b = None
