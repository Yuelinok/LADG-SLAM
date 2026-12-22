"""Pose-only local bundle adjustment for the mapping backend.

The original MonoGS backend jointly steps Gaussian and keyframe-pose
optimizers.  The mapper already owns Gaussian optimization, so this module
keeps the Gaussian map fixed and restores the missing local keyframe pose
step.  Alternating this pose step with Gaussian mapping avoids having two
optimizers update the same Gaussian tensors.
"""

import math
from contextlib import contextmanager
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

from main.mapping.mapping_config import MappingConfig


class LocalPoseBA:
    """Optimize per-keyframe ``cam_rot_delta``/``cam_trans_delta`` increments."""

    _GAUSSIAN_PARAMETER_NAMES = (
        "_xyz",
        "_features_dc",
        "_features_rest",
        "_opacity",
        "_scaling",
        "_rotation",
    )

    def __init__(self, config: dict, params: MappingConfig):
        self.config = config
        self.params = params
        self.last_stats: Dict[str, float] = {}

    def _pose_learning_rates(self, lr_scale: float) -> Tuple[float, float]:
        learning_rates = self.config.get("Training", {}).get("lr", {}) or {}
        rot_lr = float(learning_rates.get("cam_rot_delta", 0.003))
        trans_lr = float(learning_rates.get("cam_trans_delta", 0.001))
        scale = max(0.0, float(lr_scale))
        return rot_lr * scale, trans_lr * scale

    def build_optimizer(
        self,
        viewpoints: Dict[int, Any],
        current_window: Iterable[int],
        frames_to_optimize: int,
        lr_scale: Optional[float] = None,
    ) -> Tuple[Optional[torch.optim.Optimizer], List[Any]]:
        """Build per-camera Adam groups for the local window."""

        frames_to_optimize = max(0, int(frames_to_optimize))
        if lr_scale is None:
            lr_scale = self.params.pose_ba_lr_scale
        rot_lr, trans_lr = self._pose_learning_rates(lr_scale)
        opt_params = []
        optimized_viewpoints: List[Any] = []
        for window_idx, frame_idx in enumerate(current_window):
            frame_idx = int(frame_idx)
            viewpoint = viewpoints.get(frame_idx)
            if viewpoint is None or frame_idx == 0:
                continue
            if window_idx >= frames_to_optimize:
                continue
            if (
                getattr(viewpoint, "cam_rot_delta", None) is None
                or getattr(viewpoint, "cam_trans_delta", None) is None
            ):
                continue
            opt_params.extend(
                (
                    {
                        "params": [viewpoint.cam_rot_delta],
                        "lr": rot_lr,
                        "name": f"rot_{frame_idx}",
                    },
                    {
                        "params": [viewpoint.cam_trans_delta],
                        "lr": trans_lr,
                        "name": f"trans_{frame_idx}",
                    },
                )
            )
            if self.params.pose_ba_optimize_exposure:
                opt_params.extend(
                    (
                        {
                            "params": [viewpoint.exposure_a],
                            "lr": self.params.pose_ba_exposure_lr,
                            "name": f"exposure_a_{frame_idx}",
                        },
                        {
                            "params": [viewpoint.exposure_b],
                            "lr": self.params.pose_ba_exposure_lr,
                            "name": f"exposure_b_{frame_idx}",
                        },
                    )
                )
            optimized_viewpoints.append(viewpoint)
        if not opt_params:
            return None, []
        return torch.optim.Adam(opt_params), optimized_viewpoints

    @contextmanager
    def _fixed_gaussian_map(self, gaussians: Any):
        """Disable Gaussian gradients while retaining camera-pose gradients."""

        parameters = []
        for name in self._GAUSSIAN_PARAMETER_NAMES:
            value = getattr(gaussians, name, None)
            if torch.is_tensor(value) and value.is_leaf:
                parameters.append(value)
        residual_mlp = getattr(gaussians, "dynamic_residual_mlp", None)
        if residual_mlp is not None:
            parameters.extend(list(residual_mlp.parameters()))
        states = [(parameter, bool(parameter.requires_grad)) for parameter in parameters]
        try:
            for parameter, _ in states:
                parameter.requires_grad_(False)
                parameter.grad = None
            yield
        finally:
            for parameter, requires_grad in states:
                parameter.requires_grad_(requires_grad)
                parameter.grad = None

    @contextmanager
    def _exposure_grad_mode(self, viewpoints: Iterable[Any]):
        if self.params.pose_ba_optimize_exposure:
            yield
            return
        parameters = []
        for viewpoint in viewpoints:
            for name in ("exposure_a", "exposure_b"):
                parameter = getattr(viewpoint, name, None)
                if torch.is_tensor(parameter):
                    parameters.append(parameter)
        states = [(parameter, bool(parameter.requires_grad)) for parameter in parameters]
        try:
            for parameter, _ in states:
                parameter.requires_grad_(False)
                parameter.grad = None
            yield
        finally:
            for parameter, requires_grad in states:
                parameter.requires_grad_(requires_grad)
                parameter.grad = None

    @staticmethod
    def _finite_optimizer_gradients(optimizer: torch.optim.Optimizer) -> bool:
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    return False
        return True

    @staticmethod
    def _reset_pose_deltas(viewpoints: Iterable[Any]):
        for viewpoint in viewpoints:
            reset = getattr(viewpoint, "reset_pose_deltas", None)
            if callable(reset):
                reset()
            else:
                with torch.no_grad():
                    viewpoint.cam_rot_delta.zero_()
                    viewpoint.cam_trans_delta.zero_()

    def optimize(
        self,
        gaussians: Any,
        viewpoints: Dict[int, Any],
        current_window: Iterable[int],
        pipeline_params: Any,
        iterations: int,
        frames_to_optimize: Optional[int] = None,
        lr_scale: Optional[float] = None,
        reason: str = "keyframe",
        chunk_prepare_callback=None,
    ) -> Dict[str, float]:
        iterations = max(0, int(iterations))
        if not self.params.use_pose_ba or iterations == 0:
            self.last_stats = {"iterations": 0.0, "views": 0.0}
            return self.last_stats
        if gaussians is None or (int(gaussians.get_xyz.shape[0]) == 0 and chunk_prepare_callback is None):
            self.last_stats = {"iterations": 0.0, "views": 0.0}
            return self.last_stats
        if frames_to_optimize is None:
            frames_to_optimize = self.params.pose_ba_window
        optimizer, optimized_viewpoints = self.build_optimizer(
            viewpoints,
            current_window,
            frames_to_optimize,
            lr_scale=lr_scale,
        )
        if optimizer is None:
            self.last_stats = {"iterations": 0.0, "views": 0.0}
            return self.last_stats

        # Keep runtime-heavy imports lazy so config/optimizer unit tests do
        # not require the full CUDA/Open3D installation.
        from gaussian_splatting.gaussian_renderer import render
        from main.dynamic.dynamic_training import render_with_dynamic_state
        from utils.logging_utils import Log
        from utils.pose_utils import update_pose
        from utils.slam_utils import get_loss_mapping

        completed = 0
        skipped_nonfinite = 0
        last_mean_loss = float("nan")
        translation_steps = []
        rotation_steps_deg = []
        background_value = 1.0 if self.params.white_background else 0.0
        background = torch.full(
            (3,),
            background_value,
            dtype=gaussians.get_xyz.dtype,
            device=gaussians.get_xyz.device,
        )

        self._reset_pose_deltas(optimized_viewpoints)
        if torch.cuda.is_available():
            # BA can start immediately after a large backend/frontend IPC
            # clone. Return inactive cached blocks before rasterization so a
            # small allocation does not fail merely because of fragmentation.
            torch.cuda.empty_cache()
        with self._exposure_grad_mode(optimized_viewpoints):
            for _ in range(iterations):
                if chunk_prepare_callback is not None:
                    chunk_prepare_callback(optimized_viewpoints)
                optimizer.zero_grad(set_to_none=True)
                loss_sum = 0.0
                valid_loss_count = 0
                with self._fixed_gaussian_map(gaussians):
                    for viewpoint in optimized_viewpoints:
                        package = render_with_dynamic_state(render,
                            viewpoint, gaussians, pipeline_params, background, self.config)
                        if package is None:
                            continue
                        loss = get_loss_mapping(
                            self.config, package["render"], package["depth"],
                            viewpoint, package["opacity"],
                        )
                        if torch.isfinite(loss):
                            # Release each view's graph before the next view.
                            loss_sum += float(loss.detach().item())
                            valid_loss_count += 1
                            loss.backward()
                        del package, loss
                if valid_loss_count == 0:
                    skipped_nonfinite += 1
                    continue
                if not self._finite_optimizer_gradients(optimizer):
                    skipped_nonfinite += 1
                    optimizer.zero_grad(set_to_none=True)
                    self._reset_pose_deltas(optimized_viewpoints)
                    continue
                optimizer.step()

                finite_step = True
                for viewpoint in optimized_viewpoints:
                    if not (
                        torch.isfinite(viewpoint.cam_rot_delta).all()
                        and torch.isfinite(viewpoint.cam_trans_delta).all()
                    ):
                        finite_step = False
                        break
                if not finite_step:
                    skipped_nonfinite += 1
                    self._reset_pose_deltas(optimized_viewpoints)
                    continue

                # Match the original MonoGS backend: commit each incremental
                # pose outside autograd.  Keeping this write in the graph makes
                # the next render reuse graph-attached R/T tensors; the CUDA
                # rasterizer then trips PyTorch's version check around the
                # camera-center matrix inverse.
                with torch.no_grad():
                    for viewpoint in optimized_viewpoints:
                        translation_steps.append(
                            float(viewpoint.cam_trans_delta.norm().item())
                        )
                        rotation_steps_deg.append(
                            math.degrees(
                                float(viewpoint.cam_rot_delta.norm().item())
                            )
                        )
                        update_pose(
                            viewpoint,
                            source=f"mapping_pose_ba_{reason}",
                        )
                completed += 1
                last_mean_loss = loss_sum / valid_loss_count

        stats = {
            "iterations": float(completed),
            "views": float(len(optimized_viewpoints)),
            "loss": float(last_mean_loss),
            "mean_translation_step": float(
                sum(translation_steps) / max(1, len(translation_steps))
            ),
            "mean_rotation_step_deg": float(
                sum(rotation_steps_deg) / max(1, len(rotation_steps_deg))
            ),
            "skipped_nonfinite": float(skipped_nonfinite),
        }
        self.last_stats = stats
        Log(
            "Local pose BA: "
            f"reason={reason}, iterations={completed}/{iterations}, "
            f"views={len(optimized_viewpoints)}, loss={last_mean_loss:.6f}, "
            f"mean_dt={stats['mean_translation_step']:.6f}m, "
            f"mean_dr={stats['mean_rotation_step_deg']:.6f}deg, "
            f"skipped={skipped_nonfinite}",
            tag="Mapping",
        )
        return stats
