"""Configuration and legacy opacity updates for online sky cleanup."""

from collections import deque
from copy import copy
import json
import math

import torch


def sky_settings(config):
    return ((config.get("Backend") or {}).get("Mapping") or {}).get(
        "online_sky_cleanup") or {}


def online_sky_enabled(config):
    return sky_settings(config).get("enabled", False) is True


def semantic_sky_enabled(config):
    return online_sky_enabled(config) and sky_settings(config).get("strategy") == "semantic_free_space"


def semantic_sky_settings(config):
    if not semantic_sky_enabled(config):
        return None
    options = sky_settings(config)
    settings = {
        "free_space_weight": float(options.get("free_space_weight", .35)),
        "non_sky_rim_weight": float(options.get("non_sky_rim_weight", 2.)),
        "non_sky_full_weight": float(options.get("non_sky_full_weight", 0.)),
        "non_sky_exterior_rgb_weight": float(options.get("non_sky_exterior_rgb_weight", 0.)),
        "non_sky_exterior_min_alpha": float(options.get("non_sky_exterior_min_alpha", .9)),
        "non_sky_exterior_sky_margin_down_px": options.get("non_sky_exterior_sky_margin_down_px", 0),
        "free_space_target_transmittance": float(options.get("free_space_target_transmittance", .97)),
        "sky_boundary_px": options.get("sky_boundary_px", 1),
        "non_sky_rim_px": options.get("non_sky_rim_px", 5),
        "veto_measured_lidar": options.get("veto_measured_lidar", True),
    }
    for name in ("free_space_weight", "non_sky_rim_weight", "non_sky_full_weight",
                 "non_sky_exterior_rgb_weight"):
        if not math.isfinite(settings[name]) or settings[name] < 0:
            raise ValueError(f"online_sky_cleanup.{name} must be finite and nonnegative")
    if not 0 < settings["free_space_target_transmittance"] <= 1:
        raise ValueError("online_sky_cleanup.free_space_target_transmittance must be in (0, 1]")
    if not 0 <= settings["non_sky_exterior_min_alpha"] <= 1:
        raise ValueError("online_sky_cleanup.non_sky_exterior_min_alpha must be in [0, 1]")
    for name in ("sky_boundary_px", "non_sky_rim_px", "non_sky_exterior_sky_margin_down_px"):
        if type(settings[name]) is not int or settings[name] < 0:
            raise ValueError(f"online_sky_cleanup.{name} must be a nonnegative integer")
    if type(settings["veto_measured_lidar"]) is not bool:
        raise ValueError("online_sky_cleanup.veto_measured_lidar must be true or false")
    return settings


def validate_online_sky(config):
    if not online_sky_enabled(config):
        return
    backend = str((config.get("Backend") or {}).get("type", "gaussian_mapping")).strip().lower()
    if backend != "gaussian_mapping":
        raise ValueError("online_sky_cleanup requires Backend.type=gaussian_mapping")
    settings = sky_settings(config)
    strategy = settings.get("strategy", "opacity")
    if strategy == "semantic_free_space":
        semantic_sky_settings(config)
        return
    if strategy != "opacity":
        raise ValueError("online_sky_cleanup.strategy must be opacity or semantic_free_space")
    training = config.get("Training", {})
    if training.get("use_gaussian_chunk_cache") or training.get("use_gaussian_cpu_archive"):
        raise ValueError("online_sky_cleanup requires a resident Gaussian map")
    if int(settings.get("steps_per_keyframe", 8)) < 1:
        raise ValueError("online_sky_cleanup.steps_per_keyframe must be positive")
    if int(settings.get("history_keyframes", 3)) < 1:
        raise ValueError("online_sky_cleanup.history_keyframes must be positive")
    if not 0 < float(settings.get("step_size", .35)) <= 1:
        raise ValueError("online_sky_cleanup.step_size must be in (0, 1]")


def _attenuated_logits(raw, scale):
    # Preserve exact logits for rows that have received no sky gradient.
    alpha = (raw.sigmoid() * scale).clamp(1e-8, 1 - 1e-7)
    return torch.where(scale < 1, torch.logit(alpha), raw)


@torch.no_grad()
def sky_inference_map(model):
    """Apply the online opacity to a private render/export model at the same row indices."""
    scale = getattr(model, "_online_sky_scale", None)
    if scale is None:
        return model
    snapshot = copy(model)
    snapshot._opacity = _attenuated_logits(model._opacity.detach(), scale)
    del snapshot._online_sky_scale
    return snapshot


class OnlineSkyCleanup:
    def __init__(self, config):
        settings = sky_settings(config)
        self.config = config
        self._legacy_opacity = not semantic_sky_enabled(config)
        self.history = deque(maxlen=int(settings.get("history_keyframes", 3)))
        self.steps = int(settings.get("steps_per_keyframe", 8))
        self.step_size = float(settings.get("step_size", .35))
        self.loss_roi = bool(settings.get("loss_roi", False))

    def observe(self, uid, mask):
        if not self._legacy_opacity:
            return
        if mask is not None and mask.any():
            mask = torch.as_tensor(mask, dtype=torch.bool)
            roi = None
            if self.loss_roi and mask.ndim == 2:
                import cv2
                import numpy as np

                x, y, width, height = cv2.boundingRect(
                    np.ascontiguousarray(mask.detach().cpu().numpy(), dtype=np.uint8)
                )
                roi = (x, y, x + width, y + height)
            self.history.append((int(uid), mask, roi))

    @torch.enable_grad()
    def update(self, model, viewpoints, pipeline, background, prepare_view=None):
        if not self._legacy_opacity:
            return
        from gaussian_splatting.gaussian_renderer import render as native_render, render_fixed_camera
        from utils.logging_utils import Log

        from main.dynamic.dynamic_training import dynamic_render_context
        from main.mapping.mapping_loss import _sky_optical_loss
        from main.lio.lio_mapping_guard import decision

        views = [(viewpoints[uid], mask, roi) for uid, mask, roi in reversed(self.history)
                 if uid in viewpoints and decision(self.config, viewpoints[uid])["allowed"]]
        if not views or not model._opacity.numel():
            return
        raw = model._opacity.detach()
        base_alpha = raw.sigmoid()
        initial = getattr(model, "_online_sky_scale", None)
        if initial is None:
            initial = torch.ones_like(raw)
        scale = initial.clone()
        static = ~model.dygs.to(device=raw.device, dtype=torch.bool).reshape(-1, 1)
        render_model = copy(model)
        views = [(view, mask.to(raw.device), roi) for view, mask, roi in views]
        supports_loss_roi = self.loss_roi and getattr(native_render, "supports_loss_roi", False)

        def render(view, logits, mask, roi):
            if prepare_view is not None:
                prepare_view(view)
            render_model._opacity = logits
            with dynamic_render_context(render_model, view, self.config):
                # Only sky pixels contribute to the loss and diagnostics. The native
                # renderer retains every occluder in the tiles containing those pixels.
                if supports_loss_roi and roi is not None and mask.shape == (
                    int(view.image_height), int(view.image_width)
                ):
                    return render_fixed_camera(
                        view, render_model, pipeline, background, loss_roi=roi
                    )
                return render_fixed_camera(view, render_model, pipeline, background)

        def sky_alpha(package, mask):
            if package is None:
                return raw.new_zeros(mask.shape)
            return package["render_alpha"].reshape(mask.shape)

        before = None
        for step in range(self.steps):
            # Revisit the newest observation more often, while using a bounded
            # FIFO of earlier keyframes to supervise recently seen regions.
            index = (1 + step // 2) % len(views) if step % 2 else 0
            view, mask, roi = views[index]
            leaf = scale.detach().requires_grad_()
            # The unconstrained derivative at scale=1 is needed on the first
            # visit. Use a straight-through value for bit-exact unsuppressed rows.
            alpha = (base_alpha * leaf).clamp(1e-8, 1 - 1e-7)
            logits = torch.logit(alpha)
            logits = torch.where(leaf == 1, raw + (logits - logits.detach()), logits)
            package = render(view, logits, mask, roi)
            alpha = sky_alpha(package, mask)
            if before is None:
                before = alpha.detach()[mask]
            if not alpha.requires_grad:
                continue
            loss, _, _ = _sky_optical_loss(alpha, mask, target_transmittance=1.0)
            gradient, = torch.autograd.grad(loss, leaf)
            with torch.no_grad():
                affected = static & torch.isfinite(gradient) & (gradient > 0)
                scale = (scale - affected * self.step_size).clamp_min_(0)

        with torch.no_grad():
            model._online_sky_scale = scale
            latest, mask, roi = views[0]
            changed = int((scale < initial).sum())
            after = before
            if changed:
                package = render(latest, _attenuated_logits(raw, scale), mask, roi)
                after = sky_alpha(package, mask)[mask]
            report = dict(frame=int(latest.uid), views=len(views), steps=self.steps,
                          rows_suppressed=changed, sky_pixels=int(before.numel()),
                          occupied_before=int(before.count_nonzero()),
                          occupied_after=int(after.count_nonzero()),
                          mean_alpha_before=float(before.mean()), mean_alpha_after=float(after.mean()))
        Log("OnlineSky " + json.dumps(report, separators=(",", ":")), tag="Mapping")
        return report
