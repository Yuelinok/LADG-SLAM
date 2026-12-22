"""Post-update diagnostics and optional checkpoint protection after optimization.

Each sampled frame freezes its GT masks, measures the initial state and actual
completed update counts, and reports the accepted output separately from the
pre-validation optimization curve. Pose displacement is not ground-truth error.
"""
import json
import copy
import math
import time
from collections import deque

import numpy as np
import torch

from tracking.tracking_checkpoint_guard import (eligible,guard_policy,restore_state,save_state,select_restoration,
    adaptive_policy,AdaptiveCheckpointGuard,pose_evidence,scale_learning_rates)
from tracking.tracking_lidar_validation import camera_w2c as camera_pose

_UNSET=object()


def shadow_policy(config):
    window = max(2, int(config.get("tracking_convergence_shadow_window", 10)))
    return dict(
        enabled=bool(config.get("tracking_convergence_shadow_enabled", False)),
        min_steps=max(2 * window, int(config.get("tracking_convergence_shadow_min_steps", 40))),
        window=window,
        loss_relative=max(0., float(config.get("tracking_convergence_shadow_loss_relative", .002))),
        loss_span_relative=max(0., float(config.get("tracking_convergence_shadow_loss_span_relative", .01))),
        translation_m=max(0., float(config.get("tracking_convergence_shadow_translation_m", .001))),
        rotation_deg=max(0., float(config.get("tracking_convergence_shadow_rotation_deg", .01))),
    )


def assess_shadow(policy, step, updates, point):
    """Observe two consecutive loss windows and every update in the last window.

    Losses are pre-update training objectives; translation/rotation are the SE3
    tangent updates captured AFTER Adam and BEFORE update_pose resets them.
    This returns a diagnostic decision only, never a production stop signal.
    """
    result = dict(mode="shadow", would_stop=False, reasons=[])
    window = policy["window"]
    if step < policy["min_steps"]:
        result["reasons"] = ["before_min_steps"]
        return result
    values = np.asarray(updates, dtype=np.float64)
    if values.shape != (2 * window, 7):
        result["reasons"] = ["insufficient_update_history"]
        return result
    if not np.isfinite(values).all():
        result["reasons"] = ["nonfinite_update_history"]
        return result
    previous, recent = values[:window, 0], values[window:, 0]
    previous_mean, recent_mean = float(previous.mean()), float(recent.mean())
    change = (previous_mean - recent_mean) / max(abs(previous_mean), 1e-12)
    span = float(np.ptp(recent)) / max(abs(recent_mean), 1e-12)
    translation = np.linalg.norm(values[window:, 1:4], axis=1)
    rotation = np.rad2deg(np.linalg.norm(values[window:, 4:7], axis=1))
    loss_stable = abs(change) <= policy["loss_relative"] and span <= policy["loss_span_relative"]
    pose_stable = bool(translation.max() <= policy["translation_m"]
                       and rotation.max() <= policy["rotation_deg"])
    geometry = point.get("lidar_validation", {})
    geometry_passed = geometry.get("accepted") is True
    result.update(window=window, previous_loss_mean=previous_mean, recent_loss_mean=recent_mean,
                  loss_relative_change=change, recent_loss_relative_span=span,
                  translation_update_max_m=float(translation.max()),
                  rotation_update_max_deg=float(rotation.max()),
                  loss_stable=bool(loss_stable), pose_stable=pose_stable,
                  geometry_passed=geometry_passed)
    if not point.get("valid"):
        result["reasons"].append("invalid_checkpoint")
    if not loss_stable:
        result["reasons"].append("loss_not_stable")
    if not pose_stable:
        result["reasons"].append("pose_not_stable")
    if not geometry_passed:
        result["reasons"].append("geometry_" + geometry.get("reason", "unavailable"))
    result["would_stop"] = not result["reasons"]
    return result


def _clean(value):
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def emit(record):
    # Rich wrapping would break streaming JSON readers.
    print("Frontend: TrackingConvergence " + json.dumps(
        _clean(record), allow_nan=False, separators=(",", ":")), flush=True)


def emit_guard(record, config=None):
    if not (config or {}).get("tracking_checkpoint_guard_log", True):
        # Quiet normal frames only. Retained recovery, actual rejection and
        # errors stay visible without serializing every checkpoint metric.
        geometry = (record.get("accepted") or {}).get("lidar_validation") or {}
        adaptive=record.get('adaptive_checkpoint')or{}
        adaptation=any(x.get('action')in('reduce_lr','stop')for x in adaptive.get('decisions',[]))
        exceptional = (record.get("applied") or record.get("errors") or record.get("error")
                       or adaptation
                       or record.get("subsequent_rejection_reason")
                       or geometry.get("accepted") is False
                       or record.get("reason") in {"missing_final_checkpoint", "restore_failed", "not_evaluated"})
        if not exceptional:
            return
        record = {k: record.get(k) for k in (
            "schema", "frame", "completed_steps", "reason", "applied", "retained",
            "selected_step", "accepted_source_step", "subsequent_rejection_reason", "error", "errors",
            'stop_reason','budget','adaptive_checkpoint')}
        if geometry:
            record["accepted_lidar_validation"] = {k: geometry.get(k) for k in ("accepted", "reason")}
    print("Frontend: TrackingCheckpointGuard " + json.dumps(
        _clean(record), allow_nan=False, separators=(",", ":")), flush=True)


def pose_difference(initial, current):
    a, b = np.asarray(initial), np.asarray(current)
    if np.array_equal(a, b):
        return 0.0, 0.0
    center_a, center_b = -a[:3, :3].T @ a[:3, 3], -b[:3, :3].T @ b[:3, 3]
    relative = a[:3, :3] @ b[:3, :3].T
    cosine = (np.trace(relative) - 1.0) * 0.5
    sine = np.linalg.norm([relative[2, 1] - relative[1, 2], relative[0, 2] - relative[2, 0],
                           relative[1, 0] - relative[0, 1]]) * 0.5
    return float(np.linalg.norm(center_b - center_a)), float(np.rad2deg(np.arctan2(sine, cosine)))


@torch.no_grad()
def fixed_masks(config, view):
    from utils.slam_utils import (
        _get_supervision_depth, _use_lidar_depth_supervision, _rgb_valid_mask,
        _static_dynamic_mask, _combine_masks,
    )
    image = view.original_image.detach()
    shape = (1, *image.shape[-2:])
    depth, used_lidar = _get_supervision_depth(
        view, image.device, prefer_lidar=_use_lidar_depth_supervision(config))
    static = _static_dynamic_mask(config, view, shape, "tracking", image.device)
    extra = _combine_masks(shape, getattr(view, "grad_mask", None), static)
    rgb = _rgb_valid_mask(config, image, shape, gt_depth=depth, extra_mask=extra)
    rgb = rgb & torch.isfinite(image).all(dim=0, keepdim=True)
    depth_mask = None
    if depth is not None:
        depth = depth.detach()
        depth_mask = torch.isfinite(depth) & (depth > 0.01)
        if static is not None:
            depth_mask &= static
    return image, depth, rgb.detach().clone(), depth_mask, used_lidar


@torch.no_grad()
def image_metrics(package, view, masks):
    gt, gt_depth, rgb_mask, depth_mask, _ = masks
    image, depth, alpha = (package[k].detach() for k in ("render", "depth", "opacity"))
    corrected = torch.exp(view.exposure_a.detach()) * image + view.exposure_b.detach()
    rgb_count = int(rgb_mask.sum().item())
    metrics = dict(valid_rgb_pixels=rgb_count, valid_depth_pixels=0,
                   rgb_mse=None, rgb_l1=None, psnr_db=None, raw_rgb_mse=None,
                   coverage=None, depth_l1_m=None, depth_invalid_fraction=None)
    if rgb_count:
        # Fixed denominators: disappearing coverage must not improve the score.
        error = (corrected - gt)[:, rgb_mask[0]]
        mse = float(error.square().mean().item())
        metrics.update(rgb_mse=mse, rgb_l1=float(error.abs().mean().item()),
                       psnr_db=-10.0 * math.log10(max(mse, 1e-12)) if math.isfinite(mse) else None,
                       raw_rgb_mse=float((image - gt)[:, rgb_mask[0]].square().mean().item()),
                       coverage=float((alpha[rgb_mask] >= 0.8).float().mean().item()))
    if depth_mask is not None:
        count = int(depth_mask.sum().item())
        metrics["valid_depth_pixels"] = count
        if count:
            valid = depth_mask & torch.isfinite(depth) & (depth > 0)
            predicted = int(valid.sum().item())
            metrics["depth_invalid_fraction"] = 1.0 - predicted / count
            if predicted:
                metrics["depth_l1_m"] = float((depth[valid] - gt_depth[valid]).abs().mean().item())
    return metrics


class TrackingConvergenceProbe:
    def __init__(self, owner, view, budget, used_lio, diagnostic=True, protection=False,
                 lidar_reference=None):
        cfg = owner.config["Training"]
        self.owner, self.view = owner, view
        self.diagnostic, self.protection = diagnostic, protection
        self.guard_policy = guard_policy(cfg)
        self.adaptive_policy=adaptive_policy(cfg)
        self.adaptive_enabled=bool(self.adaptive_policy['enabled']and not getattr(owner,'use_oxts_pose',False))
        self.adaptive_controller=AdaptiveCheckpointGuard(self.adaptive_policy)if self.adaptive_enabled else None
        self.adaptive_decisions={}
        if self.adaptive_enabled:
            self.guard_policy['min_step']=min(self.guard_policy['min_step'],self.adaptive_policy['min_step'])
            self.guard_policy['steps']=sorted(set(self.guard_policy['steps'])|set(self.adaptive_policy['steps']))
        self.saved_states = {}
        self.restored_state = None
        self.deferred_geometry_checks = 0
        self.guard_ms = 0.0
        self.guard_result = dict(enabled=protection, applied=False, reason="disabled" if not protection else "not_evaluated")
        diagnostic_steps = cfg.get("tracking_convergence_steps", [5, 10, 20, 40, 60, 80, 100]) if diagnostic else []
        protection_steps = self.guard_policy["steps"] if protection else []
        self.steps = sorted({int(s) for s in [*diagnostic_steps, *protection_steps] if int(s) > 0})
        self.policy = shadow_policy(cfg)
        self.policy["enabled"] = self.policy["enabled"] and diagnostic
        self.updates = deque(maxlen=2 * self.policy["window"])
        self.update_trace_host_ms = 0.0
        self.pending_trace_host_ms = 0.0
        self.geometry_enabled = protection or bool(cfg.get("tracking_convergence_lidar_validation", False))
        self.geometry_initialized = lidar_reference is not None
        self.geometry_snapshot, self.geometry_reason = lidar_reference or (None, "disabled")
        self.geometry_ms = 0.0
        self.sync_cuda = diagnostic and bool(cfg.get("tracking_convergence_cuda_sync", True)) and view.R.is_cuda
        self.samples = []
        self.errors = []
        self.active_ms = 0.0
        self.diagnostic_ms = 0.0
        self.subset_setup_ms = 0.0
        self.work_started = None
        self.masks = None
        self.initial_pose = None
        self.candidate = None
        self._restored_package=None
        self._evaluated_package=None;self._evaluated_state=None;self.final_render_package=None
        self.record = dict(schema=4, frame=int(view.uid), timestamp=getattr(view, "timestamp", None), budget=int(budget),
                           requested_steps=self.steps, used_lio=bool(used_lio),
                           map_version=int(getattr(owner, "_frontend_gaussian_sync_version", -1)),
                           lio_fitness=float(getattr(owner, "_last_lio_icp_fitness", float("nan"))),
                           lio_rmse_m=float(getattr(owner, "_last_lio_icp_rmse", float("nan"))),
                           timing_mode="cuda_completed" if self.sync_cuda else "host_only",
                           metric_region="fixed_gt_tracking_mask", pose_error_reference=None,
                           shadow_policy=self.policy)
        # The adaptive loop supplies its already-rendered initial package.
        # Legacy/off keeps the established eager baseline and exact call order.
        if not self.adaptive_enabled:self.capture(0)

    def _sync(self):
        if self.sync_cuda:
            torch.cuda.synchronize(self.view.R.device)

    def _pause(self):
        self._sync()
        now = time.perf_counter()
        if self.work_started is not None:
            self.active_ms += max(0., (now - self.work_started) * 1000.0 - self.pending_trace_host_ms)
        self.pending_trace_host_ms = 0.0
        self.work_started = None
        return now

    def observe_update(self, step, loss):
        if not self.policy["enabled"]:
            return
        started = time.perf_counter()
        # cat owns the values before update_pose zeros the parameter storage.
        # Keep them on device; transfer once per checkpoint, not each iteration.
        values = torch.cat((loss.detach().reshape(1),
                            self.view.cam_trans_delta.detach().reshape(3),
                            self.view.cam_rot_delta.detach().reshape(3)))
        self.updates.append((int(step), values))
        elapsed = (time.perf_counter() - started) * 1000.0
        self.update_trace_host_ms += elapsed
        self.pending_trace_host_ms += elapsed
        self.diagnostic_ms += elapsed

    def _geometry(self, pose, step):
        if not self.geometry_enabled:
            return dict(accepted=False, reason="disabled", before=None, after=None)
        started = time.perf_counter()
        try:
            validator = getattr(self.owner, "_tracking_lidar_validator", None)
            if validator is None:
                return dict(accepted=False, reason="validator_unavailable", before=None, after=None)
            if not self.geometry_initialized:
                self.geometry_initialized = True
                cameras = getattr(self.owner, "cameras", {})
                poses = {uid: self.owner._camera_to_T_w_c_np(cameras[uid])
                         for uid in validator.scans if uid < int(self.view.uid) and uid in cameras}
                self.geometry_snapshot, self.geometry_reason = validator.prepare(
                    self.view, self.initial_pose,
                    getattr(getattr(self.owner, "dataset", None), "lidar_extrinsic", None),
                    poses, diagnostic=True, checkpoint_guard=self.protection)
            if "lidar_reference" not in self.record:
                snapshot = self.geometry_snapshot
                self.record["lidar_reference"] = dict(
                    kind="frozen_raw_lidar_history", history_ids=[] if snapshot is None else list(snapshot.history_ids),
                    source_points=0 if snapshot is None else len(snapshot.source),
                    target_points=0 if snapshot is None else len(snapshot.target),
                    options={k: v for k, v in validator.config.items()
                             if k.startswith("gaussian_tracking_lidar_validation_")})
            return validator.check(self.geometry_snapshot, pose, self.geometry_reason)
        except Exception as exc:
            if self.geometry_snapshot is None:
                self.geometry_reason = "evaluation_error"
            self.errors.append(dict(step=int(step), stage="lidar_validation", error=f"{type(exc).__name__}: {exc}"))
            return dict(accepted=False, reason="evaluation_error", before=None, after=None)
        finally:
            self.geometry_ms += (time.perf_counter() - started) * 1000.0

    def _shadow(self, step, point):
        expected = list(range(step - 2 * self.policy["window"] + 1, step + 1))
        updates = []
        if [s for s, _ in self.updates] == expected:
            updates = torch.stack([v for _, v in self.updates]).cpu().numpy()
        return assess_shadow(self.policy, step, updates, point)

    @torch.no_grad()
    def _evaluate(self, step,package=_UNSET):
        # Direct render avoids touching the frontend's output package, visibility
        # remapping or first-render diagnostics. The normal subset selector still
        # applies its usual map/frame/version invalidation policy.
        from utils.slam_utils import get_loss_tracking
        setup_started = time.perf_counter()
        supplied=package is not _UNSET
        if not supplied and not self.adaptive_enabled:
            from gaussian_splatting.gaussian_renderer import render
        model = None if supplied or self.adaptive_enabled else self.owner._tracking_render_gaussians(self.view)
        if step == 0 and self.initial_pose is None and not supplied:
            # The baseline may populate the normal subset cache. Charge that
            # first preparation to tracking instead of hiding it as probe cost.
            self._sync()
            self.subset_setup_ms = (time.perf_counter() - setup_started) * 1000.0
            self.active_ms += self.subset_setup_ms
        pose_guard = getattr(self.view, "_tracking_pose_guard", None)
        if supplied:
            pass
        elif pose_guard is not None or self.adaptive_enabled:
            # Reuse this evaluated image for the accepted output. The normal
            # wrapper preserves the row ordering needed by keyframe visibility.
            package = self.owner._render_tracking_viewpoint(self.view, remap_visibility=False)
        else:
            package = None if model is None else render(
                self.view, model, self.owner.pipeline_params, self.owner.background)
        if self.adaptive_enabled:
            self._evaluated_package=None if package is None else {
                key:value.detach()if torch.is_tensor(value)else value for key,value in package.items()}
            self._evaluated_state=save_state(self.view)
        pose = camera_pose(self.view)
        if self.initial_pose is None:
            self.initial_pose = pose.copy()
        translation, rotation = pose_difference(self.initial_pose, pose)
        point = dict(step=int(step), tracking_ms=self.active_ms,
                     w2c=pose.tolist(), translation_from_initial_m=translation,
                     rotation_from_initial_deg=rotation,
                     exposure_a=float(self.view.exposure_a.detach().item()),
                     exposure_b=float(self.view.exposure_b.detach().item()),
                     render_points=(len(package['n_touched'])if (supplied or self.adaptive_enabled) and package is not None and 'n_touched'in package
                                    else None if supplied or self.adaptive_enabled else 0 if model is None else int(len(model._xyz))))
        if pose_guard is not None:
            point["tracking_pose_validation"] = pose_guard.evaluate(package, pose)
        if package is None:
            point.update(valid=False, reason="render_failed")
            return point
        if self.masks is None:
            self.masks = fixed_masks(self.owner.config, self.view)
            self.record["depth_source"] = "lidar" if self.masks[-1] else "camera_depth"
        reconstruction = get_loss_tracking(
            self.owner.config, package["render"], package["depth"], package["opacity"], self.view)
        prior = self.owner._lidar_icp_tracking_prior_loss(self.view)
        prior_value = 0.0 if prior is None else float(prior.detach().item())
        reconstruction_value = float(reconstruction.detach().item())
        point.update(image_metrics(package, self.view, self.masks))
        point.update(loss_reconstruction=reconstruction_value, loss_prior=prior_value,
                     loss_total=reconstruction_value + prior_value)
        point["valid"] = bool(point["valid_rgb_pixels"] and math.isfinite(point["loss_total"])
                              and point["rgb_mse"] is not None and math.isfinite(point["rgb_mse"]))
        if not point["valid"]:
            point["reason"] = "invalid_metrics"
        # Detailed curves retain all checks. For ordinary protected frames,
        # score candidate geometry only if its image metrics could cause a
        # restoration. The final pose is always checked in end_optimization.
        point["lidar_validation"] = (self._geometry(pose, step) if self.diagnostic or step == 0 or self.geometry_snapshot is None
                                     else dict(accepted=None, reason="deferred", before=None, after=None))
        if self.diagnostic:
            # Reference failures must never alter checkpoint selection/tracking.
            try:
                from main.evaluation.trajectory_reference import checkpoint_errors
                reference, errors = checkpoint_errors(self.owner, self.view, pose)
                self.record["pose_error_reference"] = reference
                point.update(errors)
            except Exception as exc:
                self.record["pose_error_reference"] = dict(available=False, error=str(exc))
        return point

    def capture(self, step,package=_UNSET):
        started = self._pause()
        setup_before = self.subset_setup_ms
        try:
            point = self._evaluate(step)if package is _UNSET else self._evaluate(step,package=package)
            if self.policy["enabled"]:
                point["shadow"] = self._shadow(step, point)
            self.samples.append(point)
            if self.protection and int(step) in self.guard_policy["steps"] and eligible(point, self.guard_policy, require_geometry=False):
                self.saved_states[int(step)] = save_state(self.view)
            return point
        except Exception as exc:
            self.errors.append(dict(step=int(step), error=f"{type(exc).__name__}: {exc}"))
        finally:
            self._sync()
            finished = time.perf_counter()
            self.diagnostic_ms += max(0., (finished - started) * 1000.0
                                      - (self.subset_setup_ms - setup_before))
            self.work_started = finished

    def observe_checkpoint(self,step,package,optimizer):
        """Consume a CURRENT pre-backward render at completed-update count step.

        No pose/Adam restoration occurs here. Only future per-frame learning
        rates may shrink. The existing post-optimization guards remain final.
        """
        if not self.adaptive_enabled:return dict(action='continue',stop=False,reason='disabled',lr_scale=1.)
        step=int(step)
        control_due=step==0 or step in self.adaptive_policy['steps']
        if not control_due and step not in self.steps:
            return dict(action='continue',stop=False,reason='not_due',lr_scale=1.)
        if step in self.adaptive_decisions:
            previous=self.adaptive_decisions[step]
            return dict(copy.deepcopy(previous),action='cached',original_action=previous['action'],lr_scale=1.,repeated=True)
        point=self.capture(step,package=package)
        if not control_due:
            result=dict(action='continue',stop=False,reason='diagnostic_only_checkpoint',lr_scale=1.,step=step)
            self.adaptive_decisions[step]=copy.deepcopy(result);return result
        if point is None:point=dict(step=step,valid=False)
        baseline=next((p for p in self.samples if p['step']==0),None)
        pose_available=pose_evidence(point)['available']and baseline is not None and pose_evidence(baseline)['available']
        if (not pose_available and point.get('lidar_validation',{}).get('reason')=='deferred'):
            # Reuse the frozen snapshot and exact-pose score cache. No render.
            point['lidar_validation']=self._geometry(point['w2c'],step)
        result=self.adaptive_controller.observe(point)
        if result['action']=='reduce_lr':
            try:result['learning_rates']=scale_learning_rates(optimizer,result['lr_scale'])
            except Exception as error:
                self.adaptive_controller.disabled=True
                self.errors.append(dict(step=step,stage='adaptive_learning_rate',error=f'{type(error).__name__}: {error}'))
                result.update(action='continue',stop=False,reason='adaptive_learning_rate_failed',lr_scale=1.)
        self.adaptive_decisions[step]=copy.deepcopy(result)
        return result

    def after_step(self, step):
        if step in self.steps:
            self.capture(step)

    def end_optimization(self, completed, reason):
        same_evaluated=(self._evaluated_state is not None and all(torch.equal(a,b)for a,b in
            zip(save_state(self.view),self._evaluated_state)))if self.adaptive_enabled else True
        if not self.samples or self.samples[-1]["step"] != completed or not same_evaluated:
            self.capture(completed)
        if self.adaptive_enabled:self.final_render_package=self._evaluated_package
        self._pause()
        self.record.update(completed_steps=int(completed), stop_reason=reason,
                           tracking_ms=self.active_ms)
        self.candidate = self.samples[-1] if self.samples else None
        if self.candidate is not None and self.candidate.get("lidar_validation", {}).get("reason") == "deferred":
            started = time.perf_counter()
            self.candidate["lidar_validation"] = self._geometry(self.candidate["w2c"], completed)
            self.diagnostic_ms += (time.perf_counter() - started) * 1000.0

    @torch.no_grad()
    def protect_output(self):
        """Return a fresh normal-renderer package only after a successful restore.

        The caller then runs its original LiDAR/rotation acceptance gates,
        synchronizes the final camera into LIO and expands visibility once at
        final output. Nothing changes iteration count.
        """
        if not self.protection:
            return None
        started = time.perf_counter()
        evaluation_ms = 0.0
        original_state = None
        try:
            final = self.candidate
            if final is None or final.get("step") != self.record["completed_steps"]:
                self.guard_result = dict(enabled=True, applied=False, reason="missing_final_checkpoint")
                return None
            available = [p for p in self.samples if p["step"] in self.saved_states]
            initial = next((p for p in self.samples if p["step"] == 0), None)
            while True:
                # A provisional pass only schedules a check; it never certifies
                # a pose. Failed candidates are excluded on the next pass.
                provisional = [dict(p, lidar_validation=dict(accepted=True, reason="pending"))
                               if p.get("lidar_validation", {}).get("reason") == "deferred" else p
                               for p in available]
                decision = select_restoration(provisional, final, self.guard_policy, initial)
                if decision["reason"] != "restore_checkpoint":
                    break
                chosen = next(p for p in available if p["step"] == decision["selected_step"])
                if chosen["lidar_validation"].get("reason") != "deferred":
                    break
                check_started = time.perf_counter()
                chosen["lidar_validation"] = self._geometry(chosen["w2c"], chosen["step"])
                self.deferred_geometry_checks += 1
                evaluation_ms += (time.perf_counter() - check_started) * 1000.0
            if decision.get("selected_step") is not None:
                decision["selected"] = next(p for p in available if p["step"] == decision["selected_step"])
            self.guard_result = dict(enabled=True, **decision)
            if self.guard_result["reason"] != "restore_checkpoint":
                return None
            original_state = save_state(self.view)
            restore_state(self.view, self.saved_states[self.guard_result["selected_step"]])
            package = self.owner._render_tracking_viewpoint(self.view, remap_visibility=False)
            if package is None or package.get("render_failed", False):
                raise RuntimeError("restored checkpoint render failed")
            if not all(bool(torch.isfinite(package[k]).all()) for k in ("render", "depth", "opacity")):
                raise RuntimeError("restored checkpoint render is nonfinite")
            self.guard_result.update(applied=True, reason="restored_checkpoint")
            # update_RT sanitizes R with SVD. Track the state actually restored,
            # not bitwise equality against the pre-sanitization checkpoint.
            self.restored_state = save_state(self.view)
            if self.adaptive_enabled:
                self._restored_package={key:value.detach()if torch.is_tensor(value)else value for key,value in package.items()}
                self.final_render_package=self._restored_package
            pose_guard = getattr(self.view, "_tracking_pose_guard", None)
            if pose_guard is not None:
                pose_guard.evaluate(package, camera_pose(self.view))
            translation, rotation = pose_difference(self.guard_result["selected"]["w2c"], camera_pose(self.view))
            self.guard_result.update(restore_translation_error_m=translation, restore_rotation_error_deg=rotation)
            return package
        except Exception as exc:
            # Preserve the pre-protection result if restoration/rendering fails.
            # An inability to restore that original state must propagate.
            if original_state is not None:
                restore_state(self.view, original_state)
            self.guard_result.update(applied=False, reason="restore_failed", error=f"{type(exc).__name__}: {exc}")
            self.errors.append(dict(stage="checkpoint_guard", error=self.guard_result["error"]))
            return None
        finally:
            self.diagnostic_ms += evaluation_ms
            self.guard_ms += max(0., (time.perf_counter() - started) * 1000.0 - evaluation_ms)

    def finish(self, rejection_reason=None):
        started = time.perf_counter()
        try:
            pose = camera_pose(self.view)
            same = self.candidate is not None and np.array_equal(pose, self.candidate["w2c"])
            if same:
                same = (float(self.view.exposure_a.detach().item()) == self.candidate["exposure_a"]
                        and float(self.view.exposure_b.detach().item()) == self.candidate["exposure_b"])
            restored_same=(self.adaptive_enabled and self._restored_package is not None and self.restored_state is not None
                and all(torch.equal(a,b)for a,b in zip(save_state(self.view),self.restored_state)))
            accepted = (self.candidate if same else
                self._evaluate(self.record['completed_steps'],package=self._restored_package)if restored_same
                else self._evaluate(self.record["completed_steps"]))
            if accepted is not None and accepted.get("lidar_validation", {}).get("reason") == "deferred":
                accepted["lidar_validation"] = self._geometry(pose, self.record["completed_steps"])
            self.record.update(output_changed_by_guard=not same, rejection_reason=rejection_reason,
                               accepted_output=accepted)
            if self.protection:
                selected = self.guard_result.get("selected")
                retained = bool(self.guard_result.get("applied") and self.restored_state is not None
                                and rejection_reason is None and all(torch.equal(a, b) for a, b in
                                zip(save_state(self.view), self.restored_state)))
                self.guard_result.update(retained=retained, subsequent_rejection_reason=rejection_reason)
                self.record["accepted_output_source_step"] = selected["step"] if retained else (
                    self.record["completed_steps"] if same else None)
        except Exception as exc:
            self.errors.append(dict(stage="accepted_output", error=f"{type(exc).__name__}: {exc}"))
        self._sync()
        self.diagnostic_ms += (time.perf_counter() - started) * 1000.0
        self.record.update(samples=self.samples, errors=self.errors,
                           missing_steps=[s for s in self.steps if s not in {p["step"] for p in self.samples}],
                           diagnostic_ms=self.diagnostic_ms, subset_setup_ms=self.subset_setup_ms,
                           lidar_validation_ms=self.geometry_ms, update_trace_host_ms=self.update_trace_host_ms)
        if self.adaptive_enabled:
            self.record['adaptive_checkpoint']=dict(policy=self.adaptive_policy,
                lr_reductions=self.adaptive_controller.reductions,
                stopped=any(x['stop']for x in self.adaptive_decisions.values()),
                budget=self.record['budget'],steps_saved=max(0,self.record['budget']-self.record['completed_steps'])
                    if any(x['stop']for x in self.adaptive_decisions.values())else 0,
                decisions=list(self.adaptive_decisions.values()))
        if self.protection:
            self.guard_result["restore_ms"] = self.guard_ms
            snapshot = self.geometry_snapshot
            self.guard_result.update(deferred_geometry_checks=self.deferred_geometry_checks,
                geometry_score_computations=0 if snapshot is None else snapshot.score_computations,
                geometry_score_cache_hits=0 if snapshot is None else snapshot.score_cache_hits,
                geometry_score_cache_entries=0 if snapshot is None else len(snapshot.scores),
                geometry_pose_source="camera_rt_exact")
            self.record["checkpoint_guard"] = self.guard_result
            # Separate compact records cover EVERY protected tracking frame;
            # convergence curves retain their original diagnostic sampling.
            def brief(point):
                return None if point is None else {k: point.get(k) for k in
                    ("step", "loss_total", "psnr_db", "coverage", "depth_l1_m", "depth_invalid_fraction", "lidar_validation")}
            guard_log = {k: v for k, v in self.guard_result.items() if k not in ("before", "selected")}
            reference_step = self.guard_result.get("quality_reference_step")
            quality_reference = next((p for p in self.samples if p["step"] == reference_step), None)
            guard_log.update(schema=2, frame=self.record["frame"], completed_steps=self.record["completed_steps"],
                             budget=self.record['budget'],
                             stop_reason=self.record["stop_reason"], timing_mode=self.record["timing_mode"],
                             diagnostic_sample=self.diagnostic, evaluation_ms=self.diagnostic_ms,
                             before=brief(self.candidate), selected=brief(self.guard_result.get("selected")),
                             quality_reference=brief(quality_reference),
                             accepted=brief(self.record.get("accepted_output")),
                             accepted_source_step=self.record.get("accepted_output_source_step"), errors=self.errors)
            if self.adaptive_enabled:guard_log['adaptive_checkpoint']=self.record['adaptive_checkpoint']
            emit_guard(guard_log, self.owner.config["Training"])
        if self.policy["enabled"]:
            eligible = [p["step"] for p in self.samples if p.get("shadow", {}).get("would_stop")]
            completed = self.record["completed_steps"]
            earlier = [s for s in eligible if s < completed]
            self.record["shadow_decision"] = dict(
                mode="shadow", applied=False, first_eligible_step=min(eligible) if eligible else None,
                candidate_step=min(earlier) if earlier else None)
        if self.diagnostic:
            emit(self.record)


def start_probe(owner, view, budget, used_lio, skipped=False, lidar_reference=None):
    cfg = owner.config.get("Training", {})
    every = max(1, int(cfg.get("tracking_convergence_every_frames", 10)))
    diagnostic = bool(cfg.get("tracking_convergence_enabled", False)) and (
        int(view.uid) == 1 or int(view.uid) % every == 0)
    protection = bool(cfg.get("tracking_checkpoint_guard_enabled", False)or cfg.get('tracking_checkpoint_adaptive_enabled',False)) and not getattr(owner, "use_oxts_pose", False)
    if not (diagnostic or protection):
        return None
    if skipped or int(budget) <= 0:
        if diagnostic:
            emit(dict(schema=4, frame=int(view.uid), budget=int(budget),
                      requested_steps=cfg.get("tracking_convergence_steps", [5, 10, 20, 40, 60, 80, 100]),
                      stop_reason="skipped" if skipped else "zero_budget", completed_steps=0, samples=[]))
        return None
    return TrackingConvergenceProbe(owner, view, budget, used_lio, diagnostic, protection, lidar_reference)
