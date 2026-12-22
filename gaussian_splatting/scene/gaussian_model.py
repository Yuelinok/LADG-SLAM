#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from plyfile import PlyData, PlyElement
from torch import nn

# Prefer the extension built by scripts/build_extensions.sh, not a different
# checkout installed in the user's Python environment.
_knn_root = Path(__file__).resolve().parents[2] / "submodules" / "simple-knn"
if (_knn_root / "simple_knn").is_dir():
    sys.path.insert(0, str(_knn_root))
from simple_knn._C import distCUDA2

from gaussian_splatting.utils.general_utils import (
    build_rotation,
    build_scaling_rotation,
    get_expon_lr_func,
    helper,
    inverse_sigmoid,
    strip_symmetric,
)
from gaussian_splatting.utils.graphics_utils import BasicPointCloud, getWorld2View2
from gaussian_splatting.utils.sh_utils import RGB2SH, SH2RGB
from gaussian_splatting.utils.system_utils import mkdir_p
from utils.logging_utils import Log


class SparseGaussianAdam(torch.optim.Optimizer):
    """Row-wise sparse Adam for Gaussian tensors shaped as (N, ...)."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-15):
        defaults = dict(lr=lr, betas=betas, eps=eps)
        super().__init__(params, defaults)
        self._visibility_mask = None
        self._num_rows = None
        self._active_indices_cache = {}
        self._recovery_frozen_mask = None
        self._exact_cuda = False
        self._exact_cuda_calls = 0
        self._exact_cuda_report_pid = None
        self._exact_cuda_row_calls = 0
        self._exact_cuda_row_active = 0

    def __getstate__(self):
        # Optimizer's base pickle omits subclass attributes. Persist the opt-in
        # explicitly so spawn/deepcopy cannot silently disable a trained model.
        state = super().__getstate__()
        state["_sparse_gaussian_adam_runtime"] = {
            "version": 1,
            "exact_cuda": self._exact_cuda,
            "exact_cuda_calls": self._exact_cuda_calls,
            "exact_cuda_row_calls": self._exact_cuda_row_calls,
            "exact_cuda_row_active": self._exact_cuda_row_active,
        }
        return state

    def __setstate__(self, state):
        state = dict(state)
        runtime = state.pop("_sparse_gaussian_adam_runtime", None)
        if runtime is None:
            exact_cuda, calls = False, 0  # Legacy payload has no opt-in.
        else:
            if (type(runtime) is not dict or runtime.get("version") != 1
                    or type(runtime.get("exact_cuda")) is not bool
                    or type(runtime.get("exact_cuda_calls")) is not int
                    or runtime["exact_cuda_calls"] < 0):
                raise ValueError("Invalid SparseGaussianAdam runtime pickle state")
            exact_cuda, calls = runtime["exact_cuda"], runtime["exact_cuda_calls"]
        super().__setstate__(state)
        # Visibility belongs to one transaction and must not survive IPC or a
        # deepcopy; the normal set_visibility/clear_visibility owner restores it.
        self._visibility_mask = None
        self._num_rows = None
        self._active_indices_cache = {}
        self._exact_cuda = exact_cuda
        self._recovery_frozen_mask = None
        self._exact_cuda_calls = calls
        self._exact_cuda_report_pid = None
        self._exact_cuda_row_calls = 0 if runtime is None else runtime.get("exact_cuda_row_calls", 0)
        self._exact_cuda_row_active = 0 if runtime is None else runtime.get("exact_cuda_row_active", 0)

    def _record_exact_cuda_rows(self, rows):
        self._exact_cuda_row_calls += 1
        self._exact_cuda_row_active += len(rows)
        if self._exact_cuda_row_calls == 1 or self._exact_cuda_row_calls % 1024 == 0:
            print("ExactSparseAdamRows " + json.dumps({
                "pid": os.getpid(), "group_updates": self._exact_cuda_row_calls,
                "active_row_sum_over_groups": self._exact_cuda_row_active,
                "successful_extension_update": True,
            }, sort_keys=True), flush=True)

    def _report_exact_cuda_update(self, param, rows):
        # Called only after a successful extension update, with nonempty work.
        # Per-process proof is not serialized; tensor values are never read.
        if (rows is not None and rows.numel() == 0
                or self._exact_cuda_report_pid == os.getpid()):
            return
        print("ExactSparseAdamFirstUpdate " + json.dumps({
            "pid": os.getpid(), "successful_extension_update": True,
            "parameter_shape": list(param.shape), "device": str(param.device),
            "active_rows": len(param) if rows is None else rows.numel(),
            "calls": self._exact_cuda_calls,
        }, sort_keys=True), flush=True)
        self._exact_cuda_report_pid = os.getpid()

    def set_visibility(self, visibility_mask, num_rows=None):
        self._active_indices_cache = {}
        if visibility_mask is None:
            self._visibility_mask = None
            self._num_rows = None
            return
        if not torch.is_tensor(visibility_mask):
            visibility_mask = torch.as_tensor(visibility_mask, dtype=torch.bool)
        self._visibility_mask = visibility_mask.to(dtype=torch.bool)
        self._num_rows = (
            int(num_rows)
            if num_rows is not None
            else int(self._visibility_mask.numel())
        )

    def clear_visibility(self):
        self._visibility_mask = None
        self._num_rows = None
        self._active_indices_cache = {}
        self._recovery_frozen_mask = None

    @torch.no_grad()
    def step_rows(self, global_ids, local_gradients, active_mask=None,
                  *, lr_scales=None, check_indices=True, _unique_indices_proven=False):
        """Update global state directly from dense LOCAL gradients by group name.

        IDs must be unique; no Parameter binding is changed and no global grad
        tensor is created. Missing gradients do not advance that group's clock;
        present gradients with zero active rows do, matching step().
        Returns actual active rows and logical state/parameter read+write bytes.
        """
        if global_ids.ndim != 1 or global_ids.dtype != torch.long:
            raise ValueError("global_ids must be a one-dimensional int64 tensor")
        if active_mask is not None and active_mask.numel() != len(global_ids):
            raise ValueError("active_mask must match global_ids")
        if check_indices and len(torch.unique(global_ids)) != len(global_ids):
            raise ValueError("global_ids must be unique; combine duplicate gradients first")
        selected = (None if active_mask is None else torch.nonzero(active_mask.to(global_ids.device).bool().reshape(-1)).flatten())
        ids = global_ids if selected is None else global_ids.index_select(0, selected)
        # Validate every group before mutating any state.
        for group in self.param_groups:
            grad = local_gradients.get(group.get("name"))
            if grad is None:
                continue
            if len(group["params"]) != 1:
                raise ValueError("step_rows requires one parameter per named group")
            param = group["params"][0]
            if grad.shape != (len(global_ids),) + param.shape[1:] or grad.is_sparse:
                raise ValueError("Local gradient shape/layout does not match parameter")
            if grad.device != param.device or grad.dtype != param.dtype:
                raise ValueError("Local gradients must match parameter dtype/device")
            if check_indices and len(global_ids) and (int(global_ids.min()) < 0 or int(global_ids.max()) >= len(param)):
                raise IndexError("Global Gaussian index out of range")
        moved = 0
        recovery_mask = self._resolve_recovery_training_mask()
        for group in self.param_groups:
            grad = local_gradients.get(group.get("name"))
            if grad is None:
                continue
            param = group["params"][0]
            state = self.state[param]
            if not state:
                state.update(step=0, exp_avg=torch.zeros_like(param), exp_avg_sq=torch.zeros_like(param))
            state["step"] += 1
            recovery_group = group
            if lr_scales is not None:
                recovery_group = dict(group, lr=group['lr'] * float(lr_scales.get(group.get('name'), 0.)))
            recovery_grad = grad if selected is None else grad.index_select(0, selected.to(grad.device))
            if self._recovery_clock_update(
                param, recovery_grad, state, recovery_group, recovery_mask, ids, local=True
            ):
                moved += 6 * len(ids) * (param.numel() // max(1, len(param))) * param.element_size()
                continue
            if not len(ids):
                continue
            rows = ids.to(param.device)
            if self._exact_cuda and (check_indices or _unique_indices_proven is True):
                # Only the audited production producer may supply this private
                # proof. Arbitrary external unchecked IDs retain the old route.
                from main.mapping.exact_sparse_adam import try_update, hyper_supported
                beta1, beta2 = group["betas"]
                supported = hyper_supported(beta1,beta2,group["eps"],group["lr"],state["step"],lr_scales,group.get("name"))
                lr = group["lr"] * (1. if lr_scales is None else float(lr_scales.get(group.get("name"), 0.))) if supported else None
                selected_rows = None if selected is None else selected.to(grad.device)
                if supported and try_update(param, grad, state["exp_avg"], state["exp_avg_sq"], rows, selected_rows, False,
                              beta1, beta2, (1 - beta2 ** state["step"]) ** 0.5,
                              group["eps"], lr / (1 - beta1 ** state["step"])):
                    self._exact_cuda_calls += 1
                    self._report_exact_cuda_update(param, rows)
                    self._record_exact_cuda_rows(rows)
                    moved += 6 * len(ids) * (param.numel() // len(param)) * param.element_size()
                    continue
            g = grad if selected is None else grad.index_select(0, selected.to(grad.device))
            m = state["exp_avg"].index_select(0, rows)
            v = state["exp_avg_sq"].index_select(0, rows)
            beta1, beta2 = group["betas"]
            m.mul_(beta1).add_(g, alpha=1 - beta1)
            v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
            denom = (v.sqrt() / (1 - beta2 ** state["step"]) ** 0.5).add_(group["eps"])
            lr = group["lr"] * (1. if lr_scales is None else float(lr_scales.get(group.get("name"), 0.)))
            values = param.index_select(0, rows)
            values.addcdiv_(m, denom, value=-lr / (1 - beta1 ** state["step"]))
            state["exp_avg"].index_copy_(0, rows, m)
            state["exp_avg_sq"].index_copy_(0, rows, v)
            param.index_copy_(0, rows, values)
            moved += 6 * values.numel() * values.element_size()
        return {"active_rows": len(ids), "state_parameter_bytes": moved}

    def _active_row_indices(self, param):
        grad = param.grad
        if grad is None:
            return None
        visibility = self._visibility_mask
        if visibility is None or param.ndim == 0:
            return None
        if visibility.device != param.device:
            visibility = visibility.to(device=param.device)
        expected_rows = int(param.shape[0])
        num_rows = self._num_rows if self._num_rows is not None else expected_rows
        if visibility.numel() != num_rows or expected_rows != num_rows:
            return None
        key = (param.device, expected_rows)
        active_rows = self._active_indices_cache.get(key)
        if active_rows is None:
            active_rows = torch.nonzero(visibility, as_tuple=False).view(-1)
            self._active_indices_cache[key] = active_rows
        if active_rows.numel() == 0:
            return active_rows
        return active_rows

    def _resolve_recovery_training_mask(self):
        owner_ref = getattr(self, '_recovery_owner', None)
        owner = owner_ref() if owner_ref is not None else None
        if owner is not None:
            from main.dynamic.dynamic_recovery_freeze import recovery_rows
            # Resolve once per step from the current owner and row topology.
            return recovery_rows(owner, training=True)
        return getattr(self, '_recovery_frozen_mask', None)

    def _recovery_clock_update(self, param, grad, state, group, frozen, rows=None, *, local=False):
        """Keep frozen rows' moments and effective Adam clocks unchanged.

        A small per-row debt records skipped recovery updates. Ordinary rows
        retain the original group clock/native path; thawed rows use their own
        bias correction, so a long recovery cannot silently age their Adam.
        """
        debt = state.get('recovery_step_debt')
        if frozen is None and debt is None:
            return False
        if frozen is not None and len(frozen) != len(param):
            raise ValueError('Recovery optimizer mask does not match row topology')
        if debt is None:
            debt = state['recovery_step_debt'] = torch.zeros((len(param), 1), dtype=torch.int64, device=param.device)
        if frozen is not None:
            frozen = frozen.to(param.device).bool()
            debt.add_(frozen[:, None].to(debt.dtype))
        if rows is None:
            rows = torch.arange(len(param), device=param.device)
        else:
            rows = rows.to(param.device)
        g = grad if local else grad.index_select(0, rows)
        if frozen is not None:
            keep = ~frozen[rows]
            rows, g = rows[keep], g[keep]
        if not len(rows):
            return True
        effective = state['step'] - debt[rows, 0]
        normal = effective == state['step']
        beta1, beta2 = group['betas']
        if self._exact_cuda and bool(normal.any()):
            from main.mapping.exact_sparse_adam import try_update, hyper_supported
            native_rows = rows[normal]
            selected = torch.nonzero(normal).flatten()
            if hyper_supported(beta1, beta2, group['eps'], group['lr'], state['step']) and try_update(
                    param, g, state['exp_avg'], state['exp_avg_sq'], native_rows, selected, False,
                    beta1, beta2, (1 - beta2 ** state['step']) ** .5, group['eps'],
                    group['lr'] / (1 - beta1 ** state['step'])):
                self._exact_cuda_calls += 1
                self._report_exact_cuda_update(param, native_rows)
                self._record_exact_cuda_rows(native_rows)
                rows, g, effective = rows[~normal], g[~normal], effective[~normal]
        if not len(rows):
            return True
        m, v = state['exp_avg'][rows], state['exp_avg_sq'][rows]
        m.mul_(beta1).add_(g, alpha=1 - beta1)
        v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
        shape = (len(rows),) + (1,) * (param.ndim - 1)
        steps = effective.clamp_min(1).to(param.dtype).reshape(shape)
        correction1 = 1 - torch.pow(beta1, steps)
        correction2 = 1 - torch.pow(beta2, steps)
        values = param[rows] - group['lr'] * (m / correction1) / ((v / correction2).sqrt() + group['eps'])
        state['exp_avg'].index_copy_(0, rows, m)
        state['exp_avg_sq'].index_copy_(0, rows, v)
        param.index_copy_(0, rows, values)
        return True

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        recovery_mask = self._resolve_recovery_training_mask()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("SparseGaussianAdam does not support sparse gradients")

                state = self.state[param]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(
                        param, memory_format=torch.preserve_format
                    )
                    state["exp_avg_sq"] = torch.zeros_like(
                        param, memory_format=torch.preserve_format
                    )

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                state["step"] += 1
                bias_correction1 = 1 - beta1 ** state["step"]
                bias_correction2 = 1 - beta2 ** state["step"]

                active_rows = self._active_row_indices(param)
                if self._recovery_clock_update(param, grad, state, group, recovery_mask, active_rows):
                    continue
                if self._exact_cuda and (active_rows is None or self._visibility_mask.ndim == 1):
                    from main.mapping.exact_sparse_adam import try_update, hyper_supported
                    if hyper_supported(beta1,beta2,eps,lr,state["step"]) and try_update(param, grad, exp_avg, exp_avg_sq, active_rows, None, True,
                                  beta1, beta2, bias_correction2 ** 0.5, eps,
                                  lr / bias_correction1):
                        self._exact_cuda_calls += 1
                        self._report_exact_cuda_update(param, active_rows)
                        continue
                if active_rows is None:
                    exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                    denom = (exp_avg_sq.sqrt() / (bias_correction2 ** 0.5)).add_(eps)
                    step_size = lr / bias_correction1
                    param.addcdiv_(exp_avg, denom, value=-step_size)
                    continue
                if active_rows.numel() == 0:
                    continue

                grad_rows = grad.index_select(0, active_rows)
                exp_avg_rows = exp_avg.index_select(0, active_rows)
                exp_avg_sq_rows = exp_avg_sq.index_select(0, active_rows)

                exp_avg_rows.mul_(beta1).add_(grad_rows, alpha=1 - beta1)
                exp_avg_sq_rows.mul_(beta2).addcmul_(
                    grad_rows, grad_rows, value=1 - beta2
                )
                denom = (exp_avg_sq_rows.sqrt() / (bias_correction2 ** 0.5)).add_(eps)
                step_size = lr / bias_correction1
                param_rows = param.index_select(0, active_rows)
                param_rows.addcdiv_(exp_avg_rows, denom, value=-step_size)

                exp_avg.index_copy_(0, active_rows, exp_avg_rows)
                exp_avg_sq.index_copy_(0, active_rows, exp_avg_sq_rows)
                param.index_copy_(0, active_rows, param_rows)
        return loss


class DynamicResidualMLP(nn.Module):
    def __init__(self, hidden_dim=64, num_layers=3, max_residual=0.15, obj_id_scale=100.0):
        super().__init__()
        self.max_residual = float(max_residual)
        self.obj_id_scale = max(float(obj_id_scale), 1.0)
        layers = []
        input_dim = 5  # local xyz + normalized time + normalized obj_id
        for layer_idx in range(max(1, int(num_layers))):
            layers.append(nn.Linear(input_dim if layer_idx == 0 else hidden_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Linear(hidden_dim, 3))
        self.net = nn.Sequential(*layers)
        last = self.net[-1]
        if isinstance(last, nn.Linear):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, local_xyz, obj_ids, frame_time):
        if local_xyz.numel() == 0:
            return torch.zeros_like(local_xyz)
        if not torch.is_tensor(frame_time):
            frame_time = torch.tensor(
                float(frame_time), dtype=local_xyz.dtype, device=local_xyz.device
            )
        frame_time = frame_time.to(device=local_xyz.device, dtype=local_xyz.dtype)
        if frame_time.ndim == 0:
            frame_time = frame_time.expand(local_xyz.shape[0], 1)
        elif frame_time.shape[0] != local_xyz.shape[0]:
            frame_time = frame_time.reshape(1, -1)[:, :1].expand(local_xyz.shape[0], 1)
        obj_ids = obj_ids.to(device=local_xyz.device, dtype=local_xyz.dtype).view(-1, 1)
        obj_ids = obj_ids / self.obj_id_scale
        residual = self.net(torch.cat([local_xyz, frame_time, obj_ids], dim=1))
        return torch.tanh(residual) * self.max_residual


class GaussianModel:
    def __init__(self, sh_degree: int, config=None):
        from main.mapping.gaussian_sh_schedule import maximum_degree
        self.active_sh_degree = 0
        self.max_sh_degree = maximum_degree(config, sh_degree)

        self._xyz = torch.empty(0, device="cuda")
        self._features_dc = torch.empty(0, device="cuda")
        # Immutable insertion colour.  _features_dc stays the optimizable
        # parameter; rendering may turn its RGB change into a bounded residual
        # around this per-Gaussian base colour.
        self._base_rgb = torch.empty((0, 3), device="cuda")
        self._features_rest = torch.empty(0, device="cuda")
        self._scaling = torch.empty(0, device="cuda")
        self._rotation = torch.empty(0, device="cuda")
        self._opacity = torch.empty(0, device="cuda")
        self.filter_3D = torch.empty((0, 1), device="cuda")
        self.max_radii2D = torch.empty(0, device="cuda")
        self.xyz_gradient_accum = torch.empty(0, device="cuda")

        self.unique_kfIDs = torch.empty(0).int()
        self.n_obs = torch.empty(0).int()
        self.dygs = torch.empty(0, dtype=torch.bool)
        # Per-point lifetime flag used by the one-shot
        # clone/split path.  It lives on CPU with the other point metadata.
        self.densified_once = torch.empty(0, dtype=torch.bool)
        # A surviving representative from a GPU-memory surface merge is never
        # eligible for another periodic merge during this map lifetime.
        self.surface_merged_once = torch.empty(0, dtype=torch.bool)
        self.dynamic_obj_ids = torch.empty(0, dtype=torch.int)
        self.dynamic_obj_local_xyz = torch.empty((0, 3), dtype=torch.float32)
        self._dynamic_local_delta = nn.Parameter(torch.empty((0, 3), device="cuda"))
        self._dynamic_recovery_mlps = {}
        self._dynamic_recovery_started = {}
        self._dynamic_recovery_latest_real_uid = {}
        self.active_dynamic_obj_poses = None
        self.active_dynamic_time = None
        # Optional inference table. Its derived device cache belongs to the
        # table and is never part of dynamic scene checkpoint rows/metadata.
        self._temporal_appearance = None
        self.dynamic_residual_mlp = None
        self.dynamic_residual_optimizer = None
        self._last_dynamic_residual = None

        self.optimizer = None
        self.xyz_optimizer = None
        self.split_xyz_optimizer = False
        self.use_sparse_gaussian_adam = False

        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        # Static callable: storing a bound method here creates model -> method
        # -> model and keeps discarded snapshots/tensors alive until cyclic GC.
        self.covariance_activation = self.build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize

        self.isotropic = False
        self.config = config
        self.ply_input = None
        self._init_dynamic_residual_mlp()
        self._init_cpu_archive()

    def _init_cpu_archive(self):
        scale_dim = 1 if self.isotropic else 3
        feature_rest_dim = (self.max_sh_degree + 1) ** 2 - 1
        self.cpu_archive = {
            "xyz": torch.empty((0, 3), dtype=torch.float32, device="cpu"),
            "features_dc": torch.empty((0, 1, 3), dtype=torch.float32, device="cpu"),
            "base_rgb": torch.empty((0, 3), dtype=torch.float32, device="cpu"),
            "features_rest": torch.empty(
                (0, feature_rest_dim, 3), dtype=torch.float32, device="cpu"
            ),
            "scaling": torch.empty((0, scale_dim), dtype=torch.float32, device="cpu"),
            "rotation": torch.empty((0, 4), dtype=torch.float32, device="cpu"),
            "opacity": torch.empty((0, 1), dtype=torch.float32, device="cpu"),
            "filter_3D": torch.empty((0, 1), dtype=torch.float32, device="cpu"),
            "unique_kfIDs": torch.empty((0,), dtype=torch.int32, device="cpu"),
            "n_obs": torch.empty((0,), dtype=torch.int32, device="cpu"),
            "dygs": torch.empty((0,), dtype=torch.bool, device="cpu"),
            "densified_once": torch.empty((0,), dtype=torch.bool, device="cpu"),
            "surface_merged_once": torch.empty((0,), dtype=torch.bool, device="cpu"),
            "dynamic_obj_ids": torch.empty((0,), dtype=torch.int32, device="cpu"),
            "dynamic_obj_local_xyz": torch.empty(
                (0, 3), dtype=torch.float32, device="cpu"
            ),
            "dynamic_local_delta": torch.empty((0, 3), dtype=torch.float32, device="cpu"),
        }

    def clear_cpu_archive(self):
        self._init_cpu_archive()

    def cpu_archive_count(self):
        archive = getattr(self, "cpu_archive", None)
        if not isinstance(archive, dict):
            return 0
        xyz = archive.get("xyz", None)
        if xyz is None:
            return 0
        return int(xyz.shape[0])

    def materialize_cpu_archive(self):
        archive = getattr(self, "cpu_archive", None)
        if not isinstance(archive, dict):
            return 0
        archive_xyz = archive.get("xyz", None)
        if archive_xyz is None or archive_xyz.shape[0] == 0:
            return 0

        device = self._xyz.device
        dtype = self._xyz.dtype
        old_count = len(self._xyz)
        from main.mapping.gaussian_chunk_cache import PARAMETERS
        old_parameters = {name: getattr(self, name, None) for name in PARAMETERS.values()}
        # This must happen before extending xyz: _ensure_3D_filter pads to its
        # current row count and would otherwise append the archive twice.
        active_filter = self._ensure_3D_filter().detach()

        def _to_device(value, target_dtype=None):
            if value is None:
                return None
            if not torch.is_tensor(value):
                value = torch.as_tensor(value)
            kwargs = {"device": device}
            if target_dtype is not None:
                kwargs["dtype"] = target_dtype
            return value.to(**kwargs)

        self._xyz = nn.Parameter(
            torch.cat((self._xyz.detach(), _to_device(archive["xyz"], dtype)), dim=0).requires_grad_(True)
        )
        old_delta = getattr(self, '_dynamic_local_delta', None)
        if not torch.is_tensor(old_delta) or len(old_delta) != old_count:
            old_delta = self._xyz.new_zeros((old_count, 3))
        archived_delta = archive.get('dynamic_local_delta', torch.zeros_like(archive_xyz))
        self._dynamic_local_delta = nn.Parameter(torch.cat((old_delta.detach(), _to_device(archived_delta, dtype))))
        active_base_rgb = self._ensure_base_rgb().detach()
        self._features_dc = nn.Parameter(
            torch.cat(
                (self._features_dc.detach(), _to_device(archive["features_dc"], self._features_dc.dtype)),
                dim=0,
            ).requires_grad_(True)
        )
        archive_base_rgb = archive.get("base_rgb", None)
        if archive_base_rgb is None or archive_base_rgb.shape[0] != archive_xyz.shape[0]:
            archive_base_rgb = SH2RGB(archive["features_dc"][:, 0, :])
        self._base_rgb = torch.cat(
            (
                active_base_rgb,
                _to_device(archive_base_rgb, self._features_dc.dtype),
            ),
            dim=0,
        ).detach()
        self._features_rest = nn.Parameter(
            torch.cat(
                (
                    self._features_rest.detach(),
                    _to_device(archive["features_rest"], self._features_rest.dtype),
                ),
                dim=0,
            ).requires_grad_(True)
        )
        self._opacity = nn.Parameter(
            torch.cat(
                (self._opacity.detach(), _to_device(archive["opacity"], self._opacity.dtype)),
                dim=0,
            ).requires_grad_(True)
        )
        self._scaling = nn.Parameter(
            torch.cat(
                (self._scaling.detach(), _to_device(archive["scaling"], self._scaling.dtype)),
                dim=0,
            ).requires_grad_(True)
        )
        self._rotation = nn.Parameter(
            torch.cat(
                (self._rotation.detach(), _to_device(archive["rotation"], self._rotation.dtype)),
                dim=0,
            ).requires_grad_(True)
        )

        filter_values = archive.get("filter_3D", None)
        if filter_values is None:
            filter_values = torch.zeros((len(archive_xyz), 1), dtype=dtype)
        self.filter_3D = torch.cat((active_filter, _to_device(filter_values, dtype)), dim=0)

        unique_kf_ids = archive.get("unique_kfIDs", None)
        if unique_kf_ids is not None:
            self.unique_kfIDs = torch.cat(
                (self.unique_kfIDs.detach().cpu(), unique_kf_ids.detach().cpu().to(torch.int32)),
                dim=0,
            )
        n_obs = archive.get("n_obs", None)
        if n_obs is not None:
            self.n_obs = torch.cat(
                (self.n_obs.detach().cpu(), n_obs.detach().cpu().to(torch.int32)),
                dim=0,
            )
        dygs = archive.get("dygs", None)
        if dygs is not None:
            self.dygs = torch.cat(
                (self.dygs.detach().cpu(), dygs.detach().cpu().to(torch.bool)),
                dim=0,
            )
        densified_once = archive.get("densified_once", None)
        if densified_once is not None:
            self.densified_once = torch.cat(
                (
                    self.densified_once.detach().cpu(),
                    densified_once.detach().cpu().to(torch.bool),
                ),
                dim=0,
            )
        elif archive_xyz.shape[0] > 0:
            self.densified_once = torch.cat(
                (
                    self.densified_once.detach().cpu(),
                    torch.zeros(
                        (archive_xyz.shape[0],), dtype=torch.bool, device="cpu"
                    ),
                ),
                dim=0,
            )
        surface_merged_once = archive.get("surface_merged_once", None)
        if surface_merged_once is not None:
            self.surface_merged_once = torch.cat(
                (
                    self.surface_merged_once.detach().cpu(),
                    surface_merged_once.detach().cpu().to(torch.bool),
                ),
                dim=0,
            )
        elif archive_xyz.shape[0] > 0:
            self.surface_merged_once = torch.cat(
                (
                    self.surface_merged_once.detach().cpu(),
                    torch.zeros((archive_xyz.shape[0],), dtype=torch.bool, device="cpu"),
                ),
                dim=0,
            )
        resident_seed = getattr(self, "_monocular_depth_seed", None)
        archived_seed = archive.get("_monocular_depth_seed")
        if resident_seed is not None or archived_seed is not None:
            if resident_seed is None:
                resident_seed = torch.zeros(old_count, dtype=torch.bool)
            if archived_seed is None:
                archived_seed = torch.zeros(len(archive_xyz), dtype=torch.bool)
            self._monocular_depth_seed = torch.cat((resident_seed, archived_seed))
        dynamic_obj_ids = archive.get("dynamic_obj_ids", None)
        if dynamic_obj_ids is not None:
            self.dynamic_obj_ids = torch.cat(
                (
                    self.dynamic_obj_ids.detach().cpu(),
                    dynamic_obj_ids.detach().cpu().to(torch.int32),
                ),
                dim=0,
            )
        dynamic_obj_local_xyz = archive.get("dynamic_obj_local_xyz", None)
        if dynamic_obj_local_xyz is not None:
            self.dynamic_obj_local_xyz = torch.cat(
                (
                    self.dynamic_obj_local_xyz.detach().cpu(),
                    dynamic_obj_local_xyz.detach().cpu().to(torch.float32),
                ),
                dim=0,
            )

        appended = int(archive_xyz.shape[0])
        for name, tail_shape in (('max_radii2D', ()), ('xyz_gradient_accum', (1,)), ('denom', (1,))):
            value = getattr(self, name, None)
            if not torch.is_tensor(value) or value.shape != (old_count,) + tail_shape:
                value = torch.zeros((old_count,) + tail_shape, dtype=dtype, device=device)
            setattr(self, name, torch.cat((value, value.new_zeros((appended,) + tail_shape))))
        point_ids = getattr(self, '_chunk_point_ids', None)
        if torch.is_tensor(point_ids):
            if len(point_ids) != old_count:
                raise ValueError('Archive materialization requires aligned stable point IDs')
            next_id = max(int(getattr(self, '_chunk_next_id', 0)),
                          int(point_ids.max())+1 if len(point_ids) else 0)
            self._chunk_point_ids = torch.cat((point_ids.cpu(), torch.arange(next_id, next_id+appended)))
            self._chunk_next_id = next_id+appended
        # Archives contain geometry, not historical Adam buffers. Keep the
        # resident rows' optimizer history and initialize restored rows fresh.
        for optimizer in self._optimizers_for_point_params():
            for group in optimizer.param_groups:
                name = PARAMETERS.get(group.get('name'))
                if name is None or not group.get('params'):
                    continue
                old, new = old_parameters.get(name), getattr(self, name)
                if group['params'][0] is not old:
                    raise ValueError('Archive optimizer parameter binding does not match model')
                state = optimizer.state.pop(old, {})
                for key, value in list(state.items()):
                    if torch.is_tensor(value) and value.ndim and len(value) == old_count:
                        state[key] = torch.cat((value, value.new_zeros((appended,) + value.shape[1:])))
                group['params'][0] = new
                if state:
                    optimizer.state[new] = state
            if hasattr(optimizer, 'clear_visibility'):
                optimizer.clear_visibility()
        self.clear_cpu_archive()
        return appended

    @staticmethod
    def _tensor_storage_bytes(tensor):
        if not torch.is_tensor(tensor):
            return 0
        return int(tensor.numel()) * int(tensor.element_size())

    def active_point_storage_bytes(self):
        tensors = [
            self._xyz,
            self._features_dc,
            self._base_rgb,
            self._features_rest,
            self._opacity,
            self._scaling,
            self._rotation,
            self.filter_3D,
            self.unique_kfIDs,
            self.n_obs,
            self.dygs,
            self.densified_once,
            self.surface_merged_once,
            getattr(self, "_monocular_depth_seed", None),
            self.dynamic_obj_ids,
            self.dynamic_obj_local_xyz,
            self._dynamic_local_delta,
        ]
        return int(sum(self._tensor_storage_bytes(tensor) for tensor in tensors))

    def cpu_archive_storage_bytes(self):
        archive = getattr(self, "cpu_archive", None)
        if not isinstance(archive, dict):
            return 0
        return int(
            sum(
                self._tensor_storage_bytes(value)
                for value in archive.values()
                if torch.is_tensor(value)
            )
        )

    def _main_attribute_row_counts(self):
        counts = {
            "xyz": int(self._xyz.shape[0]),
            "features_dc": int(self._features_dc.shape[0]),
            "base_rgb": int(self._base_rgb.shape[0]),
            "features_rest": int(self._features_rest.shape[0]),
            "opacity": int(self._opacity.shape[0]),
            "scaling": int(self._scaling.shape[0]),
            "rotation": int(self._rotation.shape[0]),
            "filter_3D": int(self.filter_3D.shape[0]) if torch.is_tensor(self.filter_3D) else -1,
        }
        archive = getattr(self, "cpu_archive", None)
        if isinstance(archive, dict):
            counts.update(
                {
                    "archive_xyz": int(archive.get("xyz", torch.empty((0, 3))).shape[0]),
                    "archive_features_dc": int(
                        archive.get("features_dc", torch.empty((0, 1, 3))).shape[0]
                    ),
                    "archive_base_rgb": int(
                        archive.get("base_rgb", torch.empty((0, 3))).shape[0]
                    ),
                    "archive_features_rest": int(
                        archive.get("features_rest", torch.empty((0, 0, 3))).shape[0]
                    ),
                    "archive_opacity": int(
                        archive.get("opacity", torch.empty((0, 1))).shape[0]
                    ),
                    "archive_scaling": int(
                        archive.get("scaling", torch.empty((0, 1))).shape[0]
                    ),
                    "archive_rotation": int(
                        archive.get("rotation", torch.empty((0, 4))).shape[0]
                    ),
                    "archive_filter_3D": int(
                        archive.get("filter_3D", torch.empty((0, 1))).shape[0]
                    ),
                }
            )
        return counts

    def check_main_attribute_consistency(self, context=""):
        counts = self._main_attribute_row_counts()
        active_keys = [
            "xyz",
            "features_dc",
            "base_rgb",
            "features_rest",
            "opacity",
            "scaling",
            "rotation",
            "filter_3D",
        ]
        archive_keys = [
            "archive_xyz",
            "archive_features_dc",
            "archive_base_rgb",
            "archive_features_rest",
            "archive_opacity",
            "archive_scaling",
            "archive_rotation",
            "archive_filter_3D",
        ]
        active_ok = len({counts[key] for key in active_keys}) == 1
        archive_present = all(key in counts for key in archive_keys)
        archive_ok = (not archive_present) or len({counts[key] for key in archive_keys}) == 1
        if not active_ok or not archive_ok:
            prefix = "GaussianModel attribute consistency mismatch"
            if context:
                prefix += f" ({context})"
            Log(f"{prefix}: {counts}", tag="GaussianModel")
        return active_ok and archive_ok, counts

    def _append_to_cpu_archive(self, archive_dict):
        if not hasattr(self, "cpu_archive") or not isinstance(self.cpu_archive, dict):
            self._init_cpu_archive()
        for key, value in archive_dict.items():
            current = self.cpu_archive.get(key, None)
            current_empty = current is None
            if torch.is_tensor(current):
                if current.ndim == 0:
                    current_empty = current.numel() == 0
                else:
                    current_empty = current.shape[0] == 0
            if current_empty:
                self.cpu_archive[key] = value.detach().cpu().clone()
            else:
                self.cpu_archive[key] = torch.cat(
                    (current, value.detach().cpu().clone()), dim=0
                )
        self.check_main_attribute_consistency(context="_append_to_cpu_archive")

    def _ensure_3D_filter(self):
        num_points = self._xyz.shape[0]
        device = self._xyz.device
        dtype = self._xyz.dtype
        if not torch.is_tensor(getattr(self, "filter_3D", None)):
            self.filter_3D = torch.zeros((num_points, 1), device=device, dtype=dtype)
            return self.filter_3D

        current_filter = self.filter_3D.to(device=device, dtype=dtype).reshape(-1, 1)
        current_count = int(current_filter.shape[0])
        if current_count < num_points:
            padding = torch.zeros(
                (num_points - current_count, 1), device=device, dtype=dtype
            )
            current_filter = torch.cat((current_filter, padding), dim=0)
        elif current_count > num_points:
            current_filter = current_filter[:num_points]
        self.filter_3D = torch.nan_to_num(
            current_filter, nan=0.0, posinf=0.0, neginf=0.0
        )
        return self.filter_3D

    def _init_dynamic_residual_mlp(self):
        training_cfg = self.config.get("Training", {}) if self.config is not None else {}
        if not training_cfg.get("use_dynamic_residual_mlp", False):
            self.dynamic_residual_mlp = None
            return
        self.dynamic_residual_mlp = DynamicResidualMLP(
            hidden_dim=int(training_cfg.get("dynamic_residual_mlp_hidden", 64)),
            num_layers=int(training_cfg.get("dynamic_residual_mlp_layers", 3)),
            max_residual=float(training_cfg.get("dynamic_residual_max", 0.15)),
            obj_id_scale=float(training_cfg.get("dynamic_residual_obj_id_scale", 100.0)),
        ).to(device=self._xyz.device)

    def __copy__(self):
        # Local render leaves share the global optimizer until the caller
        # removes that binding. Going through __setstate__ here would transfer
        # the shared optimizer's recovery owner to a disposable local leaf.
        clone = type(self).__new__(type(self))
        clone.__dict__.update(self.__dict__)
        return clone

    def __getstate__(self):
        state = self.__dict__.copy()
        # Multiprocessing also uses this path when spawning the backend, so keep
        # optimizers intact.  Only drop the transient non-leaf tensor that is
        # created during residual-MLP rendering and cannot be deep-copied.
        state["_last_dynamic_residual"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        import weakref
        for optimizer in (getattr(self, 'optimizer', None), getattr(self, 'xyz_optimizer', None)):
            if hasattr(optimizer, '_recovery_clock_update'):
                optimizer._recovery_owner = weakref.ref(self)
        activation = self.__dict__.get("covariance_activation")
        # Normalize legacy snapshots that saved our own bound covariance method.
        # Leave unrelated custom activation callables intact.
        if activation is None or (
            getattr(activation, "__self__", None) is self
            and getattr(activation, "__name__", None) == "build_covariance_from_scaling_rotation"
        ):
            self.covariance_activation = self.build_covariance_from_scaling_rotation

    @staticmethod
    def build_covariance_from_scaling_rotation(
        scaling, scaling_modifier, rotation
    ):
        L = build_scaling_rotation(scaling_modifier * scaling, rotation)
        actual_covariance = L @ L.transpose(1, 2)
        symm = strip_symmetric(actual_covariance)
        return symm

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)

    @property
    def get_rotation(self):
        rotations = self.rotation_activation(self._rotation)
        poses = getattr(self, "active_dynamic_obj_poses", None)
        if (
            not poses
            or self.dygs.numel() != rotations.shape[0]
            or self.dynamic_obj_ids.numel() != rotations.shape[0]
        ):
            return rotations
        rotations = rotations.clone()
        for obj_id, (rotation, _) in poses.items():
            rows = self.dynamic_object_rows(obj_id)
            if not rows.numel():
                continue
            quaternion = self._rotation_matrix_quaternion(rotation.to(rotations))
            rows = rows.to(rotations.device)
            rotations[rows] = self._compose_quaternions(quaternion, rotations[rows])
        return rotations

    @staticmethod
    def _compose_quaternions(left, right):
        """Left-compose scalar-first Gaussian orientations, retaining gradients."""
        w, x, y, z = left.unbind(-1)
        rw, rx, ry, rz = right.unbind(-1)
        return torch.stack(
            (w * rw - x * rx - y * ry - z * rz,
             w * rx + x * rw + y * rz - z * ry,
             w * ry - x * rz + y * rw + z * rx,
             w * rz + x * ry - y * rx + z * rw), dim=-1
        )

    @staticmethod
    def _rotation_matrix_quaternion(rotation):
        """Convert one object rotation to a unit (w,x,y,z) quaternion.

        Selecting the largest component also handles rotations near 180 degrees.
        Object poses are estimated outside the Gaussian optimizer.
        """
        r = rotation
        squared = torch.stack((1 + r.trace(), 1 + r[0, 0] - r[1, 1] - r[2, 2],
                               1 - r[0, 0] + r[1, 1] - r[2, 2],
                               1 - r[0, 0] - r[1, 1] + r[2, 2]))
        candidates = torch.stack((
            torch.stack((squared[0], r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1])),
            torch.stack((r[2, 1] - r[1, 2], squared[1], r[1, 0] + r[0, 1], r[0, 2] + r[2, 0])),
            torch.stack((r[0, 2] - r[2, 0], r[1, 0] + r[0, 1], squared[2], r[2, 1] + r[1, 2])),
            torch.stack((r[1, 0] - r[0, 1], r[2, 0] + r[0, 2], r[2, 1] + r[1, 2], squared[3])),
        ))
        quaternion = candidates[squared.argmax()]
        return torch.nn.functional.normalize(quaternion, dim=0)

    def dynamic_object_rows(self, obj_id):
        """Select rows where the fixed object labels live, normally on CPU."""
        cached = getattr(self, "_dynamic_render_row_cache", None)
        if cached is not None and obj_id in cached:
            return cached[obj_id]
        labels = self.dynamic_obj_ids
        flags = self.dygs.to(device=labels.device, dtype=torch.bool)
        rows = torch.nonzero(flags & (labels == int(obj_id)), as_tuple=False).flatten()
        if cached is not None:
            cached[obj_id] = rows
        return rows

    @property
    def get_dynamic_visibility(self):
        """None denotes a snapshot; an explicit pose map defines frame visibility."""
        poses = getattr(self, "active_dynamic_obj_poses", None)
        if poses is None or self.dygs.numel() != self._xyz.shape[0]:
            return None
        # Keep fixed ownership checks where their metadata already lives.
        # Transfer a single finished inclusion mask to the rasterizer.
        ids = self.dynamic_obj_ids
        visible = ~self.dygs.bool()
        if ids.numel() == visible.numel():
            cached = getattr(self, "_dynamic_render_row_cache", None)
            rows_cached = cached is not None and ids.ndim == visible.ndim == 1
            for obj_id in poses:
                if rows_cached and obj_id in cached:
                    # Static rows are already visible regardless of their label.
                    visible.index_fill_(0, cached[obj_id].to(visible.device), True)
                else:
                    ids = ids.to(visible.device)
                    visible |= ids == int(obj_id)
        return visible.to(device=self._xyz.device)

    @property
    def get_xyz(self):
        return self._dynamic_xyz(use_residual=True)

    @property
    def get_xyz_without_dynamic_residual(self):
        return self._dynamic_xyz(use_residual=False)

    def _dynamic_xyz(self, use_residual=True):
        if (
            not self.active_dynamic_obj_poses
            or self.dygs.numel() != self._xyz.shape[0]
            or self.dynamic_obj_ids.numel() != self._xyz.shape[0]
        ):
            return self._xyz

        xyz = self._xyz.clone()
        for obj_id, pose in self.active_dynamic_obj_poses.items():
            rows = self.dynamic_object_rows(obj_id)
            if rows.numel():
                indices = rows.to(device=xyz.device)
                xyz[indices] = self._posed_dynamic_object_xyz(obj_id, rows, indices, pose, use_residual)
        return xyz

    def _posed_dynamic_object_xyz(self, obj_id, rows, indices, pose, use_residual):
        from main.dynamic.dynamic_canonical import canonical_offsets
        from main.dynamic.dynamic_recovery_freeze import residual_network

        local = self.dynamic_obj_local_xyz
        rotation, center = (value.to(self._xyz) for value in pose)
        obj_local = local.index_select(0, rows.to(local.device)).to(self._xyz)
        obj_local = obj_local + canonical_offsets(self, rows=indices)
        if use_residual and self.dynamic_residual_mlp is not None and self.active_dynamic_time is not None:
            object_ids = self.dynamic_obj_ids.index_select(0, rows).to(self._xyz.device)
            residual = residual_network(self, obj_id)(obj_local, object_ids, self.active_dynamic_time)
            obj_local = obj_local + residual
        return obj_local @ rotation.T + center[None, :]

    def dynamic_object_world_xyz(self, obj_id):
        """Read the selected object's centers in original row order for the active view."""
        rows = self.dynamic_object_rows(obj_id)
        indices = rows.to(device=self._xyz.device)
        pose = (self.active_dynamic_obj_poses or {}).get(obj_id)
        if pose is None or not rows.numel():
            return self._xyz.index_select(0, indices)
        return self._posed_dynamic_object_xyz(obj_id, rows, indices, pose, use_residual=True)

    def dynamic_canonical_regularization(self):
        from main.dynamic.dynamic_canonical import canonical_offsets
        ids = getattr(self, 'dynamic_obj_ids', None)
        poses = self.active_dynamic_obj_poses or {}
        selected = []
        if torch.is_tensor(ids) and len(ids) == len(self._xyz):
            for obj_id in poses:
                if int(obj_id) in (getattr(self, '_dynamic_recovery_started', None) or {}):
                    continue
                # Keep the original row-ordered reduction.
                selected.append(torch.nonzero(ids == int(obj_id), as_tuple=False).flatten())
        if not selected or not any(rows.numel() for rows in selected):
            return self._xyz.sum() * 0.
        rows = torch.cat(selected).sort().values.to(self._xyz.device)
        delta = canonical_offsets(self, rows=rows)
        return delta.square().sum(-1).mean()

    def set_active_dynamic_obj_poses(self, poses=None, frame_time=None):
        self.active_dynamic_obj_poses = poses
        self.active_dynamic_time = frame_time

    def dynamic_residual_regularization(self):
        if (
            self.dynamic_residual_mlp is None
            or self.active_dynamic_obj_poses is None
            or self.active_dynamic_time is None
            or self.dygs.numel() != self._xyz.shape[0]
            or self.dynamic_obj_ids.numel() != self._xyz.shape[0]
        ):
            return self._xyz.sum() * 0.0

        from main.dynamic.dynamic_canonical import canonical_offsets
        residual_losses = []
        for obj_id in self.active_dynamic_obj_poses.keys():
            if int(obj_id) in (getattr(self, '_dynamic_recovery_started', None) or {}):
                continue
            rows = self.dynamic_object_rows(obj_id)
            if not rows.numel():
                continue
            row_device = rows.to(self._xyz.device)
            local_xyz = self.dynamic_obj_local_xyz
            obj_local = local_xyz.index_select(0, rows.to(local_xyz.device)).to(self._xyz)
            obj_local = obj_local + canonical_offsets(self, rows=row_device)
            obj_ids_local = self.dynamic_obj_ids.index_select(0, rows).to(self._xyz.device)
            residual = self.dynamic_residual_mlp(
                obj_local, obj_ids_local, self.active_dynamic_time
            )
            residual_losses.append(torch.mean(residual ** 2))
        if not residual_losses:
            return self._xyz.sum() * 0.0
        return torch.stack(residual_losses).mean()

    def _bounded_dc_residual_config(self):
        training_cfg = self.config.get("Training", {}) if self.config is not None else {}
        enabled = bool(training_cfg.get("use_bounded_dc_residual", False))
        maximum = float(training_cfg.get("dc_residual_max", 0.08))
        return enabled, max(0.0, maximum)

    def _ensure_base_rgb(self):
        """Return immutable base RGB, creating a legacy-compatible fallback."""
        count = int(self._features_dc.shape[0])
        base_rgb = getattr(self, "_base_rgb", None)
        if torch.is_tensor(base_rgb) and base_rgb.shape == (count, 3):
            return base_rgb.to(device=self._features_dc.device, dtype=self._features_dc.dtype)
        # Existing checkpoints did not have base_rgb.  Treat their current DC
        # colour as the base so enabling the feature does not change them at load.
        self._base_rgb = SH2RGB(self._features_dc.detach()[:, 0, :]).detach()
        return self._base_rgb

    @property
    def get_base_rgb(self):
        return self._ensure_base_rgb()

    def _effective_features_dc_from_raw(self, features_dc, base_rgb=None):
        enabled, residual_max = self._bounded_dc_residual_config()
        if not enabled or residual_max <= 0.0 or features_dc.numel() == 0:
            return features_dc
        if base_rgb is None or base_rgb.shape != (features_dc.shape[0], 3):
            base_rgb = SH2RGB(features_dc.detach()[:, 0, :])
        base_rgb = base_rgb.to(device=features_dc.device, dtype=features_dc.dtype)
        raw_rgb = SH2RGB(features_dc[:, 0, :])
        bounded_rgb = base_rgb + residual_max * torch.tanh(
            (raw_rgb - base_rgb) / residual_max
        )
        return RGB2SH(bounded_rgb)[:, None, :]

    def get_effective_features_dc(self):
        raw = self._features_dc
        if getattr(self, '_temporal_appearance', None) is not None:
            from main.dynamic.dynamic_temporal_appearance import raw_temporal_appearance
            raw, _ = raw_temporal_appearance(self)
        return self._effective_features_dc_from_raw(
            raw, self._ensure_base_rgb()
        )

    def get_effective_features_rest(self):
        from main.mapping.gaussian_sh_guard import effective_sh_rest
        return effective_sh_rest(self._features_rest, self.config)

    @property
    def get_features(self):
        features_dc = self.get_effective_features_dc()
        features_rest = self.get_effective_features_rest()
        return torch.cat((features_dc, features_rest), dim=1)

    @property
    def get_opacity(self):
        raw = self._opacity
        if getattr(self, '_temporal_appearance', None) is not None:
            from main.dynamic.dynamic_temporal_appearance import raw_temporal_appearance
            _, raw = raw_temporal_appearance(self)
        opacity = self.opacity_activation(raw)
        visible = self.get_dynamic_visibility
        return opacity if visible is None else opacity * visible[:, None]

    @property
    def active_sg_degree(self):
        return 0

    @property
    def get_sg_axis(self):
        return torch.empty(
            (self._xyz.shape[0], 0, 3),
            dtype=self._xyz.dtype,
            device=self._xyz.device,
        )

    @property
    def get_sg_sharpness(self):
        return torch.empty(
            (self._xyz.shape[0], 0),
            dtype=self._xyz.dtype,
            device=self._xyz.device,
        )

    @property
    def get_sg_color(self):
        return torch.empty(
            (self._xyz.shape[0], 0, 3),
            dtype=self._xyz.dtype,
            device=self._xyz.device,
        )

    @property
    def get_scaling_with_3D_filter(self):
        scales = self.get_scaling
        if scales.shape[-1] == 1:
            scales = scales.repeat(1, 3)
        filter_3D = self._ensure_3D_filter()
        scales = torch.square(scales) + torch.square(filter_3D)
        return torch.sqrt(scales)

    @property
    def get_opacity_with_3D_filter(self):
        opacity = self.get_opacity
        scales = self.get_scaling
        if scales.shape[-1] == 1:
            scales = scales.repeat(1, 3)
        filter_3D = self._ensure_3D_filter()
        scales_square = torch.square(scales)
        det1 = scales_square.prod(dim=1)
        scales_after_square = scales_square + torch.square(filter_3D)
        det2 = scales_after_square.prod(dim=1).clamp_min(1e-12)
        coef = torch.sqrt(det1.clamp_min(1e-12) / det2)
        return opacity * coef[..., None]

    @property
    def get_scaling_n_opacity_with_3D_filter(self):
        opacity = self.get_opacity
        scales = self.get_scaling
        if scales.shape[-1] == 1:
            scales = scales.repeat(1, 3)
        filter_3D = self._ensure_3D_filter()
        scales_square = torch.square(scales)
        det1 = scales_square.prod(dim=1)
        scales_after_square = scales_square + torch.square(filter_3D)
        det2 = scales_after_square.prod(dim=1).clamp_min(1e-12)
        coef = torch.sqrt(det1.clamp_min(1e-12) / det2)
        return torch.sqrt(scales_after_square), opacity * coef[..., None]

    @torch.no_grad()
    def reset_3D_filter(self):
        self.filter_3D = torch.zeros(
            (self._xyz.shape[0], 1), device=self._xyz.device, dtype=self._xyz.dtype
        )

    @torch.no_grad()
    def compute_3D_filter(self, cameras):
        xyz = self.get_xyz
        if xyz.shape[0] == 0:
            self.reset_3D_filter()
            return
        current_filter = self._ensure_3D_filter()
        if not cameras:
            return

        filter_values = torch.full(
            (xyz.shape[0],), torch.inf, device=xyz.device, dtype=xyz.dtype
        )
        valid_points = torch.zeros((xyz.shape[0],), device=xyz.device, dtype=torch.bool)
        for camera in cameras:
            viewmatrix = camera.world_view_transform.to(device=xyz.device, dtype=xyz.dtype)
            xyz_h = torch.cat([xyz, torch.ones((xyz.shape[0], 1), device=xyz.device, dtype=xyz.dtype)], dim=1)
            xyz_cam = xyz_h @ viewmatrix
            z = xyz_cam[:, 2]
            valid_depth = torch.isfinite(z) & (z > 0.2)
            u = camera.fx * xyz_cam[:, 0] / z.clamp_min(1e-6) + camera.cx
            v = camera.fy * xyz_cam[:, 1] / z.clamp_min(1e-6) + camera.cy
            in_screen = (
                torch.isfinite(u)
                & torch.isfinite(v)
                & (u >= 0)
                & (u < camera.image_width)
                & (v >= 0)
                & (v < camera.image_height)
            )
            valid = valid_depth & in_screen
            focal_length = float(max(camera.fx, camera.fy))
            if focal_length <= 0.0:
                continue
            camera_filter = z / focal_length * (0.2 ** 0.5)
            filter_values = torch.where(
                valid, torch.minimum(filter_values, camera_filter), filter_values
            )
            valid_points |= valid

        if not torch.any(valid_points):
            return

        updated_values = torch.nan_to_num(
            filter_values[valid_points], nan=0.0, posinf=0.0, neginf=0.0
        ).clamp_min(0.0)
        current_filter[valid_points, 0] = updated_values
        self.filter_3D = current_filter

    def get_dygs_xyz(self):
        return self._xyz[self.dygs.to(device=self._xyz.device)]

    @torch.no_grad()
    def set_dynamic_object_data(self, start_idx, obj_ids, local_xyz, object_poses=None):
        end_idx = start_idx + len(obj_ids)
        if end_idx > self.dynamic_obj_ids.numel():
            return
        # Insertion provides world-space orientations. Store object-local
        # orientations so a later pose rotates each anisotropic Gaussian too.
        if object_poses is not None:
            ids = torch.as_tensor(obj_ids, dtype=torch.int, device=self._rotation.device)
            for obj_id, (rotation, _) in object_poses.items():
                mask = ids == int(obj_id)
                if not torch.any(mask):
                    continue
                quaternion = self._rotation_matrix_quaternion(
                    rotation.to(device=self._rotation.device, dtype=self._rotation.dtype)
                )
                inverse = quaternion * quaternion.new_tensor([1., -1., -1., -1.])
                orientations = self._rotation[start_idx:end_idx]
                orientations[mask] = self._compose_quaternions(inverse, orientations[mask])
        self.dynamic_obj_ids[start_idx:end_idx] = torch.as_tensor(
            obj_ids, dtype=torch.int, device="cpu"
        )
        self.dynamic_obj_local_xyz[start_idx:end_idx] = torch.as_tensor(
            local_xyz, dtype=torch.float32, device="cpu"
        )
        delta = getattr(self, '_dynamic_local_delta', None)
        if torch.is_tensor(delta) and len(delta) == len(self._xyz):
            delta[start_idx:end_idx] = 0.

    def prune_dynamic_objects(self, obj_ids):
        if self.dygs.numel() == 0 or self.dynamic_obj_ids.numel() == 0:
            return 0
        obj_ids = [int(obj_id) for obj_id in obj_ids if int(obj_id) >= 0]
        if not obj_ids:
            return 0
        obj_ids_tensor = torch.as_tensor(obj_ids, dtype=torch.int, device="cpu")
        match_obj = torch.isin(self.dynamic_obj_ids.cpu(), obj_ids_tensor)
        prune_mask = torch.logical_and(self.dygs.cpu(), match_obj)
        num_pruned = int(prune_mask.sum().item())
        if num_pruned > 0:
            self.prune_points(prune_mask.to(device=self._xyz.device))
        return num_pruned

    def get_covariance(self, scaling_modifier=1):
        return self.covariance_activation(
            self.get_scaling, scaling_modifier, self.get_rotation
        )

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def _dynamic_depth_mask(self, cam, tracked_only=False):
        dynamic_mask = getattr(cam, "dynamic_image_mask", None)
        if dynamic_mask is None and not tracked_only:
            dynamic_mask = getattr(cam, "dynamic_init_image_mask", None)
        if dynamic_mask is None:
            return None
        if isinstance(dynamic_mask, torch.Tensor):
            dynamic_mask = dynamic_mask.detach().cpu().numpy()
        return np.asarray(dynamic_mask, dtype=bool)

    def _apply_dynamic_depth_mask(self, cam, depth_np, keep_dynamic=False):
        training_cfg = self.config.get("Training", {}) if self.config is not None else {}
        if not training_cfg.get("use_dynamic_mask_for_initialization", True):
            return depth_np

        if training_cfg.get("use_dynamic_reconstruction_mask", False):
            from main.dynamic.dynamic_masks import reconstruction_dynamic_mask
            dynamic_mask = reconstruction_dynamic_mask(
                cam, self.config, include_candidates=not keep_dynamic)
            if torch.is_tensor(dynamic_mask):
                dynamic_mask = dynamic_mask.detach().cpu().numpy()
            if dynamic_mask is not None:
                dynamic_mask = np.asarray(dynamic_mask, dtype=bool)
        else:
            dynamic_mask = self._dynamic_depth_mask(cam, tracked_only=keep_dynamic)
        if dynamic_mask is None:
            if keep_dynamic:
                return np.zeros_like(depth_np, dtype=np.float32)
            return depth_np
        if dynamic_mask.shape != depth_np.shape:
            if keep_dynamic:
                return np.zeros_like(depth_np, dtype=np.float32)
            return depth_np

        depth_np = np.array(depth_np, dtype=np.float32, copy=True)
        if keep_dynamic:
            depth_np[~dynamic_mask] = 0.0
        else:
            depth_np[dynamic_mask] = 0.0
        return depth_np

    def create_pcd_from_image(
        self,
        cam_info,
        init=False,
        scale=2.0,
        depthmap=None,
        add_dygs=False,
        add_filter_context=None,
    ):
        cam = cam_info
        image_ab = (torch.exp(cam.exposure_a)) * cam.original_image + cam.exposure_b
        image_ab = torch.clamp(image_ab, 0.0, 1.0)
        rgb_raw = (image_ab * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy()
        if add_dygs and self.config["Training"].get(
            "dynamic_gaussian_source", "lidar_dynamic_points"
        ) == "lidar_dynamic_points":
            return self._create_dynamic_pcd_from_lidar_boxes(cam, rgb_raw, init)

        if depthmap is not None:
            depthmap = self._apply_dynamic_depth_mask(
                cam, depthmap, keep_dynamic=add_dygs
            )
            rgb = o3d.geometry.Image(rgb_raw.astype(np.uint8))
            depth = o3d.geometry.Image(depthmap.astype(np.float32))
        else:
            depth_raw = cam.depth
            if depth_raw is None:
                depth_raw = np.empty((cam.image_height, cam.image_width))

            if self.config["Dataset"]["sensor_type"] == "monocular":
                depth_raw = (
                    np.ones_like(depth_raw)
                    + (np.random.randn(depth_raw.shape[0], depth_raw.shape[1]) - 0.5)
                    * 0.05
                ) * scale

            depth_raw = self._apply_dynamic_depth_mask(
                cam, depth_raw, keep_dynamic=add_dygs
            )
            rgb = o3d.geometry.Image(rgb_raw.astype(np.uint8))
            depth = o3d.geometry.Image(depth_raw.astype(np.float32))

        return self.create_pcd_from_image_and_depth(
            cam,
            rgb,
            depth,
            init,
            add_dygs=add_dygs,
            add_filter_context=add_filter_context,
        )

    def _filter_dynamic_points_by_3d_boxes(self, cam, new_xyz, new_rgb):
        boxes = [box for box in (getattr(cam, "dynamic_boxes3d", None) or [])
                 if not box.get('_observation_recovery_render_only', False)]
        lidar_extrinsic = getattr(cam, "lidar_extrinsic", None)
        if not boxes or lidar_extrinsic is None or new_xyz.shape[0] == 0:
            return new_xyz[:0], new_rgb[:0]

        w2c = getWorld2View2(cam.R, cam.T).detach().cpu().numpy()
        lidar_extrinsic = np.asarray(lidar_extrinsic, dtype=np.float32)
        cam_to_lidar = np.linalg.inv(lidar_extrinsic)

        points_h = np.concatenate(
            [new_xyz.astype(np.float32), np.ones((new_xyz.shape[0], 1), dtype=np.float32)],
            axis=1,
        )
        points_cam = (w2c @ points_h.T).T
        points_lidar = (cam_to_lidar @ points_cam.T).T[:, :3]

        keep = np.zeros((points_lidar.shape[0],), dtype=bool)
        for box in boxes:
            if "box_min" not in box or "box_max" not in box:
                continue
            box_min = np.asarray(box["box_min"], dtype=np.float32)
            box_max = np.asarray(box["box_max"], dtype=np.float32)
            inside = np.all(
                (points_lidar >= box_min[None, :])
                & (points_lidar <= box_max[None, :]),
                axis=1,
            )
            keep = np.logical_or(keep, inside)

        return new_xyz[keep], new_rgb[keep]

    def _empty_pcd_tensors(self):
        scale_dim = 1 if self.isotropic else 3
        device = self._xyz.device
        return (
            torch.empty((0, 3), dtype=torch.float32, device=device),
            torch.empty(
                (0, 3, (self.max_sh_degree + 1) ** 2),
                dtype=torch.float32,
                device=device,
            ),
            torch.empty((0, scale_dim), dtype=torch.float32, device=device),
            torch.empty((0, 4), dtype=torch.float32, device=device),
            torch.empty((0, 1), dtype=torch.float32, device=device),
        )

    def _arrays_to_gaussian_tensors(self, new_xyz, new_rgb, point_size):
        if new_xyz.shape[0] == 0:
            return self._empty_pcd_tensors()

        pcd = BasicPointCloud(
            points=new_xyz, colors=new_rgb, normals=np.zeros((new_xyz.shape[0], 3))
        )
        self.ply_input = pcd

        device = self._xyz.device
        fused_point_cloud = torch.from_numpy(np.asarray(pcd.points)).to(device=device, dtype=torch.float32)
        fused_color = RGB2SH(torch.from_numpy(np.asarray(pcd.colors)).to(device=device, dtype=torch.float32))
        features = torch.zeros(
            (fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2),
            dtype=torch.float32, device=device,
        )
        features[:, :3, 0] = fused_color
        features[:, 3:, 1:] = 0.0

        dist2 = (
            torch.clamp_min(
                distCUDA2(fused_point_cloud),
                0.0000001,
            )
            * point_size
        )
        scales = torch.log(torch.sqrt(dist2))[..., None]
        if not self.isotropic:
            scales = scales.repeat(1, 3)

        rots = torch.zeros((fused_point_cloud.shape[0], 4), device=device)
        rots[:, 0] = 1
        opacities = inverse_sigmoid(
            0.05 # 0.5
            * torch.ones(
                (fused_point_cloud.shape[0], 1), dtype=torch.float, device=device
            )
        )
        return fused_point_cloud, features, scales, rots, opacities

    def _camera_project_points(self, cam, points_world):
        if points_world.shape[0] == 0:
            return (
                np.empty((0, 2), dtype=np.int32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=bool),
            )
        W2C = getWorld2View2(cam.R, cam.T).detach().cpu().numpy()
        points_h = np.concatenate(
            [
                points_world.astype(np.float32),
                np.ones((points_world.shape[0], 1), dtype=np.float32),
            ],
            axis=1,
        )
        points_cam = (W2C @ points_h.T).T[:, :3]
        z = points_cam[:, 2].astype(np.float32)
        valid = z > 1e-4
        u = np.zeros_like(z, dtype=np.float32)
        v = np.zeros_like(z, dtype=np.float32)
        u[valid] = cam.fx * points_cam[valid, 0] / z[valid] + cam.cx
        v[valid] = cam.fy * points_cam[valid, 1] / z[valid] + cam.cy
        ui = np.rint(u).astype(np.int32)
        vi = np.rint(v).astype(np.int32)
        valid = (
            valid
            & (ui >= 0)
            & (ui < cam.image_width)
            & (vi >= 0)
            & (vi < cam.image_height)
        )
        return np.stack([ui, vi], axis=1), z, valid

    def _dedup_new_points_by_pixel_depth(self, cam, new_xyz, new_rgb):
        if new_xyz.shape[0] == 0:
            return new_xyz, new_rgb
        pixels, depths, valid = self._camera_project_points(cam, new_xyz)
        best = {}
        keep_indices = []
        for idx in range(new_xyz.shape[0]):
            if not valid[idx]:
                keep_indices.append(idx)
                continue
            key = (int(pixels[idx, 0]), int(pixels[idx, 1]))
            depth = float(depths[idx])
            prev = best.get(key)
            if prev is None or depth < prev[1]:
                best[key] = (idx, depth)
        keep_indices.extend(item[0] for item in best.values())
        if not keep_indices:
            return new_xyz[:0], new_rgb[:0]
        keep_indices = np.asarray(sorted(set(keep_indices)), dtype=np.int64)
        return new_xyz[keep_indices], new_rgb[keep_indices]

    def _filter_new_points_with_render_alpha(
        self, cam, new_xyz, new_rgb, render_alpha=None, alpha_threshold=0.9
    ):
        if new_xyz.shape[0] == 0 or render_alpha is None:
            return new_xyz, new_rgb
        if isinstance(render_alpha, torch.Tensor):
            alpha_np = render_alpha.detach().float().cpu().numpy()
        else:
            alpha_np = np.asarray(render_alpha, dtype=np.float32)
        if alpha_np.ndim == 3:
            alpha_np = alpha_np[0]
        if alpha_np.shape != (cam.image_height, cam.image_width):
            return new_xyz, new_rgb
        pixels, _, valid = self._camera_project_points(cam, new_xyz)
        keep = np.ones((new_xyz.shape[0],), dtype=bool)
        valid_idx = np.nonzero(valid)[0]
        if valid_idx.size > 0:
            alpha_vals = alpha_np[pixels[valid_idx, 1], pixels[valid_idx, 0]]
            keep[valid_idx] = alpha_vals < float(alpha_threshold)
        return new_xyz[keep], new_rgb[keep]

    @staticmethod
    def _render_map_to_numpy(render_map):
        if render_map is None:
            return None
        if isinstance(render_map, torch.Tensor):
            render_map = render_map.detach().float().cpu().numpy()
        else:
            render_map = np.asarray(render_map, dtype=np.float32)
        while render_map.ndim > 2 and render_map.shape[0] == 1:
            render_map = render_map[0]
        return render_map if render_map.ndim == 2 else None

    def _filter_new_points_with_render_depth(
        self,
        cam,
        new_xyz,
        new_rgb,
        render_depth=None,
        render_alpha=None,
        alpha_threshold=0.8,
        absolute_tolerance=0.15,
        relative_tolerance=0.01,
        front_margin=0.2,
        behind_margin=0.3,
        keep_ambiguous=False,
        min_render_depth=0.1,
    ):
        input_count = int(new_xyz.shape[0])
        empty_stats = {
            "input": input_count,
            "kept": input_count,
            "no_coverage": input_count,
            "front": 0,
            "duplicate": 0,
            "behind": 0,
            "ambiguous": 0,
        }
        if input_count == 0:
            self.last_mapping_add_depth_filter_stats = empty_stats
            return new_xyz, new_rgb

        depth_np = self._render_map_to_numpy(render_depth)
        alpha_np = self._render_map_to_numpy(render_alpha)
        expected_shape = (cam.image_height, cam.image_width)
        if (
            depth_np is None
            or alpha_np is None
            or depth_np.shape != expected_shape
            or alpha_np.shape != expected_shape
        ):
            self.last_mapping_add_depth_filter_stats = empty_stats
            return new_xyz, new_rgb

        pixels, new_depths, projected = self._camera_project_points(cam, new_xyz)
        sampled_depth = np.zeros((input_count,), dtype=np.float32)
        sampled_alpha = np.zeros((input_count,), dtype=np.float32)
        projected_idx = np.nonzero(projected)[0]
        if projected_idx.size > 0:
            sampled_depth[projected_idx] = depth_np[
                pixels[projected_idx, 1], pixels[projected_idx, 0]
            ]
            sampled_alpha[projected_idx] = alpha_np[
                pixels[projected_idx, 1], pixels[projected_idx, 0]
            ]

        reliable = (
            projected
            & np.isfinite(new_depths)
            & np.isfinite(sampled_depth)
            & np.isfinite(sampled_alpha)
            & (sampled_depth > float(min_render_depth))
            & (sampled_alpha >= float(alpha_threshold))
        )
        tolerance = np.maximum(
            float(absolute_tolerance),
            float(relative_tolerance) * np.maximum(sampled_depth, 0.0),
        )
        depth_delta = new_depths - sampled_depth
        duplicate = reliable & (np.abs(depth_delta) <= tolerance)
        front_limit = np.maximum(float(front_margin), tolerance)
        behind_limit = np.maximum(float(behind_margin), tolerance)
        front = reliable & (depth_delta < -front_limit)
        behind = reliable & (depth_delta > behind_limit)
        ambiguous = reliable & ~(duplicate | front | behind)

        keep = ~reliable | front
        if keep_ambiguous:
            keep |= ambiguous
        stats = {
            "input": input_count,
            "kept": int(keep.sum()),
            "no_coverage": int((~reliable).sum()),
            "front": int(front.sum()),
            "duplicate": int(duplicate.sum()),
            "behind": int(behind.sum()),
            "ambiguous": int(ambiguous.sum()),
        }
        self.last_mapping_add_depth_filter_stats = stats
        return new_xyz[keep], new_rgb[keep]

    def _dedup_new_points_by_existing_neighbors(
        self, new_xyz, new_rgb, existing_xyz=None, neighbor_radius=0.0
    ):
        if (
            new_xyz.shape[0] == 0
            or existing_xyz is None
            or float(neighbor_radius) <= 0.0
        ):
            return new_xyz, new_rgb
        existing_xyz = np.asarray(existing_xyz, dtype=np.float32)
        if existing_xyz.shape[0] == 0:
            return new_xyz, new_rgb
        try:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(existing_xyz)
            kdtree = o3d.geometry.KDTreeFlann(pcd)
        except Exception:
            return new_xyz, new_rgb
        keep = np.ones((new_xyz.shape[0],), dtype=bool)
        for idx, point in enumerate(new_xyz.astype(np.float32)):
            count, _, _ = kdtree.search_radius_vector_3d(point, float(neighbor_radius))
            if count > 0:
                keep[idx] = False
        return new_xyz[keep], new_rgb[keep]

    def _filter_mapping_new_points(
        self,
        cam,
        new_xyz,
        new_rgb,
        render_alpha=None,
        render_depth=None,
        existing_xyz=None,
    ):
        training_cfg = self.config.get("Training", {}) if self.config is not None else {}
        if new_xyz.shape[0] == 0:
            if training_cfg.get("use_mapping_add_depth_consistency", False):
                self.last_mapping_add_depth_filter_stats = {
                    "input": 0,
                    "kept": 0,
                    "no_coverage": 0,
                    "front": 0,
                    "duplicate": 0,
                    "behind": 0,
                    "ambiguous": 0,
                }
            return new_xyz, new_rgb
        if training_cfg.get("mapping_add_dedup_same_pixel", True):
            new_xyz, new_rgb = self._dedup_new_points_by_pixel_depth(
                cam, new_xyz, new_rgb
            )
        if training_cfg.get("use_mapping_add_depth_consistency", False):
            new_xyz, new_rgb = self._filter_new_points_with_render_depth(
                cam,
                new_xyz,
                new_rgb,
                render_depth=render_depth,
                render_alpha=render_alpha,
                alpha_threshold=float(
                    training_cfg.get(
                        "mapping_add_depth_existing_alpha_threshold", 0.8
                    )
                ),
                absolute_tolerance=float(
                    training_cfg.get(
                        "mapping_add_depth_consistency_threshold", 0.15
                    )
                ),
                relative_tolerance=float(
                    training_cfg.get(
                        "mapping_add_depth_relative_threshold", 0.01
                    )
                ),
                front_margin=float(
                    training_cfg.get("mapping_add_depth_front_margin", 0.2)
                ),
                behind_margin=float(
                    training_cfg.get("mapping_add_depth_behind_margin", 0.3)
                ),
                keep_ambiguous=bool(
                    training_cfg.get("mapping_add_depth_keep_ambiguous", False)
                ),
                min_render_depth=float(
                    training_cfg.get("mapping_add_depth_min_render_depth", 0.1)
                ),
            )
        if training_cfg.get("use_mapping_add_low_alpha_only", True):
            new_xyz, new_rgb = self._filter_new_points_with_render_alpha(
                cam,
                new_xyz,
                new_rgb,
                render_alpha=render_alpha,
                alpha_threshold=float(
                    training_cfg.get("mapping_add_low_alpha_threshold", 0.9)
                ),
            )
        if training_cfg.get("mapping_add_near_neighbor_dedup", True):
            new_xyz, new_rgb = self._dedup_new_points_by_existing_neighbors(
                new_xyz,
                new_rgb,
                existing_xyz=existing_xyz,
                neighbor_radius=float(
                    training_cfg.get("mapping_add_near_neighbor_radius", 0.15)
                ),
            )
        return new_xyz, new_rgb

    def _create_dynamic_pcd_from_lidar_boxes(self, cam, rgb_raw, init=False):
        boxes = [box for box in (getattr(cam, "dynamic_boxes3d", None) or [])
                 if not box.get('_observation_recovery_render_only', False)]
        lidar = getattr(cam, "lidar", None)
        lidar_extrinsic = getattr(cam, "lidar_extrinsic", None)
        if not boxes or lidar is None or lidar_extrinsic is None:
            return self._empty_pcd_tensors()

        point_indices = []
        for box in boxes:
            indices = box.get("point_indices", None)
            if indices is None or len(indices) == 0:
                continue
            indices = np.asarray(indices, dtype=np.int64).reshape(-1)
            indices = indices[
                (indices >= 0) & (indices < np.asarray(lidar).shape[0])
            ]
            if indices.size == 0:
                continue
            if self.config["Training"].get("dynamic_filter_ground_points", True):
                box_min = np.asarray(box.get("box_min", [0.0, 0.0, -np.inf]), dtype=np.float32)
                ground_margin = float(
                    self.config["Training"].get(
                        "dynamic_lidar_ground_filter_margin", 0.25
                    )
                )
                if ground_margin > 0.0:
                    points_lidar_box = np.asarray(lidar[indices, :3], dtype=np.float32)
                    keep = None
                    if self.config["Training"].get("use_sam2_dynamic", False):
                        from main.dynamic.sam2_geometry import sam2_surface_ground_keep
                        keep = sam2_surface_ground_keep(
                            points_lidar_box, box, int(cam.uid), self.config["Training"])
                    if keep is None:
                        keep = points_lidar_box[:, 2] > float(box_min[2] + ground_margin)
                    indices = indices[keep]
            if indices.size > 0:
                point_indices.append(indices)
        if not point_indices:
            return self._empty_pcd_tensors()

        point_indices = np.unique(np.concatenate(point_indices))
        point_indices = point_indices[
            (point_indices >= 0) & (point_indices < np.asarray(lidar).shape[0])
        ]
        if point_indices.size == 0:
            return self._empty_pcd_tensors()

        points_lidar = np.asarray(lidar[point_indices, :3], dtype=np.float32)
        lidar_extrinsic = np.asarray(lidar_extrinsic, dtype=np.float32)
        points_h = np.concatenate(
            [points_lidar, np.ones((points_lidar.shape[0], 1), dtype=np.float32)],
            axis=1,
        )
        points_cam = (lidar_extrinsic @ points_h.T).T[:, :3]

        c2w = np.linalg.inv(getWorld2View2(cam.R, cam.T).detach().cpu().numpy())
        points_cam_h = np.concatenate(
            [points_cam, np.ones((points_cam.shape[0], 1), dtype=np.float32)], axis=1
        )
        new_xyz = (c2w @ points_cam_h.T).T[:, :3].astype(np.float32)

        z = points_cam[:, 2]
        valid_z = z > 0.1
        u = np.zeros_like(z, dtype=np.float32)
        v = np.zeros_like(z, dtype=np.float32)
        u[valid_z] = cam.fx * points_cam[valid_z, 0] / z[valid_z] + cam.cx
        v[valid_z] = cam.fy * points_cam[valid_z, 1] / z[valid_z] + cam.cy
        ui = np.rint(u).astype(np.int32)
        vi = np.rint(v).astype(np.int32)
        visible = (
            valid_z
            & (ui >= 0)
            & (ui < cam.image_width)
            & (vi >= 0)
            & (vi < cam.image_height)
        )
        new_rgb = np.full((new_xyz.shape[0], 3), 0.45, dtype=np.float32)
        if np.any(visible):
            new_rgb[visible] = rgb_raw[vi[visible], ui[visible], :].astype(np.float32) / 255.0
            mean_rgb = np.mean(new_rgb[visible], axis=0)
            new_rgb[~visible] = mean_rgb[None, :]

        if init:
            downsample_factor = self.config["Dataset"]["pcd_downsample_init"]
        else:
            downsample_factor = self.config["Dataset"]["pcd_downsample"]
        stride = int(
            self.config["Training"].get("dynamic_gaussian_lidar_point_stride", 1)
        )
        stride = max(1, stride)
        if stride > 1:
            new_xyz = new_xyz[::stride]
            new_rgb = new_rgb[::stride]
            points_cam = points_cam[::stride]

        if self.config["Training"].get("use_dynamic_surface_initialization", False):
            return self._dynamic_surface_gaussian_tensors(new_xyz, new_rgb, points_cam, cam)

        point_size = self.config["Dataset"]["point_size"]
        if "adaptive_pointsize" in self.config["Dataset"]:
            if self.config["Dataset"]["adaptive_pointsize"] and new_xyz.shape[0] > 0:
                point_size = min(0.05, point_size * np.median(np.maximum(z, 0.1)))
        point_size = float(
            self.config["Training"].get("dynamic_gaussian_lidar_point_size", point_size)
        )
        return self._arrays_to_gaussian_tensors(new_xyz, new_rgb, point_size)

    def _dynamic_surface_gaussian_tensors(self, new_xyz, new_rgb, points_camera, cam):
        from main.dynamic.dynamic_gaussian_initialization import dynamic_surface_initialization

        initial = dynamic_surface_initialization(
            points_camera, cam.fx, cam.fy, self.config["Training"])
        new_xyz = new_xyz[initial.valid_mask]
        new_rgb = new_rgb[initial.valid_mask]
        if not len(new_xyz):
            return self._empty_pcd_tensors()
        # Keep the existing point/color/feature interface. Only the opt-in
        # dynamic branch receives the independent scale and opacity seed.
        self.ply_input = BasicPointCloud(
            points=new_xyz, colors=new_rgb, normals=np.zeros_like(new_xyz))
        device = self._xyz.device
        xyz = torch.as_tensor(new_xyz, dtype=torch.float32, device=device)
        colors = RGB2SH(torch.as_tensor(new_rgb, dtype=torch.float32, device=device))
        features = torch.zeros((len(xyz), 3, (self.max_sh_degree + 1) ** 2),
                               dtype=torch.float32, device=device)
        features[:, :, 0] = colors
        scales = torch.as_tensor(initial.world_sigma, dtype=torch.float32, device=device).log()[:, None]
        if not self.isotropic:
            scales = scales.repeat(1, 3)
        rotations = torch.zeros((len(xyz), 4), dtype=torch.float32, device=device)
        rotations[:, 0] = 1
        opacities = inverse_sigmoid(torch.full(
            (len(xyz), 1), initial.opacity, dtype=torch.float32, device=device))
        return xyz, features, scales, rotations, opacities

    def create_pcd_from_image_and_depth(
        self,
        cam,
        rgb,
        depth,
        init=False,
        add_dygs=False,
        add_filter_context=None,
    ):
        if init:
            downsample_factor = self.config["Dataset"]["pcd_downsample_init"]
        else:
            downsample_factor = self.config["Dataset"]["pcd_downsample"]
        point_size = self.config["Dataset"]["point_size"]
        if "adaptive_pointsize" in self.config["Dataset"]:
            if self.config["Dataset"]["adaptive_pointsize"]:
                depth_np = np.asarray(depth)
                valid_depth = depth_np[depth_np > 0]
                if valid_depth.size > 0:
                    point_size = min(0.05, point_size * np.median(valid_depth))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            rgb,
            depth,
            depth_scale=1.0,
            depth_trunc=100.0,
            convert_rgb_to_intensity=False,
        )

        W2C = getWorld2View2(cam.R, cam.T).cpu().numpy()
        pcd_tmp = o3d.geometry.PointCloud.create_from_rgbd_image(
            rgbd,
            o3d.camera.PinholeCameraIntrinsic(
                cam.image_width,
                cam.image_height,
                cam.fx,
                cam.fy,
                cam.cx,
                cam.cy,
            ),
            extrinsic=W2C,
            project_valid_depth_only=True,
        )
        pcd_tmp = pcd_tmp.random_down_sample(1.0 / downsample_factor)
        new_xyz = np.asarray(pcd_tmp.points)
        new_rgb = np.asarray(pcd_tmp.colors)
        if add_dygs:
            new_xyz, new_rgb = self._filter_dynamic_points_by_3d_boxes(
                cam, new_xyz, new_rgb
            )
        elif add_filter_context is not None:
            new_xyz, new_rgb = self._filter_mapping_new_points(
                cam,
                new_xyz,
                new_rgb,
                render_alpha=add_filter_context.get("render_alpha", None),
                render_depth=add_filter_context.get("render_depth", None),
                existing_xyz=add_filter_context.get("existing_visible_xyz", None),
            )
        if new_xyz.shape[0] == 0:
            return self._empty_pcd_tensors()
        return self._arrays_to_gaussian_tensors(new_xyz, new_rgb, point_size)

    def init_lr(self, spatial_lr_scale):
        self.spatial_lr_scale = spatial_lr_scale

    def extend_from_pcd(
        self,
        fused_point_cloud,
        features,
        scales,
        rots,
        opacities,
        kf_id,
        add_dygs=False,
        densified_once=False,
        monocular_depth_seed=False,
    ):
        if fused_point_cloud.shape[0] == 0:
            return
        new_xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        new_features_dc = nn.Parameter(
            features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True)
        )
        new_base_rgb = SH2RGB(new_features_dc.detach()[:, 0, :])
        new_features_rest = nn.Parameter(
            features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True)
        )
        new_scaling = nn.Parameter(scales.requires_grad_(True))
        new_rotation = nn.Parameter(rots.requires_grad_(True))
        new_opacity = nn.Parameter(opacities.requires_grad_(True))

        new_unique_kfIDs = torch.ones((new_xyz.shape[0])).int() * kf_id
        new_n_obs = torch.zeros((new_xyz.shape[0])).int()
        new_dygs = torch.full((new_xyz.shape[0],), bool(add_dygs), dtype=torch.bool)
        new_densified_once = torch.full(
            (new_xyz.shape[0],), bool(densified_once), dtype=torch.bool
        )
        provenance = ({"new_monocular_depth_seed": torch.ones(len(new_xyz), dtype=torch.bool)}
                      if monocular_depth_seed else {})
        self.densification_postfix(
            new_xyz,
            new_features_dc,
            new_features_rest,
            new_opacity,
            new_scaling,
            new_rotation,
            new_base_rgb=new_base_rgb,
            new_kf_ids=new_unique_kfIDs,
            new_n_obs=new_n_obs,
            new_dygs=new_dygs,
            new_densified_once=new_densified_once,
            **provenance,
        )

    def extend_from_pcd_seq(
        self,
        cam_info,
        kf_id=-1,
        init=False,
        scale=2.0,
        depthmap=None,
        add_dygs=False,
        add_filter_context=None,
    ):
        fused_point_cloud, features, scales, rots, opacities = (
            self.create_pcd_from_image(
                cam_info,
                init,
                scale=scale,
                depthmap=depthmap,
                add_dygs=add_dygs,
                add_filter_context=add_filter_context,
            )
        )
        self.extend_from_pcd(
            fused_point_cloud, features, scales, rots, opacities, kf_id, add_dygs=add_dygs
        )

    def training_setup(self, training_args):
        from main.mapping.gaussian_sh_schedule import rest_lr_scale
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        training_cfg = self.config.get("Training", {}) if self.config is not None else {}
        self.use_sparse_gaussian_adam = bool(
            training_cfg.get("use_sparse_gaussian_adam", False)
            or training_cfg.get("use_dynamic_gaussians", False)
        )
        from main.dynamic.dynamic_canonical import ensure_canonical_parameter
        dynamic_delta = ensure_canonical_parameter(self)
        self.split_xyz_optimizer = bool(
            training_cfg.get("lidar_gaussian_position_two_optimizers", False)
            and training_cfg.get("use_lidar_gaussian_position_loss", False)
        )
        xyz_group = {
            "params": [self._xyz],
            "lr": training_args.position_lr_init * self.spatial_lr_scale,
            "name": "xyz",
        }
        l = [
            {"params": [dynamic_delta], "lr": float(training_cfg.get(
                'dynamic_canonical_lr', training_args.position_lr_init)), "name": "dynamic_local"},
            {
                "params": [self._features_dc],
                "lr": training_args.feature_lr,
                "name": "f_dc",
            },
            {
                "params": [self._features_rest],
                "lr": training_args.feature_lr / 20.0 * rest_lr_scale(self.config),
                "name": "f_rest",
            },
            {
                "params": [self._opacity],
                "lr": training_args.opacity_lr,
                "name": "opacity",
            },
            {
                "params": [self._scaling],
                "lr": training_args.scaling_lr * self.spatial_lr_scale,
                "name": "scaling",
            },
            {
                "params": [self._rotation],
                "lr": training_args.rotation_lr,
                "name": "rotation",
            },
        ]
        if self.split_xyz_optimizer:
            optimizer_cls = SparseGaussianAdam if self.use_sparse_gaussian_adam else torch.optim.Adam
            self.xyz_optimizer = optimizer_cls([xyz_group], lr=0.0, eps=1e-15)
        else:
            l.insert(0, xyz_group)
            self.xyz_optimizer = None
        optimizer_cls = SparseGaussianAdam if self.use_sparse_gaussian_adam else torch.optim.Adam
        self.optimizer = optimizer_cls(l, lr=0.0, eps=1e-15)
        exact_adam = training_cfg.get("use_exact_sparse_gaussian_adam", False)
        if type(exact_adam) is not bool:
            raise ValueError("Training.use_exact_sparse_gaussian_adam must be boolean")
        for optimizer in (self.optimizer, self.xyz_optimizer):
            if isinstance(optimizer, SparseGaussianAdam):
                import weakref
                optimizer._recovery_owner = weakref.ref(self)
                optimizer._exact_cuda = exact_adam
        if self.dynamic_residual_mlp is not None:
            dynamic_residual_lr = self.config["Training"].get(
                "dynamic_residual_mlp_lr", training_args.position_lr_init * 0.1
            )
            self.dynamic_residual_optimizer = torch.optim.Adam(
                self.dynamic_residual_mlp.parameters(),
                lr=float(dynamic_residual_lr),
                eps=1e-15,
            )
        else:
            self.dynamic_residual_optimizer = None
        self.xyz_scheduler_args = get_expon_lr_func(
            lr_init=training_args.position_lr_init * self.spatial_lr_scale,
            lr_final=training_args.position_lr_final * self.spatial_lr_scale,
            lr_delay_mult=training_args.position_lr_delay_mult,
            max_steps=training_args.position_lr_max_steps,
        )

        self.lr_init = training_args.position_lr_init * self.spatial_lr_scale
        self.lr_final = training_args.position_lr_final * self.spatial_lr_scale
        self.lr_delay_mult = training_args.position_lr_delay_mult
        self.max_steps = training_args.position_lr_max_steps

    def update_learning_rate(self, iteration):
        """Learning rate scheduling per step"""
        xyz_optimizer = self.xyz_optimizer if self.xyz_optimizer is not None else self.optimizer
        for param_group in xyz_optimizer.param_groups:
            if param_group["name"] == "xyz":
                # lr = self.xyz_scheduler_args(iteration)
                lr = helper(
                    iteration,
                    lr_init=self.lr_init,
                    lr_final=self.lr_final,
                    lr_delay_mult=self.lr_delay_mult,
                    max_steps=self.max_steps,
                )

                param_group["lr"] = lr
                return lr

    def _optimizers_for_point_params(self):
        optimizers = []
        if self.xyz_optimizer is not None:
            optimizers.append(self.xyz_optimizer)
        if self.optimizer is not None:
            optimizers.append(self.optimizer)
        return optimizers

    def set_optimizer_visibility(self, visibility_mask, num_rows=None):
        from main.dynamic.dynamic_recovery_freeze import recovery_rows
        frozen = recovery_rows(self, training=True)
        if frozen is not None:
            visibility_mask = (~frozen if visibility_mask is None else
                               visibility_mask.to(frozen.device).bool() & ~frozen)
        for optimizer in self._optimizers_for_point_params():
            optimizer._recovery_frozen_mask = frozen
            if hasattr(optimizer, "set_visibility"):
                optimizer.set_visibility(visibility_mask, num_rows=num_rows)

    def clear_optimizer_visibility(self):
        for optimizer in self._optimizers_for_point_params():
            if hasattr(optimizer, "clear_visibility"):
                optimizer.clear_visibility()

    def _freeze_nonvisible_fill_geometry_enabled(self):
        training_cfg = self.config.get("Training", {}) if self.config is not None else {}
        return bool(
            training_cfg.get("freeze_lidar_nonvisible_fill_geometry", False)
        )

    def _nonvisible_fill_mask(self, device=None):
        if self.unique_kfIDs is None or self.unique_kfIDs.numel() == 0:
            return None
        if self.unique_kfIDs.numel() != self._xyz.shape[0]:
            return None
        mask = self.unique_kfIDs < 0
        if not torch.any(mask):
            return None
        if device is not None:
            mask = mask.to(device=device)
        return mask

    def freeze_lidar_nonvisible_fill_geometry_grads(self):
        if not self._freeze_nonvisible_fill_geometry_enabled():
            return
        geometry_names = {"xyz", "scaling", "rotation"}
        for optimizer in self._optimizers_for_point_params():
            for group in optimizer.param_groups:
                if group.get("name", "") not in geometry_names:
                    continue
                if not group.get("params"):
                    continue
                param = group["params"][0]
                mask = self._nonvisible_fill_mask(device=param.device)
                if mask is None or mask.numel() != param.shape[0]:
                    continue
                if param.grad is not None:
                    param.grad[mask] = 0
                state = optimizer.state.get(param, None)
                if state is None:
                    continue
                for state_name in ("exp_avg", "exp_avg_sq"):
                    state_tensor = state.get(state_name, None)
                    if (
                        torch.is_tensor(state_tensor)
                        and state_tensor.ndim > 0
                        and state_tensor.shape[0] == mask.numel()
                    ):
                        state_tensor[mask] = 0

    def _exclude_lidar_nonvisible_fill_from_selection(self, selected_pts_mask):
        from main.dynamic.dynamic_recovery_freeze import recovery_rows
        frozen = recovery_rows(self, training=True)
        if frozen is not None and len(frozen) == len(selected_pts_mask):
            selected_pts_mask = selected_pts_mask & ~frozen.to(selected_pts_mask.device)
        if not self._freeze_nonvisible_fill_geometry_enabled():
            return selected_pts_mask
        nonvisible_fill = self._nonvisible_fill_mask(device=selected_pts_mask.device)
        if nonvisible_fill is None or nonvisible_fill.numel() != selected_pts_mask.numel():
            return selected_pts_mask
        return torch.logical_and(selected_pts_mask, ~nonvisible_fill)

    def construct_list_of_attributes(self):
        l = ["x", "y", "z", "nx", "ny", "nz"]
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1] * self._features_dc.shape[2]):
            l.append("f_dc_{}".format(i))
        for i in range(self._features_rest.shape[1] * self._features_rest.shape[2]):
            l.append("f_rest_{}".format(i))
        l.append("opacity")
        for i in range(self._scaling.shape[1]):
            l.append("scale_{}".format(i))
        for i in range(self._rotation.shape[1]):
            l.append("rot_{}".format(i))
        l.append("filter_3D")
        return l

    def save_dynamic_checkpoint(self, path, **kwargs):
        """Save explicit dynamic geometry, observations and optimizer state."""
        from main.dynamic.dynamic_checkpoint import save_dynamic_scene
        return save_dynamic_scene(self, path, **kwargs)

    def load_dynamic_checkpoint(self, path, **kwargs):
        from main.dynamic.dynamic_checkpoint import load_dynamic_scene
        return load_dynamic_scene(path, model=self, **kwargs)

    def save_ply(self, path, *, object_poses=None, frame_time=None):
        # A PLY is a baked frame, not a dynamic checkpoint. Never combine raw
        # world snapshots with canonical-local orientations for moving rows.
        dynamic = getattr(self, 'dygs', None)
        archive = getattr(self, 'cpu_archive', None) or {}
        archive_dynamic = archive.get('dygs')
        cache = getattr(self, '_chunk_cache', None)
        has_dynamic = ((torch.is_tensor(dynamic) and bool(dynamic.any()))
                       or (torch.is_tensor(archive_dynamic) and bool(archive_dynamic.any()))
                       or (cache is not None and any(bool(p.get('dygs', torch.zeros(0, dtype=torch.bool)).any())
                                                    for p in cache.cold.values())))
        if has_dynamic or object_poses is not None or frame_time is not None:
            from main.dynamic.dynamic_checkpoint import export_scene_ply
            return export_scene_ply(self, path, object_poses=object_poses, frame_time=frame_time)
        chunk_cache = getattr(self, "_chunk_cache", None)
        if chunk_cache is not None:
            return chunk_cache.snapshot_cpu().save_ply(path)
        mkdir_p(os.path.dirname(path))

        active_filter_3d = self._ensure_3D_filter().detach().cpu()
        archive = getattr(self, "cpu_archive", None)
        xyz_t = self._xyz.detach().cpu()
        f_dc_t = self.get_effective_features_dc().detach().cpu()
        f_rest_t = self.get_effective_features_rest().detach().cpu()
        opacity_t = self._opacity.detach().cpu()
        scale_t = self._scaling.detach().cpu()
        rotation_t = self._rotation.detach().cpu()
        filter_3d_t = active_filter_3d
        if isinstance(archive, dict) and archive.get("xyz", None) is not None:
            if archive["xyz"].shape[0] > 0:
                archive_xyz = archive["xyz"].detach().cpu()
                archive_f_dc = self._effective_features_dc_from_raw(
                    archive["features_dc"], archive.get("base_rgb", None)
                ).detach().cpu()
                from main.mapping.gaussian_sh_guard import effective_sh_rest
                archive_f_rest = effective_sh_rest(archive["features_rest"], self.config).detach().cpu()
                archive_opacity = archive["opacity"].detach().cpu()
                archive_scale = archive["scaling"].detach().cpu()
                archive_rotation = archive["rotation"].detach().cpu()
                archive_filter_3d = archive["filter_3D"].detach().cpu()
                xyz_t = torch.cat((xyz_t, archive_xyz), dim=0)
                f_dc_t = torch.cat((f_dc_t, archive_f_dc), dim=0)
                f_rest_t = torch.cat((f_rest_t, archive_f_rest), dim=0)
                opacity_t = torch.cat((opacity_t, archive_opacity), dim=0)
                scale_t = torch.cat((scale_t, archive_scale), dim=0)
                rotation_t = torch.cat((rotation_t, archive_rotation), dim=0)
                filter_3d_t = torch.cat((filter_3d_t, archive_filter_3d), dim=0)

        xyz = xyz_t.numpy()
        normals = np.zeros_like(xyz)
        f_dc = (
            f_dc_t.transpose(1, 2)
            .flatten(start_dim=1)
            .contiguous()
            .numpy()
        )
        f_rest = (
            f_rest_t.transpose(1, 2)
            .flatten(start_dim=1)
            .contiguous()
            .numpy()
        )
        opacities = opacity_t.numpy()
        scale = scale_t.numpy()
        rotation = rotation_t.numpy()
        filter_3D = filter_3d_t.numpy()

        row_counts = {
            "xyz": int(xyz.shape[0]),
            "normals": int(normals.shape[0]),
            "f_dc": int(f_dc.shape[0]),
            "f_rest": int(f_rest.shape[0]),
            "opacities": int(opacities.shape[0]),
            "scale": int(scale.shape[0]),
            "rotation": int(rotation.shape[0]),
            "filter_3D": int(filter_3D.shape[0]),
        }
        unique_counts = set(row_counts.values())
        if len(unique_counts) != 1:
            min_count = min(unique_counts)
            print(
                "GaussianModel.save_ply: attribute length mismatch detected, "
                f"truncating to min_count={min_count}. counts={row_counts}"
            )
            xyz = xyz[:min_count]
            normals = normals[:min_count]
            f_dc = f_dc[:min_count]
            f_rest = f_rest[:min_count]
            opacities = opacities[:min_count]
            scale = scale[:min_count]
            rotation = rotation[:min_count]
            filter_3D = filter_3D[:min_count]

        # Prepare color fields (use f_dc first 3 channels if available, else fallback to white)
        try:
            colors_float = f_dc[:, :3]
            colors_uint8 = (np.clip(colors_float, 0.0, 1.0) * 255.0).astype(np.uint8)
        except Exception:
            colors_uint8 = np.ones((xyz.shape[0], 3), dtype=np.uint8) * 255

        # Build dtype with RGB as unsigned bytes, others as float32
        dtype_full = [("red", "u1"), ("green", "u1"), ("blue", "u1")]
        dtype_full += [(attribute, "f4") for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)

        # Compose per-vertex tuples: (r,g,b, x,y,z, nx,ny,nz, f_dc..., f_rest..., opacity, scale..., rot...)
        other_attributes = np.concatenate(
            (xyz, normals, f_dc, f_rest, opacities, scale, rotation, filter_3D),
            axis=1,
        )

        tuples = []
        for i in range(xyz.shape[0]):
            r, g, b = int(colors_uint8[i, 0]), int(colors_uint8[i, 1]), int(colors_uint8[i, 2])
            rest = other_attributes[i].tolist()
            tuples.append(tuple([r, g, b] + rest))

        elements[:] = tuples
        el = PlyElement.describe(elements, "vertex")
        PlyData([el]).write(path)
        from main.mapping.gaussian_sh_guard import ply_appearance_metadata
        from utils.output_utils import atomic_write_text
        atomic_write_text(str(path) + '.json', json.dumps(
            ply_appearance_metadata(self.config), indent=2, allow_nan=False) + '\n')

    def reset_opacity(self):
        opacities_new = inverse_sigmoid(torch.ones_like(self.get_opacity) * 0.01)
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def reset_opacity_nonvisible(
        self, visibility_filters
    ):  ##Reset opacity for only non-visible gaussians
        opacities_new = inverse_sigmoid(torch.ones_like(self.get_opacity) * 0.4)

        for filter in visibility_filters:
            opacities_new[filter] = self.get_opacity[filter]
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def load_ply(self, path):
        plydata = PlyData.read(path)

        def fetchPly_nocolor(path):
            plydata = PlyData.read(path)
            vertices = plydata["vertex"]
            positions = np.vstack([vertices["x"], vertices["y"], vertices["z"]]).T
            normals = np.vstack([vertices["nx"], vertices["ny"], vertices["nz"]]).T
            colors = np.ones_like(positions)
            return BasicPointCloud(points=positions, colors=colors, normals=normals)

        self.ply_input = fetchPly_nocolor(path)
        xyz = np.stack(
            (
                np.asarray(plydata.elements[0]["x"]),
                np.asarray(plydata.elements[0]["y"]),
                np.asarray(plydata.elements[0]["z"]),
            ),
            axis=1,
        )
        # RGB byte fields make structured PLY row strides non-multiples of a
        # float's size. Torch requires a contiguous numeric field, not that view.
        opacities = np.array(plydata.elements[0]["opacity"], copy=True)[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [
            p.name
            for p in plydata.elements[0].properties
            if p.name.startswith("f_rest_")
        ]
        extra_f_names = sorted(extra_f_names, key=lambda x: int(x.split("_")[-1]))
        assert len(extra_f_names) == 3 * (self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape(
            (features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1)
        )

        scale_names = [
            p.name
            for p in plydata.elements[0].properties
            if p.name.startswith("scale_")
        ]
        scale_names = sorted(scale_names, key=lambda x: int(x.split("_")[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [
            p.name for p in plydata.elements[0].properties if p.name.startswith("rot")
        ]
        rot_names = sorted(rot_names, key=lambda x: int(x.split("_")[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(
            torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self._features_dc = nn.Parameter(
            torch.tensor(features_dc, dtype=torch.float, device="cuda")
            .transpose(1, 2)
            .contiguous()
            .requires_grad_(True)
        )
        self._base_rgb = SH2RGB(self._features_dc.detach()[:, 0, :]).detach()
        self._features_rest = nn.Parameter(
            torch.tensor(features_extra, dtype=torch.float, device="cuda")
            .transpose(1, 2)
            .contiguous()
            .requires_grad_(True)
        )
        sidecar_path = str(path) + '.json'
        if os.path.isfile(sidecar_path):
            from main.mapping.gaussian_sh_guard import restore_baked_sh_rest
            with open(sidecar_path, encoding='utf-8') as stream:
                sidecar = json.load(stream)
            self._features_rest = nn.Parameter(restore_baked_sh_rest(
                self._features_rest.detach(), self.config, sidecar))
        self._opacity = nn.Parameter(
            torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(
                True
            )
        )
        self._scaling = nn.Parameter(
            torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self._rotation = nn.Parameter(
            torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        filter_values = None
        if any(p.name == "filter_3D" for p in plydata.elements[0].properties):
            filter_values = np.array(plydata.elements[0]["filter_3D"], copy=True)[..., np.newaxis]
        if filter_values is None:
            filter_values = np.zeros((xyz.shape[0], 1), dtype=np.float32)
        self.filter_3D = torch.tensor(filter_values, dtype=torch.float, device="cuda")
        self.active_sh_degree = self.max_sh_degree
        self.max_radii2D = torch.zeros((self._xyz.shape[0]), device="cuda")
        self.unique_kfIDs = torch.zeros((self._xyz.shape[0]))
        self.n_obs = torch.zeros((self._xyz.shape[0]), device="cpu").int()
        self.dygs = torch.zeros((self._xyz.shape[0]), device="cpu", dtype=torch.bool)
        self.densified_once = torch.zeros(
            (self._xyz.shape[0]), device="cpu", dtype=torch.bool
        )
        self.surface_merged_once = torch.zeros(
            (self._xyz.shape[0]), device="cpu", dtype=torch.bool
        )
        self.dynamic_obj_ids = torch.full(
            (self._xyz.shape[0],), -1, device="cpu", dtype=torch.int
        )
        self.dynamic_obj_local_xyz = torch.zeros(
            (self._xyz.shape[0], 3), device="cpu", dtype=torch.float32
        )
        self.clear_cpu_archive()

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        from main.dynamic.dynamic_recovery_freeze import recovery_rows
        frozen = recovery_rows(self, training=True)
        for optimizer in self._optimizers_for_point_params():
            for group in optimizer.param_groups:
                if group["name"] == name:
                    old = group['params'][0]
                    mask = None if frozen is None else frozen.to(old.device)
                    if mask is not None:
                        tensor = tensor.clone()
                        tensor[mask] = old.detach()[mask]
                    stored_state = optimizer.state.get(group["params"][0], None)
                    if stored_state is not None:
                        for key in ('exp_avg', 'exp_avg_sq'):
                            previous = stored_state[key]
                            updated = torch.zeros_like(tensor)
                            if mask is not None:
                                updated[mask] = previous[mask]
                            stored_state[key] = updated

                        del optimizer.state[group["params"][0]]
                        group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                        optimizer.state[group["params"][0]] = stored_state
                    else:
                        group["params"][0] = nn.Parameter(tensor.requires_grad_(True))

                    optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, keep_rows):
        optimizable_tensors = {}
        for optimizer in self._optimizers_for_point_params():
            for group in optimizer.param_groups:
                stored_state = optimizer.state.get(group["params"][0], None)
                if stored_state is not None:
                    stored_state["exp_avg"] = stored_state["exp_avg"].index_select(0, keep_rows)
                    stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"].index_select(0, keep_rows)
                    if 'recovery_step_debt' in stored_state:
                        debt = stored_state['recovery_step_debt']
                        stored_state['recovery_step_debt'] = debt.index_select(0, keep_rows)

                    del optimizer.state[group["params"][0]]
                    group["params"][0] = nn.Parameter(
                        group["params"][0].index_select(0, keep_rows).requires_grad_(True)
                    )
                    optimizer.state[group["params"][0]] = stored_state

                    optimizable_tensors[group["name"]] = group["params"][0]
                else:
                    group["params"][0] = nn.Parameter(
                        group["params"][0].index_select(0, keep_rows).requires_grad_(True)
                    )
                    optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        keep_rows = torch.nonzero(
            valid_points_mask.to(device=self._xyz.device), as_tuple=True
        )[0]
        # CPU metadata shares one ordered index instead of repeatedly moving
        # the full CUDA mask and independently rediscovering its kept rows.
        keep_cpu = keep_rows
        if keep_rows.device.type != "cpu":
            keep_cpu = torch.nonzero(valid_points_mask.cpu(), as_tuple=True)[0]
        if getattr(self, "_online_sky_scale", None) is not None:
            self._online_sky_scale = self._online_sky_scale.index_select(0, keep_rows)
        if getattr(self, "_monocular_depth_seed", None) is not None:
            self._monocular_depth_seed = self._monocular_depth_seed.index_select(0, keep_cpu)
        if getattr(self, "_chunk_point_ids", None) is not None:
            from main.mapping.gaussian_chunk_cache import ensure_point_ids
            ensure_point_ids(self)
            self._chunk_point_ids = self._chunk_point_ids.index_select(0, keep_cpu)
        existing_base_rgb = self._ensure_base_rgb().detach()
        optimizable_tensors = self._prune_optimizer(keep_rows)

        self._xyz = optimizable_tensors["xyz"]
        if 'dynamic_local' in optimizable_tensors:
            self._dynamic_local_delta = optimizable_tensors['dynamic_local']
        elif torch.is_tensor(getattr(self, '_dynamic_local_delta', None)):
            self._dynamic_local_delta = nn.Parameter(
                self._dynamic_local_delta.detach().index_select(0, keep_rows)
            )
        self._features_dc = optimizable_tensors["f_dc"]
        self._base_rgb = existing_base_rgb.index_select(0, keep_rows).detach()
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        if self.filter_3D.numel() == valid_points_mask.numel():
            self.filter_3D = self.filter_3D.index_select(0, keep_rows)
        else:
            self.reset_3D_filter()

        self.xyz_gradient_accum = self.xyz_gradient_accum.index_select(0, keep_rows)

        self.denom = self.denom.index_select(0, keep_rows)
        self.max_radii2D = self.max_radii2D.index_select(0, keep_rows)
        self.unique_kfIDs = self.unique_kfIDs.index_select(0, keep_cpu)
        self.n_obs = self.n_obs.index_select(0, keep_cpu)
        self.dygs = self.dygs.index_select(0, keep_cpu)
        if self.densified_once.numel() == valid_points_mask.numel():
            self.densified_once = self.densified_once.index_select(0, keep_cpu)
        else:
            self.densified_once = torch.zeros(
                (keep_rows.numel(),), dtype=torch.bool
            )
        if self.surface_merged_once.numel() == valid_points_mask.numel():
            self.surface_merged_once = self.surface_merged_once.index_select(0, keep_cpu)
        else:
            self.surface_merged_once = torch.zeros(
                (keep_rows.numel(),), dtype=torch.bool
            )
        self.dynamic_obj_ids = self.dynamic_obj_ids.index_select(0, keep_cpu)
        self.dynamic_obj_local_xyz = self.dynamic_obj_local_xyz.index_select(0, keep_cpu)

    @torch.no_grad()
    def merge_surface_compatible_points(
        self,
        candidate_mask,
        voxel_size=0.20,
        normal_distance_max=None,
        color_bin_size=0.25,
        affine_energy_max=0.01,
        surface_coverage_min=0.60,
        planarity_ratio_max=0.10,
        normal_thickness_growth_max=1.0,
        min_group_size=4,
        max_groups=20000,
    ):
        """G²ARD-GS-style guarded moment merge for locally planar surfaces.

        The local PCA frame comes from the point geometry, not from a learned
        Gaussian rotation.  A colour-bin neighbourhood must pass both affine
        colour energy and projected-footprint coverage guards before its full
        covariance is moment-matched into one surface-aligned representative.
        """
        point_count = int(self._xyz.shape[0])
        if point_count == 0 or candidate_mask is None:
            return {"groups": 0, "removed": 0}
        candidate_mask = candidate_mask.to(
            device=self._xyz.device, dtype=torch.bool
        ).reshape(-1)
        if candidate_mask.numel() != point_count:
            return {"groups": 0, "removed": 0}
        voxel_size = max(float(voxel_size), 1e-4)
        if normal_distance_max is None:
            normal_distance_max = 0.25 * voxel_size
        normal_distance_max = max(float(normal_distance_max), 0.0)
        color_bin_size = max(float(color_bin_size), 1e-4)
        affine_energy_max = max(float(affine_energy_max), 0.0)
        surface_coverage_min = min(max(float(surface_coverage_min), 0.0), 1.0)
        planarity_ratio_max = max(float(planarity_ratio_max), 0.0)
        normal_thickness_growth_max = max(float(normal_thickness_growth_max), 1.0)
        min_group_size = max(4, int(min_group_size))

        candidate_indices = torch.nonzero(candidate_mask, as_tuple=False).view(-1)
        if candidate_indices.numel() < 2:
            return {"groups": 0, "removed": 0}

        xyz = self._xyz.detach()[candidate_indices]
        scales = self.get_scaling.detach()[candidate_indices]
        rotations = build_rotation(self._rotation.detach()[candidate_indices])
        opacity = self.get_opacity.detach()[candidate_indices].view(-1)
        colors = SH2RGB(self.get_effective_features_dc().detach()[candidate_indices, 0, :])
        self._ensure_base_rgb()
        voxel_coords = torch.floor(xyz / voxel_size).to(torch.int64).cpu()
        monocular_depth_seed = getattr(self, "_monocular_depth_seed", None)
        if monocular_depth_seed is not None:
            provenance = monocular_depth_seed[candidate_indices.cpu()].reshape(-1, 1)
            # A merged position is only a valid LiDAR tracking candidate if
            # every contributor came through the original geometry path.
            voxel_coords = torch.cat((voxel_coords, provenance.long()), dim=1)
        _, inverse = torch.unique(voxel_coords, dim=0, return_inverse=True)
        order = torch.argsort(inverse)
        sorted_inverse = inverse[order]
        boundaries = torch.nonzero(
            torch.diff(sorted_inverse, prepend=sorted_inverse[:1] - 1),
            as_tuple=False,
        ).view(-1)
        boundaries = torch.cat((boundaries, torch.tensor([order.numel()])))

        # The following grouping and moment matching run on CPU so the
        # emergency path does not allocate a large additional GPU workspace.
        xyz_cpu = xyz.cpu()
        scales_cpu = scales.cpu()
        rotations_cpu = rotations.cpu()
        opacity_cpu = opacity.cpu()
        colors_cpu = colors.cpu()
        rest_cpu = self._features_rest.detach()[candidate_indices].cpu()

        def matrix_to_quaternion(matrix):
            """Convert a proper 3x3 rotation matrix to a quaternion in wxyz order."""
            m00, m01, m02 = matrix[0]
            m10, m11, m12 = matrix[1]
            m20, m21, m22 = matrix[2]
            trace = m00 + m11 + m22
            if trace > 0.0:
                s = torch.sqrt(trace + 1.0) * 2.0
                quat = torch.stack(((0.25 * s), (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s))
            elif m00 > m11 and m00 > m22:
                s = torch.sqrt(1.0 + m00 - m11 - m22) * 2.0
                quat = torch.stack(((m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s))
            elif m11 > m22:
                s = torch.sqrt(1.0 + m11 - m00 - m22) * 2.0
                quat = torch.stack(((m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s))
            else:
                s = torch.sqrt(1.0 + m22 - m00 - m11) * 2.0
                quat = torch.stack(((m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s))
            return torch.nn.functional.normalize(quat, dim=0)

        local_groups = []
        for start, end in zip(boundaries[:-1].tolist(), boundaries[1:].tolist()):
            members = order[start:end]
            if members.numel() < min_group_size:
                continue
            # G²ARD-GS uses cell × colour-bin neighbourhoods.  This avoids
            # letting an average colour bridge two differently coloured layers.
            color_bins = torch.floor(colors_cpu[members] / color_bin_size).to(torch.int64)
            _, color_inverse = torch.unique(color_bins, dim=0, return_inverse=True)
            for bin_id in range(int(color_inverse.max().item()) + 1):
                group = members[color_inverse == bin_id]
                if group.numel() < min_group_size:
                    continue
                local_xyz = xyz_cpu[group]
                center = local_xyz.mean(dim=0)
                centered = local_xyz - center
                eigvals, eigvecs = torch.linalg.eigh(
                    centered.T @ centered / max(1, int(group.numel()) - 1)
                )
                if (
                    eigvals[1] <= 1e-12
                    or eigvals[0] / eigvals[1] > planarity_ratio_max
                ):
                    continue
                normal = eigvecs[:, 0]
                tangent_1 = eigvecs[:, 2]
                tangent_2 = eigvecs[:, 1]
                frame = torch.stack((tangent_1, tangent_2, normal), dim=1)
                if torch.linalg.det(frame) < 0.0:
                    frame[:, 0] *= -1.0
                local_coordinates = centered @ frame
                if torch.sqrt(local_coordinates[:, 2].square().mean()) > normal_distance_max:
                    continue
                # The affine-energy guard protects texture that a smooth local
                # representative cannot reproduce.
                design = torch.cat(
                    (
                        torch.ones((group.numel(), 1), dtype=local_xyz.dtype),
                        local_coordinates[:, :2],
                    ),
                    dim=1,
                )
                affine = torch.linalg.lstsq(design, colors_cpu[group]).solution
                affine_energy = torch.mean((design @ affine - colors_cpu[group]).square())
                if affine_energy > affine_energy_max:
                    continue
                local_opacity = opacity_cpu[group]
                anchor_local = group[torch.argmax(local_opacity)]
                local_groups.append((anchor_local, group, frame, center))
                if len(local_groups) >= max(1, int(max_groups)):
                    break
            if len(local_groups) >= max(1, int(max_groups)):
                break

        if not local_groups:
            return {"groups": 0, "removed": 0}

        anchor_rows = []
        xyz_updates = []
        scaling_updates = []
        rotation_updates = []
        opacity_updates = []
        color_updates = []
        rest_updates = []
        filter_updates = []
        n_obs_updates = []
        prune_mask = torch.zeros((point_count,), dtype=torch.bool, device=self._xyz.device)
        filters = self._ensure_3D_filter().detach()
        for anchor_local, group, surface_frame, _ in local_groups:
            weights = -torch.log1p(-opacity_cpu[group].clamp(max=1.0 - 1e-6))
            weights = weights.clamp_min(1e-6)
            weight_sum = weights.sum()
            mean = (xyz_cpu[group] * weights[:, None]).sum(dim=0) / weight_sum
            covariance = torch.zeros((3, 3), dtype=xyz_cpu.dtype)
            for local_idx, weight in zip(group.tolist(), weights.tolist()):
                rotation = rotations_cpu[local_idx]
                covariance_i = rotation @ torch.diag(scales_cpu[local_idx].square()) @ rotation.T
                offset = (xyz_cpu[local_idx] - mean).view(3, 1)
                covariance += float(weight) * (covariance_i + offset @ offset.T)
            covariance /= weight_sum
            tangent_basis = surface_frame[:, :2]
            member_area = 0.0
            member_normal_std = []
            for local_idx in group.tolist():
                rotation = rotations_cpu[local_idx]
                covariance_i = rotation @ torch.diag(scales_cpu[local_idx].square()) @ rotation.T
                projected = tangent_basis.T @ covariance_i @ tangent_basis
                member_area += float(torch.sqrt(torch.linalg.det(projected).clamp_min(1e-16)).item())
                member_normal_std.append(
                    float(torch.sqrt((surface_frame[:, 2] @ covariance_i @ surface_frame[:, 2]).clamp_min(1e-16)).item())
                )
            merged_projected = tangent_basis.T @ covariance @ tangent_basis
            merged_area = float(torch.sqrt(torch.linalg.det(merged_projected).clamp_min(1e-16)).item())
            coverage = member_area / max(merged_area, 1e-12)
            merged_normal_std = torch.sqrt(
                (surface_frame[:, 2] @ covariance @ surface_frame[:, 2]).clamp_min(1e-16)
            )
            if (
                coverage < surface_coverage_min
                or float(merged_normal_std.item())
                > max(member_normal_std) * normal_thickness_growth_max + 1e-8
            ):
                continue
            covariance_eigvals, covariance_eigvecs = torch.linalg.eigh(covariance)
            if torch.linalg.det(covariance_eigvecs) < 0.0:
                covariance_eigvecs[:, 0] *= -1.0
            merged_scale = torch.sqrt(covariance_eigvals.clamp_min(1e-10))
            merged_alpha = 1.0 - torch.exp(-weight_sum)
            merged_alpha = merged_alpha.clamp(1e-6, 1.0 - 1e-6)
            merged_color = (colors_cpu[group] * weights[:, None]).sum(dim=0) / weight_sum
            merged_rest = (rest_cpu[group] * weights[:, None, None]).sum(dim=0) / weight_sum
            global_anchor = int(candidate_indices[anchor_local].item())
            global_members = candidate_indices[group]
            prune_members = global_members[global_members != global_anchor]
            prune_mask[prune_members] = True
            anchor_rows.append(global_anchor)
            xyz_updates.append(mean)
            scaling_updates.append(torch.log(merged_scale))
            rotation_updates.append(matrix_to_quaternion(covariance_eigvecs))
            opacity_updates.append(inverse_sigmoid(merged_alpha.view(1)).view(1))
            color_updates.append(merged_color)
            rest_updates.append(merged_rest)
            filter_updates.append(filters[global_members].detach().cpu().amax(dim=0))
            n_obs_updates.append(
                self.n_obs[global_members.cpu()].detach().cpu().max().view(1)
            )

        # A group may pass the PCA/colour gates yet fail the subsequent
        # footprint or thickness guard.  In that case this is simply a safe
        # no-op rather than an empty-stack failure in the emergency path.
        if not anchor_rows:
            return {"groups": 0, "removed": 0}
        anchor_rows = torch.as_tensor(anchor_rows, dtype=torch.long, device=self._xyz.device)
        self._xyz.data[anchor_rows] = torch.stack(xyz_updates).to(self._xyz)
        self._scaling.data[anchor_rows] = torch.stack(scaling_updates).to(self._scaling)
        self._rotation.data[anchor_rows] = torch.stack(rotation_updates).to(self._rotation)
        self._opacity.data[anchor_rows] = torch.stack(opacity_updates).to(self._opacity)
        merged_colors = torch.stack(color_updates).to(self._features_dc)
        self._features_dc.data[anchor_rows] = RGB2SH(merged_colors)[:, None, :]
        self._base_rgb[anchor_rows] = merged_colors.detach()
        self._features_rest.data[anchor_rows] = torch.stack(rest_updates).to(self._features_rest)
        self.filter_3D[anchor_rows] = torch.stack(filter_updates).to(self.filter_3D)
        anchor_rows_cpu = anchor_rows.cpu()
        self.n_obs[anchor_rows_cpu] = torch.cat(n_obs_updates).to(self.n_obs)
        if self.surface_merged_once.numel() != point_count:
            self.surface_merged_once = torch.zeros((point_count,), dtype=torch.bool)
        self.surface_merged_once[anchor_rows_cpu] = True

        for optimizer in self._optimizers_for_point_params():
            for group in optimizer.param_groups:
                param = group["params"][0]
                state = optimizer.state.get(param, {})
                for state_name in ("exp_avg", "exp_avg_sq"):
                    value = state.get(state_name, None)
                    if torch.is_tensor(value) and value.shape == param.shape:
                        value[anchor_rows] = 0.0
        removed = int(prune_mask.sum().item())
        if removed:
            self.prune_points(prune_mask)
        return {"groups": len(anchor_rows), "removed": removed}

    @torch.no_grad()
    def prune_low_value_points(self, candidate_mask, count):
        """Drop the lowest opacity-footprint contributors from eligible rows."""
        point_count = int(self._xyz.shape[0])
        if point_count == 0 or count <= 0 or candidate_mask is None:
            return 0
        candidate_mask = candidate_mask.to(
            device=self._xyz.device, dtype=torch.bool
        ).reshape(-1)
        if candidate_mask.numel() != point_count:
            return 0
        candidates = torch.nonzero(candidate_mask, as_tuple=False).view(-1)
        count = min(int(count), int(candidates.numel()))
        if count <= 0:
            return 0
        alpha = self.get_opacity.detach().view(-1)[candidates].clamp(max=1.0 - 1e-6)
        scales = self.get_scaling.detach()[candidates]
        if scales.shape[1] == 1:
            footprint = scales[:, 0].square()
        else:
            footprint = torch.topk(scales, k=2, dim=1).values.prod(dim=1)
        score = -torch.log1p(-alpha) * footprint
        selected = candidates[torch.topk(score, k=count, largest=False).indices]
        prune_mask = torch.zeros((point_count,), dtype=torch.bool, device=self._xyz.device)
        prune_mask[selected] = True
        self.prune_points(prune_mask)
        return int(count)

    def keep_only_points(self, keep_mask, clear_cpu_archive=False):
        if keep_mask is None:
            return int(self._xyz.shape[0])
        if not torch.is_tensor(keep_mask):
            keep_mask = torch.as_tensor(
                keep_mask, dtype=torch.bool, device=self._xyz.device
            )
        else:
            keep_mask = keep_mask.to(device=self._xyz.device, dtype=torch.bool)
        if keep_mask.numel() != self._xyz.shape[0]:
            return int(self._xyz.shape[0])

        if getattr(self, "_online_sky_scale", None) is not None:
            self._online_sky_scale = self._online_sky_scale[keep_mask]
        if getattr(self, "_monocular_depth_seed", None) is not None:
            self._monocular_depth_seed = self._monocular_depth_seed[keep_mask.cpu()]
        if getattr(self, "_chunk_point_ids", None) is not None:
            from main.mapping.gaussian_chunk_cache import ensure_point_ids
            ensure_point_ids(self)
            self._chunk_point_ids = self._chunk_point_ids[keep_mask.cpu()]

        existing_base_rgb = self._ensure_base_rgb().detach()
        self._xyz = self._xyz[keep_mask]
        if torch.is_tensor(getattr(self, '_dynamic_local_delta', None)):
            self._dynamic_local_delta = self._dynamic_local_delta[keep_mask]
        self._features_dc = self._features_dc[keep_mask]
        self._base_rgb = existing_base_rgb[keep_mask].detach()
        self._features_rest = self._features_rest[keep_mask]
        self._opacity = self._opacity[keep_mask]
        self._scaling = self._scaling[keep_mask]
        self._rotation = self._rotation[keep_mask]
        if self.filter_3D.numel() == keep_mask.numel():
            self.filter_3D = self.filter_3D[keep_mask]
        else:
            self.reset_3D_filter()

        if torch.is_tensor(self.xyz_gradient_accum) and self.xyz_gradient_accum.shape[0] == keep_mask.numel():
            self.xyz_gradient_accum = self.xyz_gradient_accum[keep_mask]
        if torch.is_tensor(self.denom) and self.denom.shape[0] == keep_mask.numel():
            self.denom = self.denom[keep_mask]
        if torch.is_tensor(self.max_radii2D) and self.max_radii2D.shape[0] == keep_mask.numel():
            self.max_radii2D = self.max_radii2D[keep_mask]
        if torch.is_tensor(self.unique_kfIDs) and self.unique_kfIDs.shape[0] == keep_mask.numel():
            keep_mask_cpu = keep_mask.cpu()
            self.unique_kfIDs = self.unique_kfIDs[keep_mask_cpu]
            self.n_obs = self.n_obs[keep_mask_cpu]
            self.dygs = self.dygs[keep_mask_cpu]
            if self.densified_once.numel() == keep_mask.numel():
                self.densified_once = self.densified_once[keep_mask_cpu]
            else:
                self.densified_once = torch.zeros(
                    (int(keep_mask_cpu.sum().item()),), dtype=torch.bool
                )
            if self.surface_merged_once.numel() == keep_mask.numel():
                self.surface_merged_once = self.surface_merged_once[keep_mask_cpu]
            else:
                self.surface_merged_once = torch.zeros(
                    (int(keep_mask_cpu.sum().item()),), dtype=torch.bool
                )
            self.dynamic_obj_ids = self.dynamic_obj_ids[keep_mask_cpu]
            self.dynamic_obj_local_xyz = self.dynamic_obj_local_xyz[keep_mask_cpu]

        if clear_cpu_archive:
            self.clear_cpu_archive()
        return int(self._xyz.shape[0])

    def archive_points_to_cpu(self, mask):
        if mask is None:
            return 0
        if not torch.is_tensor(mask):
            mask = torch.as_tensor(mask, dtype=torch.bool, device=self._xyz.device)
        else:
            mask = mask.to(device=self._xyz.device, dtype=torch.bool)
        if mask.numel() != self._xyz.shape[0]:
            return 0
        num_selected = int(mask.sum().item())
        if num_selected <= 0:
            return 0
        if self.filter_3D.numel() == mask.numel():
            filter_values = self.filter_3D[mask]
        else:
            filter_values = torch.zeros(
                (num_selected, 1), dtype=self._xyz.dtype, device=self._xyz.device
            )
        archive_dict = {
            "xyz": self._xyz.detach()[mask].cpu(),
            "features_dc": self._features_dc.detach()[mask].cpu(),
            "base_rgb": self._ensure_base_rgb().detach()[mask].cpu(),
            "features_rest": self._features_rest.detach()[mask].cpu(),
            "scaling": self._scaling.detach()[mask].cpu(),
            "rotation": self._rotation.detach()[mask].cpu(),
            "opacity": self._opacity.detach()[mask].cpu(),
            "filter_3D": filter_values.detach().cpu(),
            "unique_kfIDs": self.unique_kfIDs[mask.cpu()].detach().cpu().to(torch.int32),
            "n_obs": self.n_obs[mask.cpu()].detach().cpu().to(torch.int32),
            "dygs": self.dygs[mask.cpu()].detach().cpu().to(torch.bool),
            "densified_once": (
                self.densified_once[mask.cpu()].detach().cpu().to(torch.bool)
                if self.densified_once.numel() == mask.numel()
                else torch.zeros((num_selected,), dtype=torch.bool)
            ),
            "surface_merged_once": (
                self.surface_merged_once[mask.cpu()].detach().cpu().to(torch.bool)
                if self.surface_merged_once.numel() == mask.numel()
                else torch.zeros((num_selected,), dtype=torch.bool)
            ),
            "dynamic_obj_ids": self.dynamic_obj_ids[mask.cpu()]
            .detach()
            .cpu()
            .to(torch.int32),
            "dynamic_obj_local_xyz": self.dynamic_obj_local_xyz[mask.cpu()]
            .detach()
            .cpu()
            .to(torch.float32),
            "dynamic_local_delta": getattr(self, '_dynamic_local_delta', torch.zeros_like(self._xyz))[mask].detach().cpu(),
        }
        monocular_depth_seed = getattr(self, "_monocular_depth_seed", None)
        if monocular_depth_seed is not None:
            archive = getattr(self, "cpu_archive", None)
            if isinstance(archive, dict) and "_monocular_depth_seed" not in archive and "xyz" in archive:
                archive["_monocular_depth_seed"] = torch.zeros(len(archive["xyz"]), dtype=torch.bool)
            archive_dict["_monocular_depth_seed"] = monocular_depth_seed[mask.cpu()]
        self._append_to_cpu_archive(archive_dict)
        self.check_main_attribute_consistency(context="archive_points_to_cpu:after_append")
        self.prune_points(mask)
        self.check_main_attribute_consistency(context="archive_points_to_cpu:after_prune")
        return num_selected

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for optimizer in self._optimizers_for_point_params():
            for group in optimizer.param_groups:
                assert len(group["params"]) == 1
                extension_tensor = tensors_dict[group["name"]]
                stored_state = optimizer.state.get(group["params"][0], None)
                if stored_state is not None:
                    stored_state["exp_avg"] = torch.cat(
                        (stored_state["exp_avg"], torch.zeros_like(extension_tensor)),
                        dim=0,
                    )
                    stored_state["exp_avg_sq"] = torch.cat(
                        (stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)),
                        dim=0,
                    )
                    if 'recovery_step_debt' in stored_state:
                        debt = stored_state['recovery_step_debt']
                        stored_state['recovery_step_debt'] = torch.cat((debt, debt.new_zeros((len(extension_tensor), 1))))

                    del optimizer.state[group["params"][0]]
                    group["params"][0] = nn.Parameter(
                        torch.cat(
                            (group["params"][0], extension_tensor), dim=0
                        ).requires_grad_(True)
                    )
                    optimizer.state[group["params"][0]] = stored_state

                    optimizable_tensors[group["name"]] = group["params"][0]
                else:
                    group["params"][0] = nn.Parameter(
                        torch.cat(
                            (group["params"][0], extension_tensor), dim=0
                        ).requires_grad_(True)
                    )
                    optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(
        self,
        new_xyz,
        new_features_dc,
        new_features_rest,
        new_opacities,
        new_scaling,
        new_rotation,
        new_base_rgb=None,
        new_kf_ids=None,
        new_n_obs=None,
        new_dygs=None,
        new_densified_once=None,
        new_surface_merged_once=None,
        new_dynamic_local_delta=None,
        new_monocular_depth_seed=None,
    ):
        monocular_depth_seed = getattr(self, "_monocular_depth_seed", None)
        if monocular_depth_seed is not None or new_monocular_depth_seed is not None:
            if monocular_depth_seed is None:
                monocular_depth_seed = torch.zeros(len(self._xyz), dtype=torch.bool)
            if new_monocular_depth_seed is None:
                new_monocular_depth_seed = torch.zeros(len(new_xyz), dtype=torch.bool)
            if (new_monocular_depth_seed.dtype != torch.bool
                    or new_monocular_depth_seed.shape != (len(new_xyz),)):
                raise ValueError("Expected one boolean depth provenance value per new Gaussian")
            monocular_depth_seed = torch.cat((monocular_depth_seed,
                                              new_monocular_depth_seed.detach().cpu()))
        if getattr(self, "_chunk_point_ids", None) is not None:
            from main.mapping.gaussian_chunk_cache import ensure_point_ids
            ensure_point_ids(self)
        existing_base_rgb = self._ensure_base_rgb().detach()
        if new_base_rgb is None:
            new_base_rgb = SH2RGB(new_features_dc.detach()[:, 0, :])
        new_base_rgb = new_base_rgb.detach().to(
            device=self._features_dc.device, dtype=self._features_dc.dtype
        )
        if new_base_rgb.shape != (new_xyz.shape[0], 3):
            raise ValueError(
                "new_base_rgb must have shape (num_new_gaussians, 3), got "
                f"{tuple(new_base_rgb.shape)} for {new_xyz.shape[0]} points"
            )
        d = {
            "xyz": new_xyz,
            "f_dc": new_features_dc,
            "f_rest": new_features_rest,
            "opacity": new_opacities,
            "scaling": new_scaling,
            "rotation": new_rotation,
            "dynamic_local": (torch.zeros_like(new_xyz) if new_dynamic_local_delta is None
                              else new_dynamic_local_delta.to(new_xyz)),
        }
        old_delta = getattr(self, '_dynamic_local_delta', None)
        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        if 'dynamic_local' in optimizable_tensors:
            self._dynamic_local_delta = optimizable_tensors['dynamic_local']
        else:
            if not torch.is_tensor(old_delta):
                old_delta = new_xyz.new_zeros((len(self._xyz) - len(new_xyz), 3))
            self._dynamic_local_delta = nn.Parameter(torch.cat((old_delta.detach(), d['dynamic_local'].detach())))
        self._features_dc = optimizable_tensors["f_dc"]
        self._base_rgb = torch.cat((existing_base_rgb, new_base_rgb), dim=0).detach()
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        if getattr(self, "_online_sky_scale", None) is not None:
            scale = self._online_sky_scale
            self._online_sky_scale = torch.cat((scale, scale.new_ones((len(new_xyz), 1))))
        if monocular_depth_seed is not None:
            self._monocular_depth_seed = monocular_depth_seed
        # Preserve existing filters and append zero-initialized rows for new points.
        self._ensure_3D_filter()

        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device=self._xyz.device)
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device=self._xyz.device)
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device=self._xyz.device)
        if new_kf_ids is not None:
            self.unique_kfIDs = torch.cat((self.unique_kfIDs, new_kf_ids)).int()
        if new_n_obs is not None:
            self.n_obs = torch.cat((self.n_obs, new_n_obs)).int()
        if new_dygs is None:
            new_dygs = torch.zeros((new_xyz.shape[0],), dtype=torch.bool)
        self.dygs = torch.cat((self.dygs, new_dygs.cpu())).bool()
        if self.densified_once.numel() != self.get_xyz.shape[0] - new_xyz.shape[0]:
            self.densified_once = torch.zeros(
                (self.get_xyz.shape[0] - new_xyz.shape[0],), dtype=torch.bool
            )
        if new_densified_once is None:
            new_densified_once = torch.zeros(
                (new_xyz.shape[0],), dtype=torch.bool
            )
        self.densified_once = torch.cat(
            (self.densified_once, new_densified_once.detach().cpu().bool())
        )
        if self.surface_merged_once.numel() != self.get_xyz.shape[0] - new_xyz.shape[0]:
            self.surface_merged_once = torch.zeros(
                (self.get_xyz.shape[0] - new_xyz.shape[0],), dtype=torch.bool
            )
        if new_surface_merged_once is None:
            new_surface_merged_once = torch.zeros(
                (new_xyz.shape[0],), dtype=torch.bool
            )
        self.surface_merged_once = torch.cat(
            (self.surface_merged_once, new_surface_merged_once.detach().cpu().bool())
        )
        new_obj_ids = torch.full((new_xyz.shape[0],), -1, dtype=torch.int)
        new_local_xyz = torch.zeros((new_xyz.shape[0], 3), dtype=torch.float32)
        self.dynamic_obj_ids = torch.cat((self.dynamic_obj_ids, new_obj_ids)).int()
        self.dynamic_obj_local_xyz = torch.cat(
            (self.dynamic_obj_local_xyz, new_local_xyz)
        ).float()
        if getattr(self, "_chunk_point_ids", None) is not None:
            ensure_point_ids(self)

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        n_init_points = self.get_xyz.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device=self._xyz.device)
        padded_grad[: grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(self.get_scaling, dim=1).values
            > self.percent_dense * scene_extent,
        )
        selected_pts_mask = self._exclude_lidar_nonvisible_fill_from_selection(
            selected_pts_mask
        )

        stds = self.get_scaling[selected_pts_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device=self._xyz.device)
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N, 1, 1)
        offsets = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1)
        world_offsets = offsets.clone()
        new_scaling = self.scaling_inverse_activation(
            self.get_scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N)
        )
        new_rotation = self._rotation[selected_pts_mask].repeat(N, 1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_base_rgb = self._ensure_base_rgb()[selected_pts_mask].repeat(N, 1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N, 1, 1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N, 1)

        new_kf_id = self.unique_kfIDs[selected_pts_mask.cpu()].repeat(N)
        new_n_obs = self.n_obs[selected_pts_mask.cpu()].repeat(N)
        new_dygs = self.dygs[selected_pts_mask.cpu()].repeat(N)
        new_obj_ids = self.dynamic_obj_ids[selected_pts_mask.cpu()].repeat(N)
        new_local_xyz = self.dynamic_obj_local_xyz[selected_pts_mask.cpu()].repeat(N, 1)
        from main.dynamic.dynamic_canonical import cloned_canonical_delta
        new_delta = cloned_canonical_delta(self, selected_pts_mask, N)
        # Static offsets are world-space, while dynamic raw rotations and
        # offsets are canonical. Splits must move the canonical children too.
        dynamic_children = new_dygs.bool() & (new_obj_ids >= 0)
        new_local_xyz[dynamic_children] += offsets.detach().cpu()[dynamic_children]
        for obj_id, (rotation, _) in (self.active_dynamic_obj_poses or {}).items():
            mask = (dynamic_children & (new_obj_ids == int(obj_id))).to(offsets.device)
            rotation = rotation.to(device=offsets.device, dtype=offsets.dtype)
            world_offsets[mask] = offsets[mask] @ rotation.T
        new_xyz = world_offsets + self.get_xyz_without_dynamic_residual[
            selected_pts_mask
        ].repeat(N, 1)

        monocular_depth_seed = getattr(self, "_monocular_depth_seed", None)
        provenance = ({"new_monocular_depth_seed": monocular_depth_seed[selected_pts_mask.cpu()].repeat(N)}
                      if monocular_depth_seed is not None else {})
        self.densification_postfix(
            new_xyz,
            new_features_dc,
            new_features_rest,
            new_opacity,
            new_scaling,
            new_rotation,
            new_base_rgb=new_base_rgb,
            new_kf_ids=new_kf_id,
            new_n_obs=new_n_obs,
            new_dygs=new_dygs,
            new_dynamic_local_delta=new_delta,
            **provenance,
        )
        if new_obj_ids.numel() > 0:
            self.dynamic_obj_ids[-new_obj_ids.numel() :] = new_obj_ids.cpu()
            self.dynamic_obj_local_xyz[-new_local_xyz.shape[0] :] = new_local_xyz.cpu()

        prune_filter = torch.cat(
            (
                selected_pts_mask,
                torch.zeros(N * selected_pts_mask.sum(), device=self._xyz.device, dtype=bool),
            )
        )

        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        # Extract points that satisfy the gradient condition
        selected_pts_mask = torch.where(
            torch.norm(grads, dim=-1) >= grad_threshold, True, False
        )
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(self.get_scaling, dim=1).values
            <= self.percent_dense * scene_extent,
        )
        selected_pts_mask = self._exclude_lidar_nonvisible_fill_from_selection(
            selected_pts_mask
        )

        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_base_rgb = self._ensure_base_rgb()[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]

        new_kf_id = self.unique_kfIDs[selected_pts_mask.cpu()]
        new_n_obs = self.n_obs[selected_pts_mask.cpu()]
        new_dygs = self.dygs[selected_pts_mask.cpu()]
        new_obj_ids = self.dynamic_obj_ids[selected_pts_mask.cpu()]
        new_local_xyz = self.dynamic_obj_local_xyz[selected_pts_mask.cpu()]
        from main.dynamic.dynamic_canonical import cloned_canonical_delta
        new_delta = cloned_canonical_delta(self, selected_pts_mask, jitter=True)
        monocular_depth_seed = getattr(self, "_monocular_depth_seed", None)
        provenance = ({"new_monocular_depth_seed": monocular_depth_seed[selected_pts_mask.cpu()]}
                      if monocular_depth_seed is not None else {})
        self.densification_postfix(
            new_xyz,
            new_features_dc,
            new_features_rest,
            new_opacities,
            new_scaling,
            new_rotation,
            new_base_rgb=new_base_rgb,
            new_kf_ids=new_kf_id,
            new_n_obs=new_n_obs,
            new_dygs=new_dygs,
            new_dynamic_local_delta=new_delta,
            **provenance,
        )
        if new_obj_ids.numel() > 0:
            self.dynamic_obj_ids[-new_obj_ids.numel() :] = new_obj_ids.cpu()
            self.dynamic_obj_local_xyz[-new_local_xyz.shape[0] :] = new_local_xyz.cpu()

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent

            prune_mask = torch.logical_or(
                torch.logical_or(prune_mask, big_points_vs), big_points_ws
            )

        from main.dynamic.dynamic_recovery_freeze import recovery_rows
        frozen = recovery_rows(self, training=True)
        if frozen is not None:
            prune_mask &= ~frozen.to(prune_mask.device)
        if self.config is not None and self.config.get("Training", {}).get(
            "use_dynamic_gaussians", False
        ):
            if self.dygs.numel() == prune_mask.numel():
                prune_mask = torch.logical_and(
                    prune_mask, ~self.dygs.to(device=prune_mask.device)
                )
        if self.config is not None and self.config.get("Training", {}).get(
            "protect_lidar_nonvisible_fill_from_pruning", True
        ):
            if self.unique_kfIDs.numel() == prune_mask.numel():
                nonvisible_fill = self.unique_kfIDs < 0
                prune_mask = torch.logical_and(
                    prune_mask,
                    ~nonvisible_fill.to(device=prune_mask.device),
                )
        self.prune_points(prune_mask)

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        from main.dynamic.dynamic_recovery_freeze import recovery_rows
        frozen = recovery_rows(self, training=True)
        if frozen is not None:
            update_filter = update_filter & ~frozen.to(update_filter.device)
        self.xyz_gradient_accum[update_filter] += torch.norm(
            viewspace_point_tensor.grad[update_filter, :2], dim=-1, keepdim=True
        )
        self.denom[update_filter] += 1
