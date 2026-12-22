"""Bounded multi-view redundancy pruning with non-mutating render trials."""
import json
import math
import time

import torch
import torch.nn.functional as F

from main.mapping.multiview_pruning import estimate_masked_gaussian_contributions, summarize_vcp_scores


@torch.no_grad()
def validation_errors(package, viewpoint, params):
    """Fixed image/depth evidence; never mask errors based on the trial render."""
    if package is None:
        raise ValueError("missing_render")
    image = package['render']
    gt = viewpoint.original_image.to(device=image.device, dtype=image.dtype).clamp(0, 1)
    if params.apply_exposure:
        image = torch.exp(viewpoint.exposure_a) * image + viewpoint.exposure_b
    valid = torch.isfinite(gt).all(dim=0) & (gt.sum(dim=0) > .01)
    for name, invert in (('grad_mask', False), ('dynamic_image_mask', True)):
        # Protect low-texture mapping regions too; the validation ROI depends
        # only on target evidence, never on the proposed deletion's rendering.
        if name == 'grad_mask' and not getattr(params, 'mapping_use_grad_mask', False):
            continue
        mask = getattr(viewpoint, name, None)
        if name == 'dynamic_image_mask':
            bound_config = getattr(viewpoint, '_dynamic_reconstruction_config', {})
            if bound_config.get('Training', {}).get('use_dynamic_reconstruction_mask', False):
                from main.dynamic.dynamic_masks import reconstruction_dynamic_mask
                mask = reconstruction_dynamic_mask(viewpoint, bound_config)
        if mask is not None:
            mask = torch.as_tensor(mask, device=image.device, dtype=torch.bool).reshape_as(valid)
            valid &= ~mask if invert else mask
    if not torch.isfinite(image[:, valid]).all():
        raise ValueError("nonfinite_rgb")
    errors = {'rgb': ((image - gt).abs().mean(dim=0), valid)}
    measured = getattr(viewpoint, 'lidar_depth', None)
    if measured is not None:
        measured = torch.as_tensor(measured, device=image.device, dtype=image.dtype).reshape_as(valid)
        depth_valid = (valid & torch.isfinite(measured) & (measured > params.min_depth)
                       & (measured < params.max_depth))
        if bool(depth_valid.any()):
            depth = package.get('depth')
            if depth is None or depth.numel() != measured.numel():
                raise ValueError("missing_render_depth")
            depth = depth.reshape_as(measured)
            if not torch.isfinite(depth[depth_valid]).all():
                raise ValueError("nonfinite_depth")
            errors['depth'] = ((depth - measured).abs(), depth_valid)
    return errors


@torch.no_grad()
def compare_errors(baseline, trial, params):
    """Compare every view to the original map, including worst local MAE delta."""
    report = {}
    accepted = True
    if baseline.keys() != trial.keys():
        raise ValueError("validation_channels_changed")
    for name, (error, mask) in trial.items():
        old_error, old_mask = baseline[name]
        old_mask = old_mask.to(mask.device)
        if not torch.equal(old_mask, mask):
            raise ValueError("validation_mask_changed")
        if not bool(mask.any()):
            raise ValueError("empty_validation_mask")
        old_error = old_error.to(error.device)
        delta = torch.where(mask, error - old_error, 0.)
        mean_delta = float(delta.sum().item() / mask.sum().item())
        size = min(params.vcp_validation_patch_size, *mask.shape)
        patch_sum = F.avg_pool2d(delta[None, None], size, stride=size, ceil_mode=True)
        patch_weight = F.avg_pool2d(mask.float()[None, None], size, stride=size, ceil_mode=True)
        patch_delta = patch_sum / patch_weight.clamp_min(1e-12)
        worst_patch = float(patch_delta[patch_weight > 0].max().item())
        tolerance = (params.vcp_validation_rgb_tolerance if name == 'rgb'
                     else params.vcp_validation_depth_tolerance)
        passed = math.isfinite(mean_delta) and math.isfinite(worst_patch) and (
            mean_delta <= tolerance and worst_patch <= tolerance)
        report[name] = dict(before=float(old_error[mask].mean().item()),
                            after=float(error[mask].mean().item()),
                            delta=mean_delta, worst_patch_delta=worst_patch,
                            tolerance=tolerance, passed=passed)
        accepted &= passed
    return accepted, report


@torch.no_grad()
def select_low_contribution(scores, support, eligible, params):
    """Never treat unobserved or completely occluded points as redundant."""
    pool = torch.nonzero(eligible & torch.isfinite(scores) & (scores > 0)
                         & (support >= max(2, params.vcp_min_views))).flatten()
    count = min(int(pool.numel()), params.vcp_max_candidates,
                math.floor(pool.numel() * params.vcp_candidate_fraction))
    fraction = params.vcp_max_prune_fraction
    if 0 < fraction < 1:
        count = min(count, max(1, math.floor(int(eligible.sum()) * fraction)))
    if count <= 0:
        return pool[:0], int(pool.numel())
    # Only the bounded lowest-score set needs sorting, rather than the full map.
    selected = torch.topk(scores[pool], count, largest=False, sorted=True).indices
    return pool[selected], int(pool.numel())


@torch.no_grad()
def evaluate_low_contribution(owner, frame_idx, view_ids, render_fn):
    """Return a validated deletion mask; leave model and optimizer untouched."""
    params, model = owner.params, owner.gaussians
    count, device = len(model.get_xyz), model.get_xyz.device
    accepted = torch.zeros(count, dtype=torch.bool, device=device)
    diag = dict(mode='validated_low_contribution', frame=int(frame_idx), points=count,
                sampled_views=list(map(int, view_ids)), views=[], batches=[],
                candidate_count=0, accepted_count=0,
                rgb_tolerance=params.vcp_validation_rgb_tolerance,
                depth_tolerance=params.vcp_validation_depth_tolerance,
                patch_size=params.vcp_validation_patch_size)
    if params.vcp_max_candidates <= 0 or params.vcp_candidate_fraction <= 0:
        diag['skip'] = 'zero_candidate_budget'
        return accepted, diag
    scores = torch.zeros(count, device=device)
    support = torch.zeros(count, dtype=torch.int32, device=device)
    baselines = {}
    for uid in view_ids:
        view = owner.viewpoints[uid]
        owner._prepare_viewpoint_for_mapping(view)
        package = render_fn(view, model, owner.pipeline_params, owner.background)
        errors = validation_errors(package, view, params)
        valid = errors['rgb'][1]
        pixels = int(valid.sum().item())
        record = dict(uid=int(uid), valid_pixels=pixels)
        diag['views'].append(record)
        if pixels == 0:
            record['skip'] = 'no_valid_pixels'
            continue
        # Full valid-image contribution, not high-error coverage. Using the
        # maximum across views protects a point that matters in just one view.
        contribution = estimate_masked_gaussian_contributions(
            render_fn, view, model, owner.pipeline_params, owner.background, valid)
        observed = contribution > 1e-8
        support += observed.to(support.dtype)
        scores = torch.maximum(scores, contribution / pixels)
        record['contributing_points'] = int(observed.sum().item())
        record['rgb_loss'] = float(errors['rgb'][0][valid].mean().item())
        # Bound GPU memory: keep fixed baseline error maps on CPU, not a map clone.
        baselines[uid] = {name: (err.detach().cpu(), mask.detach().cpu())
                          for name, (err, mask) in errors.items()}
        del package, errors, contribution
    if len(baselines) < max(2, params.vcp_min_views):
        diag['skip'] = 'insufficient_valid_views'
        return accepted, diag
    eligible = torch.ones(count, dtype=torch.bool, device=device)
    ids = getattr(model, 'unique_kfIDs', None)
    if ids is None or ids.numel() != count:
        diag['skip'] = 'missing_point_ownership'
        return accepted, diag
    ids = ids.to(device)
    eligible &= (ids >= 0) & (ids <= int(frame_idx) - params.vcp_min_age_frames)
    if params.vcp_static_only:
        dynamic = getattr(model, 'dygs', None)
        if dynamic is None or dynamic.numel() != count:
            diag['skip'] = 'missing_static_metadata'
            return accepted, diag
        eligible &= ~dynamic.to(device=device, dtype=torch.bool)
    candidates, pool_count = select_low_contribution(scores, support, eligible, params)
    diag.update(observed_eligible=pool_count, candidate_count=int(candidates.numel()),
                candidate_scores=summarize_vcp_scores(scores[candidates]))
    batch_size = params.vcp_validation_batch_size
    for start in range(0, int(candidates.numel()), batch_size):
        batch = candidates[start:start + batch_size]
        trial_mask = accepted.clone()
        trial_mask[batch] = True
        # Excluding all rows is unsupported by some installed rasterizers.
        if bool(trial_mask.all()):
            diag['batches'].append(dict(count=len(batch), accepted=False, reason='empty_map'))
            continue
        batch_diag = dict(count=int(batch.numel()), cumulative_count=int(trial_mask.sum()),
                          accepted=True, views=[])
        keep = ~trial_mask
        for uid, baseline in baselines.items():
            view = owner.viewpoints[uid]
            owner._prepare_viewpoint_for_mapping(view)
            package = render_fn(view, model, owner.pipeline_params, owner.background, mask=keep)
            trial = validation_errors(package, view, params)
            passed, report = compare_errors(baseline, trial, params)
            batch_diag['views'].append(dict(uid=int(uid), passed=passed, losses=report))
            del package, trial
            if not passed:
                batch_diag['accepted'] = False
                batch_diag['reason'] = 'validation_loss_increase'
                break
        if batch_diag['accepted']:
            accepted = trial_mask
        diag['batches'].append(batch_diag)
    diag['accepted_count'] = int(accepted.sum().item())
    return accepted, diag


def prune_validated_low_contribution(owner, frame_idx, view_ids, render_fn):
    from utils.logging_utils import Log
    started = time.perf_counter()
    try:
        mask, diag = evaluate_low_contribution(owner, frame_idx, view_ids, render_fn)
    except (RuntimeError, ValueError, TypeError) as exc:
        # Rendering trials never alter model parameters, so failure leaves the
        # map intact. Do not fall through to unvalidated high-error pruning.
        Log(f"VCP validated skipped: frame={frame_idx} reason={exc}", tag='Mapping')
        return 0
    removed = owner._prune_gaussians_and_visibility(mask) if bool(mask.any()) else 0
    diag.update(removed=int(removed), elapsed_s=time.perf_counter() - started)
    Log('VCP validated diagnostics ' + json.dumps(diag), tag='Mapping')
    Log(f"VCP keyframes={owner._keyframe_count} mode=validated_low_contribution "
        f"sampled_views={len(view_ids)} candidates={diag['candidate_count']} "
        f"accepted={diag['accepted_count']} removed={removed} active_before={diag['points']}",
        tag='Mapping')
    return removed
