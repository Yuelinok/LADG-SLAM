"""Tracking-only robust depth supervision and fixed-support validation."""
import math

import torch


def normalized_depth_loss(depth, target, mask, cfg):
    # A finite target defines support; nonfinite predictions must not poison
    # masked arithmetic or improve the denominator by silently disappearing.
    support = mask.bool() & torch.isfinite(target) & (target > .01)
    count = support.sum()
    safe_target = torch.where(support, target, torch.zeros_like(target))
    safe_depth = torch.nan_to_num(depth, nan=0., posinf=0., neginf=0.)
    residual = torch.where(support, safe_depth - safe_target, torch.zeros_like(depth))
    beta = float(cfg.get('tracking_depth_huber_m', .10))
    absolute = residual.abs()
    robust = torch.where(absolute <= beta, .5 * residual.square() / beta, absolute - .5 * beta)
    enough = count >= int(cfg.get('tracking_depth_min_pixels', 100))
    return robust.sum() / count.clamp_min(1) * enough.to(depth.dtype)


class FixedDepthCheck:
    """One support mask for the initial pose and every candidate in a frame.

    Missing/low-opacity predictions incur the same clipped error as an outlier;
    they cannot lower the score by hiding difficult pixels. Counts and mean
    absolute residual are independent of exposure and the photometric loss.
    """
    def __init__(self, view, config):
        from utils.slam_utils import _get_supervision_depth, _use_lidar_depth_supervision, _static_dynamic_mask
        self.cfg = config['Training']
        target, _ = _get_supervision_depth(view, view.R.device, _use_lidar_depth_supervision(config))
        self.target = None if target is None else target.detach()
        self.support = None
        self.baseline = None
        self.initial_valid = None
        self.initial_residual = None
        if target is not None:
            self.support = torch.isfinite(target) & (target > .01)
            static = _static_dynamic_mask(config, view, target.shape, 'tracking', target.device)
            if static is not None:
                self.support &= static

    @torch.no_grad()
    def score(self, package):
        if self.support is None:
            return dict(available=False, reason='no_depth')
        if package is None or package.get('render_failed', False):
            return dict(available=False, reason='render_failed')
        depth, opacity = package['depth'].detach(), package['opacity'].detach()
        valid = (torch.isfinite(depth) & (depth > .01) & torch.isfinite(opacity)
                 & (opacity >= float(self.cfg.get('depth_opacity_threshold', .1))))
        cap = float(self.cfg.get('tracking_depth_guard_error_cap_m', 2.))
        residual = (torch.nan_to_num(depth, nan=0., posinf=0., neginf=0.)
                    - torch.nan_to_num(self.target, nan=0., posinf=0., neginf=0.)).abs()
        error = torch.where(valid, residual.clamp_max(cap), torch.full_like(residual, cap))
        count = self.support.sum()
        values = [count.to(depth.dtype),
            torch.where(self.support, error, torch.zeros_like(error)).sum() / count.clamp_min(1),
            (self.support & ~valid).sum().to(depth.dtype) / count.clamp_min(1)]
        common_enabled = self.cfg.get('use_tracking_common_depth_guard', False)
        if common_enabled:
            if self.baseline is None:
                self.initial_valid = (self.support & valid).clone()
                self.initial_residual = residual.clone()
            if self.initial_valid is not None:
                common = self.initial_valid & valid
                n_common = common.sum()
                values.extend([self.initial_valid.sum().to(depth.dtype), n_common.to(depth.dtype),
                    torch.where(common, self.initial_residual, 0.).sum() / n_common.clamp_min(1),
                    torch.where(common, residual, 0.).sum() / n_common.clamp_min(1),
                    (self.support & valid & ~self.initial_valid).sum().to(depth.dtype)])
        # One small transfer per checkpoint, not per optimizer iteration.
        measurements = torch.stack(values).cpu().tolist()
        n, score, invalid = measurements[:3]
        result = dict(available=n >= int(self.cfg.get('tracking_depth_min_pixels', 100)),
                    reason='measured' if n else 'empty_support', pixels=int(n), score_m=score,
                    invalid_fraction=invalid)
        if len(measurements) > 3:
            initial, common, before, after, gained = measurements[3:]
            result['common'] = dict(initial_pixels=int(initial), pixels=int(common),
                before_l1_m=before, after_l1_m=after, gained_pixels=int(gained),
                lost_fraction=(initial-common)/max(initial, 1.))
        return result

    def check(self, package):
        current = self.score(package)
        if self.baseline is None:
            self.baseline = current
        before = self.baseline
        if not before['available']:
            # No depth is not a claim of geometric quality. Gyro/LiDAR checks
            # remain responsible; retain this reason in the final diagnostic.
            return dict(accepted=True, reason='depth_unavailable', before=before, after=current)
        if not current['available']:
            return dict(accepted=False, reason='depth_candidate_unavailable', before=before, after=current)
        allowance = max(float(self.cfg.get('tracking_depth_guard_abs_m', .03)),
                        before['score_m'] * float(self.cfg.get('tracking_depth_guard_relative', .03)))
        good = math.isfinite(current['score_m']) and current['score_m'] <= before['score_m'] + allowance
        good = good and current['invalid_fraction'] <= before['invalid_fraction'] + float(
            self.cfg.get('tracking_depth_guard_invalid_increase', .01))
        reason = 'passed' if good else 'depth_worsened'
        common = current.get('common')
        minimum = int(self.cfg.get('tracking_depth_min_pixels', 100))
        if common is not None:
            common['available'] = common['initial_pixels'] >= minimum
            if common['available']:
                common['allowance_m'] = max(float(self.cfg.get('tracking_common_depth_abs_m', .03)),
                    common['before_l1_m'] * float(self.cfg.get('tracking_common_depth_relative', .03)))
                retained = (common['pixels'] >= minimum and common['lost_fraction'] <=
                            float(self.cfg.get('tracking_common_depth_max_lost_fraction', .01)))
                stable = (math.isfinite(common['after_l1_m']) and common['after_l1_m'] <=
                          common['before_l1_m'] + common['allowance_m'])
                if not retained or not stable:
                    good = False
                    reason = 'depth_common_support_lost' if not retained else 'depth_common_worsened'
        return dict(accepted=bool(good), reason=reason,
                    allowance_m=allowance, before=before, after=current)
