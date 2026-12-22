"""Select a geometrically supported checkpoint when the final fit deteriorates.

Selection is pure and can be replayed on logs. Actual restoration is performed
before the frontend's existing acceptance gates and LIO state synchronization.
"""
import math
import copy

import torch


def adaptive_policy(config):
    """Defaults do not change legacy checkpoint timing or stopping."""
    if not config.get('tracking_checkpoint_adaptive_enabled',False):return dict(enabled=False)
    def number(name,default,minimum=0.,integer=False):
        value=config.get('tracking_checkpoint_adaptive_'+name,default)
        if isinstance(value,bool)or not isinstance(value,(int,float))or not math.isfinite(value)or value<minimum:
            raise ValueError('invalid tracking_checkpoint_adaptive_'+name)
        if integer and int(value)!=value:raise ValueError('tracking_checkpoint_adaptive_'+name+' must be an integer')
        return int(value)if integer else float(value)
    steps=config.get('tracking_checkpoint_adaptive_steps',[10,20,30,40,60,80])
    if not isinstance(steps,(tuple,list))or not steps:raise ValueError('adaptive steps must be a nonempty list')
    if any(isinstance(s,bool)or not isinstance(s,(int,float))or not math.isfinite(s)or s<=0 or int(s)!=s for s in steps):
        raise ValueError('adaptive steps must be positive integers')
    result=dict(enabled=True,min_step=number('min_step',10,1,True),steps=sorted(set(map(int,steps))),
        bad_checkpoints=number('bad_checkpoints',2,2,True),lr_scale=number('lr_scale',.5),
        max_lr_reductions=number('max_lr_reductions',1,0,True),loss_relative=number('loss_relative',.01),
        psnr_drop_db=number('psnr_drop_db',.1),coverage_drop=number('coverage_drop',.01),
        depth_invalid_increase=number('depth_invalid_increase',.01))
    if not 0.<result['lr_scale']<1.:raise ValueError('adaptive lr scale must lie in (0,1)')
    if result['coverage_drop']>1. or result['depth_invalid_increase']>1.:raise ValueError('adaptive support fractions exceed one')
    if max(result['steps'])<result['min_step']:raise ValueError('all adaptive checkpoints precede min_step')
    return result


def pose_evidence(point):
    """A disabled/missing gyro/depth check is not a measured pass or failure."""
    value=point.get('tracking_pose_validation')or{}
    rotation=value.get('rotation')or{};depth=value.get('depth')or{}
    available=bool(rotation.get('available')or(depth.get('before')or{}).get('available'))
    return dict(available=available,accepted=value.get('accepted')if available else None,
                reason=value.get('reason','pose_evidence_unavailable'))


def measured_support(point):
    pose=pose_evidence(point);lidar=point.get('lidar_validation')or{}
    return bool(point.get('valid')and((pose['available']and pose['accepted']is True)
        or(lidar.get('accepted')is True and lidar.get('before')is not None)))


def deterioration(point,reference,policy):
    """Assess against ONE frozen supported reference, never a moving endpoint."""
    if not reference or not measured_support(reference):return 'missing','no_supported_reference'
    if not point.get('valid'):return 'missing','invalid_or_missing_measurement'
    pose=pose_evidence(point);baseline=pose_evidence(reference)
    if baseline['available']and baseline['accepted']is True and pose['available']and pose['accepted']is False:
        return 'bad','pose_'+pose['reason']
    geometry=point.get('lidar_validation')or{};initial=reference.get('lidar_validation')or{}
    actual_failures={'score_worsened','median_worsened','p90_worsened','correspondence_loss',
        'spatial_support_loss','insufficient_candidate_support','invalid_candidate_pose'}
    if (initial.get('accepted')is True and initial.get('before')is not None
            and geometry.get('accepted')is False and geometry.get('reason')in actual_failures):
        return 'bad','lidar_'+geometry['reason']
    keys=('loss_total','psnr_db','coverage')
    if not all(finite(point.get(k))and finite(reference.get(k))for k in keys):return 'missing','missing_fixed_region_metrics'
    loss=point['loss_total']>reference['loss_total']+max(1e-6,abs(reference['loss_total'])*policy['loss_relative'])
    psnr=point['psnr_db']<reference['psnr_db']-policy['psnr_drop_db']
    coverage=point['coverage']<reference['coverage']-policy['coverage_drop']
    depth=(finite(point.get('depth_invalid_fraction'))and finite(reference.get('depth_invalid_fraction'))
        and point['depth_invalid_fraction']>reference['depth_invalid_fraction']+policy['depth_invalid_increase'])
    if loss and psnr and(coverage or depth):return 'bad','fixed_region_quality_regression'
    available=pose['available']or geometry.get('before')is not None
    if not available:return 'missing','geometry_evidence_unavailable'
    return 'good','no_material_deterioration'


def scale_learning_rates(optimizer,factor):
    """Change future Adam steps only; preserve parameters, gradients and moments.

    The per-frame optimizer is never resumed from a restored camera snapshot.
    Validate every group before mutation so malformed groups cannot cause a
    partial learning-rate change. All groups, including exposure, scale alike.
    """
    if not finite(factor)or not 0.<factor<1.:raise ValueError('adaptive lr scale must lie in (0,1)')
    groups=getattr(optimizer,'param_groups',None)
    if not groups:raise ValueError('adaptive checkpoint requires a live optimizer')
    values=[group.get('lr')for group in groups]
    if not all(finite(value)and value>=0. for value in values):raise ValueError('invalid optimizer learning rate')
    result=[]
    for group,before in zip(groups,values):
        group['lr']=before*factor
        result.append(dict(name=group.get('name'),before=before,after=group['lr']))
    return result


class AdaptiveCheckpointGuard:
    """Require consecutive measured regressions; never restore a live Adam."""
    def __init__(self,policy):
        self.policy=policy;self.reference=None;self.episode_reference=None
        self.bad_count=0;self.reductions=0;self.disabled=False;self.last_step=None;self.last_decision=None

    def observe(self,point):
        step=int(point['step'])
        if self.last_step==step:return copy.deepcopy(self.last_decision)
        decision=dict(action='continue',stop=False,reason='disabled'if self.disabled else 'warming_up',
            step=step,lr_scale=1.,bad_checkpoints=self.bad_count,lr_reductions=self.reductions)
        if self.disabled or not self.policy['enabled']:
            self.last_step=step;self.last_decision=decision;return decision
        if self.reference is None and measured_support(point):self.reference=copy.deepcopy(point)
        reference=self.episode_reference or self.reference
        state,reason=deterioration(point,reference,self.policy)
        if step<self.policy['min_step']:
            state='warmup';reason='before_min_step'
        if state=='bad':
            if self.episode_reference is None:self.episode_reference=copy.deepcopy(self.reference)
            self.bad_count+=1
            if self.bad_count>=self.policy['bad_checkpoints']:
                self.bad_count=0
                if self.reductions<self.policy['max_lr_reductions']:
                    self.reductions+=1;decision.update(action='reduce_lr',lr_scale=self.policy['lr_scale'])
                else:decision.update(action='stop',stop=True)
        else:
            self.bad_count=0;self.episode_reference=None
            if measured_support(point)and self.reference is not None:
                # Move the reference only between episodes and only with fixed
                # RGB support; never reward disappearing coverage/invalid depth.
                ref=self.reference
                if (all(finite(point.get(k))and finite(ref.get(k))for k in('loss_total','psnr_db','coverage'))
                        and point['loss_total']<ref['loss_total']and point['psnr_db']>=ref['psnr_db']-1e-6
                        and point['coverage']>=ref['coverage']-self.policy['coverage_drop']
                        and(not finite(ref.get('depth_invalid_fraction'))or(finite(point.get('depth_invalid_fraction'))
                            and point['depth_invalid_fraction']<=ref['depth_invalid_fraction']+1e-12))):
                    self.reference=copy.deepcopy(point)
        decision.update(reason=('adaptive_checkpoint_deterioration'if decision['stop']else reason),
            evidence_state=state,reference_step=None if reference is None else reference['step'],
            bad_checkpoints=self.bad_count,lr_reductions=self.reductions)
        self.last_step=step;self.last_decision=copy.deepcopy(decision);return decision


def guard_policy(config):
    return dict(
        min_step=max(1, int(config.get("tracking_checkpoint_guard_min_step", 40))),
        steps=sorted({int(s) for s in config.get("tracking_checkpoint_guard_steps", [40, 60, 80]) if int(s) > 0}),
        loss_relative=max(0., float(config.get("tracking_checkpoint_guard_loss_relative", .01))),
        max_coverage_drop=max(0., float(config.get("tracking_checkpoint_guard_max_coverage_drop", .01))),
        max_depth_invalid_increase=max(0., float(config.get("tracking_checkpoint_guard_max_depth_invalid_increase", .01))),
        max_rotation_deg=float(config.get("gaussian_tracking_max_delta_r_deg", 0.)),
    )


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def eligible(point, policy, require_geometry=True):
    rotation = point.get("rotation_from_initial_deg")
    return bool(
        point.get("valid") and point.get("step", -1) >= policy["min_step"]
        and point.get("tracking_pose_validation", {}).get("accepted", True)
        and (not require_geometry or point.get("lidar_validation", {}).get("accepted") is True)
        and all(finite(point.get(k)) for k in ("loss_total", "psnr_db", "coverage"))
        and (policy["max_rotation_deg"] <= 0 or
             (finite(rotation) and rotation <= policy["max_rotation_deg"]))
    )


def select_restoration(points, final, policy, initial=None):
    result = dict(applied=False, reason="no_supported_checkpoint", selected_step=None,
                  final_step=final.get("step"), policy=policy)
    candidates = [p for p in points if eligible(p, policy) and p["step"] < final["step"]]
    if not candidates:
        return result
    geometry = final.get("lidar_validation", {})
    # A measured geometric failure is different from missing evidence. Never
    # use a failed endpoint's inflated opacity coverage as the recovery floor.
    recovery = (geometry.get("accepted") is False and geometry.get("reason") in {
        "score_worsened", "median_worsened", "p90_worsened", "correspondence_loss",
        "spatial_support_loss", "insufficient_candidate_support", "invalid_candidate_pose"})
    recovery = recovery or final.get("tracking_pose_validation", {}).get("accepted") is False
    reference = initial if recovery else final
    result.update(recovery_mode="geometry_failure" if recovery else "loss_regression",
                  quality_reference_step=None if reference is None else reference.get("step"))
    if recovery and (reference is None or not reference.get("valid") or
                     reference.get("lidar_validation", {}).get("accepted") is not True):
        result["reason"] = "no_supported_recovery_baseline"
        return result
    if reference.get("valid"):
        # A smaller opacity-weighted training loss alone is insufficient: keep
        # the fixed-region RGB and coverage evidence as additional constraints.
        candidates = [p for p in candidates
                      if finite(reference.get("psnr_db")) and p["psnr_db"] >= reference["psnr_db"] - 1e-6
                      and finite(reference.get("coverage"))
                      and p["coverage"] >= reference["coverage"] - policy["max_coverage_drop"]
                      and (not finite(reference.get("depth_invalid_fraction")) or
                           (finite(p.get("depth_invalid_fraction")) and
                            p["depth_invalid_fraction"] <= reference["depth_invalid_fraction"]
                            + policy["max_depth_invalid_increase"]))
                      and (not recovery or (finite(reference.get("loss_total")) and
                                            p["loss_total"] <= reference["loss_total"]))]
        if not candidates:
            result["reason"] = "fixed_region_quality_constraints"
            return result
    best = min(candidates, key=lambda p: (p["loss_total"], -p["step"]))
    result.update(selected_step=best["step"], selected=best, before=final)
    if not recovery and final.get("valid") and finite(final.get("loss_total")):
        increase = final["loss_total"] - best["loss_total"]
        result["loss_increase_relative"] = increase / max(abs(best["loss_total"]), 1e-12)
        if increase <= max(1e-6, abs(best["loss_total"]) * policy["loss_relative"]):
            result["reason"] = "no_material_loss_regression"
            return result
    result["reason"] = "restore_checkpoint"
    return result


def save_state(view):
    # No map, image, gradients or optimizer state is retained. The optimizer is
    # finished before any restoration, so its moments are never resumed.
    return tuple(getattr(view, key).detach().clone() for key in
                 ("R", "T", "exposure_a", "exposure_b", "cam_rot_delta", "cam_trans_delta"))


@torch.no_grad()
def restore_state(view, state):
    rotation, translation, exposure_a, exposure_b, rot_delta, trans_delta = state
    from tracking.gaussian_tracking_rotation import active, restore_pose
    restored = (restore_pose(view, rotation, translation, rot_delta) if active(view) else
                view.update_RT(rotation.clone(), translation.clone(), source="tracking_checkpoint_guard"))
    if restored is False:
        raise RuntimeError("checkpoint RT restore was rejected")
    view.exposure_a.copy_(exposure_a)
    view.exposure_b.copy_(exposure_b)
    view.cam_rot_delta.copy_(rot_delta)
    view.cam_trans_delta.copy_(trans_delta)
