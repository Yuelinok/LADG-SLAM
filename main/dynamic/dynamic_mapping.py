"""Opt-in extra mapping on recent, trusted observations of current objects.

The normal keyframe budget runs first. This bounded replay uses only past or
current measured observations, and keeps all work in the backend processing
interval. It does not insert points, densify, or authorize predicted poses.
"""
import math
from numbers import Integral

import torch


def _integer(training, name, default, minimum, maximum=None):
    try:
        value = float(training.get(name, default))
    except (TypeError, ValueError) as error:
        raise ValueError(name + " must be a finite integer") from error
    if not math.isfinite(value) or not value.is_integer() or value < minimum or (
            maximum is not None and value > maximum):
        bound = str(minimum) + (".." + str(maximum) if maximum is not None else " or greater")
        raise ValueError(name + " must be a finite integer in " + bound)
    return int(value)


def dynamic_mapping_settings(training):
    return dict(iterations=_integer(training, 'dynamic_mapping_extra_iterations', 0, 0, 256),
                recent_frames=_integer(training, 'dynamic_mapping_recent_frames', 16, 1))


def mapping_budget(training, model, key):
    """Select training work from the size of the resident dynamic scene."""
    if not training.get('use_dynamic_gaussians', False):
        return None
    levels = training.get('dynamic_mapping_budget_levels', ())
    if not levels:
        return None
    if not hasattr(model, '_xyz'):
        return None
    rows = len(model._xyz)
    for level in levels:
        limit = level.get('max_points')
        if limit is None or rows <= _integer(level, 'max_points', 0, 1):
            if key not in level:
                return None
            return _integer(level, key, 0, int(key != 'dynamic'), 256)
    return None


def _trusted_ids(viewpoint):
    if getattr(viewpoint, 'mapping_payload_retired', False):
        return set()
    poses = getattr(viewpoint, 'dynamic_obj_poses', None) or {}
    trusted, blocked = set(), set()
    for box in (getattr(viewpoint, 'dynamic_boxes3d', None) or []):
        obj_id = int(box.get('id', -1))
        quality = box.get('_dynamic_pose_quality') or {}
        measured = isinstance(quality, dict) and quality.get('status') == 'measured'
        if (obj_id < 0 or box.get('predicted', False)
                or box.get('_observation_recovery_render_only', False) or not measured):
            blocked.add(obj_id)
            continue
        pose = poses.get(obj_id)
        if pose is None or len(pose) != 2:
            continue
        rotation, center = pose
        if (not torch.is_tensor(rotation) or not torch.is_tensor(center)
                or rotation.shape != (3, 3) or center.shape != (3,)
                or not bool(torch.isfinite(rotation).all()) or not bool(torch.isfinite(center).all())):
            continue
        trusted.add(obj_id)
    return trusted - blocked


def _modeled_ids(model):
    sources = [model]
    archive = getattr(model, 'cpu_archive', None)
    if isinstance(archive, dict):
        sources.append(archive)
    cache = getattr(model, '_chunk_cache', None)
    if cache is not None:
        sources.extend(getattr(cache, 'cold', {}).values())
    result = set()
    for source in sources:
        dynamic = source.get('dygs') if isinstance(source, dict) else getattr(source, 'dygs', None)
        ids = source.get('dynamic_obj_ids') if isinstance(source, dict) else getattr(source, 'dynamic_obj_ids', None)
        if (not torch.is_tensor(dynamic) or not torch.is_tensor(ids)
                or dynamic.ndim != 1 or ids.shape != dynamic.shape):
            continue
        selected = ids[dynamic.to(device=ids.device, dtype=torch.bool)]
        result.update(int(value) for value in torch.unique(selected).detach().cpu().tolist()
                      if int(value) >= 0)
    return result


def balanced_dynamic_view_ids(candidate_ids, steps, *, spread_short=False):
    """Spend the unchanged extra budget in UID cycles, independent of KF flags."""
    if isinstance(steps, bool) or not isinstance(steps, Integral) or not 0 <= steps <= 256:
        raise ValueError('Dynamic view plan budget must be an integer in 0..256')
    values = list(candidate_ids)
    if any(isinstance(uid, bool) or not isinstance(uid, Integral) or uid < 0 for uid in values):
        raise ValueError('Dynamic view plan candidate UIDs must be nonnegative integers')
    ids = sorted(set(int(uid) for uid in values))
    if not ids:
        if steps:
            raise ValueError('A nonempty dynamic view plan needs candidate UIDs')
        return []
    if spread_short and 0 < steps < len(ids):
        # A short replay covers the window, including the just-measured view.
        # Taking the first N entries can exclude the current camera entirely.
        if steps == 1:
            return ids[-1:]
        return [ids[index * (len(ids) - 1) // (steps - 1)] for index in range(steps)]
    return [ids[index % len(ids)] for index in range(int(steps))]


def validate_dynamic_view_plan(viewpoints, candidate_ids, steps, view_plan, config):
    """Validate every explicit entry AFTER admission/retirement filtering.

    The optional plan is a dynamic-extra-only contract, not an alternative
    source of camera authority. Rejected entries fail before any optimization;
    they never silently shrink or redistribute the requested budget.
    """
    if view_plan is None:
        return None
    from main.lio.lio_mapping_guard import decision
    if not config.get('Training', {}).get('use_dynamic_gaussians', False):
        raise ValueError('Explicit dynamic view plans require dynamic mode')
    if not isinstance(view_plan, dict) or set(view_plan) != {'current_uid', 'object_ids', 'view_ids'}:
        raise ValueError('Invalid explicit dynamic view plan schema')
    if isinstance(steps, bool) or not isinstance(steps, Integral) or not 0 <= steps <= 256:
        raise ValueError('Dynamic view plan budget must be an integer in 0..256')
    current_uid = view_plan['current_uid']
    objects, ids = view_plan['object_ids'], view_plan['view_ids']
    if (isinstance(current_uid, bool) or not isinstance(current_uid, Integral) or current_uid < 0
            or not isinstance(objects, (list, tuple)) or not objects
            or any(isinstance(value, bool) or not isinstance(value, Integral) or value < 0 for value in objects)
            or len(set(objects)) != len(objects)
            or not isinstance(ids, (list, tuple)) or len(ids) != steps):
        raise ValueError('Invalid explicit dynamic view plan identity/budget')
    current = viewpoints.get(int(current_uid))
    object_ids = set(objects)
    camera_uid = getattr(current, 'uid', None)
    if (current is None or isinstance(camera_uid, bool) or not isinstance(camera_uid, Integral)
            or camera_uid != current_uid
            or not decision(config, current)['allowed']
            or not object_ids.issubset(_trusted_ids(current))):
        raise ValueError('Explicit dynamic view plan has no admitted current trusted authority')
    allowed = set(candidate_ids)
    checked = {int(current_uid)}
    result = []
    for uid in ids:
        if isinstance(uid, bool) or not isinstance(uid, Integral) or uid < 0 or uid > current_uid:
            raise ValueError('Explicit dynamic view plan contains an invalid/future UID')
        view = viewpoints.get(int(uid))
        camera_uid = getattr(view, 'uid', None)
        if (uid not in allowed or view is None or isinstance(camera_uid, bool)
                or not isinstance(camera_uid, Integral) or camera_uid != uid):
            raise ValueError('Explicit dynamic view plan contains an unavailable/untrusted UID: '+str(uid))
        if uid not in checked:
            # Repeated entries share the same immutable camera during this
            # synchronous check. Validate trust once per UID, avoiding repeated
            # GPU scalar readbacks while still checking every planned entry.
            if not decision(config, view)['allowed'] or not (_trusted_ids(view) & object_ids):
                raise ValueError('Explicit dynamic view plan contains an unavailable/untrusted UID: '+str(uid))
            checked.add(int(uid))
        result.append(int(uid))
    return result


def dynamic_mapping_plan(owner, viewpoint):
    training = owner.config.get('Training', {})
    settings = dynamic_mapping_settings(training)
    result = dict(status='disabled', iterations=settings['iterations'], object_ids=[], candidate_ids=[])
    if not training.get('use_dynamic_gaussians', False):
        return result
    if training.get('dynamic_mapping_budget_levels'):
        budget = mapping_budget(training, owner.gaussians, 'dynamic')
        if budget is not None:
            result['iterations'] = budget
    if not result['iterations']:
        return result
    from main.lio.lio_mapping_guard import decision
    if not decision(owner.config, viewpoint)['allowed']:
        result['status'] = 'current_not_admitted'
        return result
    object_ids = _trusted_ids(viewpoint) & _modeled_ids(owner.gaussians)
    result['object_ids'] = sorted(object_ids)
    if not object_ids:
        result['status'] = 'no_current_trusted_model'
        return result
    current_uid = int(viewpoint.uid)
    candidates = sorted(int(uid) for uid, view in owner.viewpoints.items()
                        if int(uid) == int(view.uid) and int(uid) <= current_uid
                        and bool(_trusted_ids(view) & object_ids)
                        and decision(owner.config, view)['allowed'])
    result['candidate_ids'] = candidates[-settings['recent_frames']:]
    result['status'] = 'ready' if result['candidate_ids'] else 'no_trusted_history'
    return result


def run_dynamic_mapping(owner, viewpoint):
    plan = dynamic_mapping_plan(owner, viewpoint)
    if plan['status'] == 'ready':
        spread_short = owner.config.get('Training', {}).get('dynamic_mapping_spread_short_replay', False)
        plan['view_plan'] = dict(current_uid=int(viewpoint.uid), object_ids=list(plan['object_ids']),
            view_ids=balanced_dynamic_view_ids(plan['candidate_ids'], plan['iterations'],
                                               spread_short=spread_short))
        owner.map(plan['candidate_ids'], steps=plan['iterations'],
                  allow_densification=False, apply_history_window=False, view_plan=plan['view_plan'])
    owner._last_dynamic_mapping_plan = plan
    return plan
