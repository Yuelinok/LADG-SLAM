"""Historical appearance refinement from original measured training SAM only.

This is a new, isolated optimization, not checkpoint optimizer continuation.
Geometry and recovery networks retain their original values and authority.
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch

from main.dynamic.sam2_geometry import unpack_instance_mask
from main.dynamic.dynamic_owned_render import render_owned_dynamic
from main.dynamic.dynamic_training import dynamic_render_context, dynamic_reconstruction_loss


def select_training_views(cameras, object_ids=None):
    """Return measured original-SAM masks; evaluation caches are never read."""
    allowed = None if object_ids is None else set(map(int, object_ids))
    views, rejected = [], Counter()
    for key, meta in sorted(cameras.items(), key=lambda item: int(item[0])):
        uid = int(key)
        if (not isinstance(meta, dict) or int(meta.get('uid', -1)) != uid
                or meta.get('_dynamic_objects_resolved') is not True
                or int(meta.get('_dynamic_pose_uid', uid)) != uid):
            rejected['unresolved_or_stale_camera'] += 1
            continue
        shape = (int(meta.get('image_height', 0)), int(meta.get('image_width', 0)))
        if min(shape) <= 0:
            rejected['invalid_shape'] += 1
            continue
        poses, masks, blocked = meta.get('dynamic_obj_poses') or {}, {}, set()
        for box in meta.get('dynamic_boxes3d') or []:
            obj_id = int(box.get('id', -1))
            if obj_id < 0 or (allowed is not None and obj_id not in allowed):
                continue
            quality = box.get('_dynamic_pose_quality') or {}
            if (not isinstance(quality, dict) or quality.get('status') != 'measured'
                    or box.get('predicted', False) or box.get('_observation_recovery_render_only', False)):
                blocked.add(obj_id)
                rejected['untrusted_object_observation'] += 1
                continue
            if obj_id not in poses:
                rejected['missing_object_pose'] += 1
                continue
            mask = unpack_instance_mask(box, shape=shape, uid=uid)
            if mask is None or not bool(mask.any()):
                rejected['missing_invalid_or_empty_training_sam'] += 1
                continue
            masks[obj_id] = mask if obj_id not in masks else masks[obj_id] | mask
        for obj_id in blocked:
            masks.pop(obj_id, None)
        if masks:
            views.append(dict(uid=uid, metadata=meta, masks=masks))
    return views, dict(rejected)


def iter_training_views(views, rounds, seed=0):
    """Each fixed-seed round visits every legal view once, with all its pairs."""
    if type(rounds) is not int or rounds < 0 or type(seed) is not int:
        raise ValueError('rounds must be a nonnegative integer and seed an integer')
    generator = random.Random(seed)
    for round_index in range(rounds):
        order = list(range(len(views)))
        generator.shuffle(order)
        for position, index in enumerate(order):
            yield round_index, position, views[index]


class CompactAppearanceParameters:
    """One compact optimizer per object; an unselected object never steps."""
    def __init__(self, model, object_ids, dc_lr, opacity_lr, *, fit_rest=False, rest_lr=.000125):
        self.model, self.objects = model, {}
        if type(fit_rest) is not bool:
            raise ValueError('fit_rest must be a boolean')
        self.fit_rest = fit_rest
        self.parameter_names = ('dc', 'opacity', 'rest') if fit_rest else ('dc', 'opacity')
        for value in (dc_lr, opacity_lr) + ((rest_lr,) if fit_rest else ()):
            if not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError('Appearance learning rates must be finite and positive')
        if fit_rest and (getattr(model, 'active_sh_degree', None) != 1
                or getattr(model, 'max_sh_degree', None) != 1
                or tuple(model._features_rest.shape[1:]) != (3, 3)):
            raise ValueError('Rest refinement requires existing active/max SH1 coefficients; no degree/shape changes')
        ids = model.dynamic_obj_ids.to(model._xyz.device)
        dynamic = model.dygs.to(device=ids.device, dtype=torch.bool)
        for obj_id in sorted(set(map(int, object_ids))):
            rows = torch.nonzero(dynamic & (ids == obj_id), as_tuple=False).flatten()
            if not len(rows):
                raise ValueError('No dynamic model rows for object ' + str(obj_id))
            dc = torch.nn.Parameter(model._features_dc.detach().index_select(0, rows).clone())
            opacity = torch.nn.Parameter(model._opacity.detach().index_select(0, rows).clone())
            groups = [dict(params=[dc], lr=float(dc_lr)), dict(params=[opacity], lr=float(opacity_lr))]
            item = dict(rows=rows, dc=dc, opacity=opacity, steps=0,
                                       dc_nonzero_gradient_steps=0, opacity_nonzero_gradient_steps=0,
                                       dc_changed_steps=0, opacity_changed_steps=0)
            if fit_rest:
                item['rest'] = torch.nn.Parameter(model._features_rest.detach().index_select(0, rows).clone())
                item.update(rest_nonzero_gradient_steps=0, rest_changed_steps=0)
                groups.append(dict(params=[item['rest']], lr=float(rest_lr)))
            item['optimizer'] = torch.optim.Adam(groups, eps=1e-15)
            self.objects[obj_id] = item

    def proxy(self, object_ids):
        object_ids = tuple(sorted(set(map(int, object_ids))))
        dc, opacity = self.model._features_dc.detach(), self.model._opacity.detach()
        rest = self.model._features_rest.detach() if self.fit_rest else None
        for obj_id in object_ids:
            item = self.objects[obj_id]
            item['optimizer'].zero_grad(set_to_none=True)
            dc = dc.index_copy(0, item['rows'], item['dc'])
            opacity = opacity.index_copy(0, item['rows'], item['opacity'])
            if self.fit_rest:
                rest = rest.index_copy(0, item['rows'], item['rest'])
        return AppearanceOnlyRenderModel(self.model, dc, opacity, object_ids, rest=rest)

    def step(self, object_ids):
        selected_ids = sorted(set(map(int, object_ids)))
        selected = [self.objects[obj_id] for obj_id in selected_ids]
        changes = {}
        for item in selected:
            for name in self.parameter_names:
                gradient = item[name].grad
                if gradient is None:
                    raise RuntimeError('Detached owned compact appearance gradient: ' + name)
                if not bool(torch.isfinite(gradient).all()):
                    raise RuntimeError('Nonfinite appearance gradient')
                item[name + '_nonzero_gradient_steps'] += int(bool(gradient.ne(0).any()))
        for obj_id, item in zip(selected_ids, selected):
            previous = {name: item[name].detach().clone() for name in self.parameter_names}
            item['optimizer'].step()
            if not all(bool(torch.isfinite(item[name]).all()) for name in self.parameter_names):
                raise RuntimeError('Nonfinite appearance parameter')
            changes[str(obj_id)] = {}
            for name in self.parameter_names:
                changed = bool(item[name].detach().ne(previous[name]).any())
                item[name + '_changed_steps'] += int(changed)
                changes[str(obj_id)][name + '_changed'] = changed
                changes[str(obj_id)][name + '_nonzero_gradient'] = bool(item[name].grad.ne(0).any())
        with torch.no_grad():
            for item in selected:
                self.model._features_dc.index_copy_(0, item['rows'], item['dc'])
                self.model._opacity.index_copy_(0, item['rows'], item['opacity'])
                if self.fit_rest:
                    self.model._features_rest.index_copy_(0, item['rows'], item['rest'])
                item['steps'] += 1
        return changes


class AppearanceOnlyRenderModel:
    """Appearance gradient authorization without changing persistent recovery.

    Geometry is evaluated on the real source under no_grad, including its real
    recovery network. Only renderer gradient-freeze metadata is filtered for
    explicitly selected measured appearance owners on this temporary proxy.
    """
    _geometry = frozenset({'_xyz', '_scaling', '_rotation', '_features_rest', '_dynamic_local_delta',
        'get_xyz', 'get_xyz_without_dynamic_residual', 'get_scaling', 'get_rotation',
        'get_sg_axis', 'get_sg_sharpness', 'get_sg_color'})

    def __init__(self, model, dc, opacity, authorized, *, rest=None):
        self._source, self._features_dc, self._opacity = model, dc, opacity
        self._authorized, self._cache = frozenset(authorized), {}
        self._fit_rest = rest is not None
        if self._fit_rest:
            self._features_rest = rest

    def __getattr__(self, name):
        if name in ('_training_frozen_dynamic_obj_ids', '_recovery_render_only_obj_ids'):
            return frozenset(getattr(self._source, name, None) or ()) - self._authorized
        if name == '_dynamic_recovery_started':
            return {key: value for key, value in (getattr(self._source, name, None) or {}).items()
                    if int(key) not in self._authorized}
        if name in self._geometry:
            if name not in self._cache:
                with torch.no_grad():
                    value = getattr(self._source, name)
                    self._cache[name] = value.detach() if torch.is_tensor(value) else value
            return self._cache[name]
        return getattr(self._source, name)

    @property
    def get_features(self):
        if 'features' not in self._cache:
            method = getattr(self._source, '_effective_features_dc_from_raw', None)
            dc = (method(self._features_dc, getattr(self._source, '_base_rgb', None))
                  if method is not None else self._features_dc)
            if self._fit_rest:
                from main.mapping.gaussian_sh_guard import effective_sh_rest
                # Keep raw compact leaves trainable and apply the production bound
                # exactly once. Copyback below stores raw, never bounded coefficients.
                rest = effective_sh_rest(self._features_rest, getattr(self._source, 'config', None))
            else:
                rest = self._source._features_rest.detach()
                rest_method = getattr(self._source, 'get_effective_features_rest', None)
                if rest_method is not None:
                    with torch.no_grad():
                        rest = rest_method().detach()
            self._cache['features'] = torch.cat((dc, rest), dim=1)
        return self._cache['features']

    @property
    def get_opacity(self):
        opacity = self._opacity.sigmoid()
        visibility = getattr(self._source, 'get_dynamic_visibility', None)
        return opacity if visibility is None else opacity * visibility.detach()[:, None]

    @property
    def get_scaling_n_opacity_with_3D_filter(self):
        scales = self.get_scaling
        if scales.shape[-1] == 1:
            scales = scales.repeat(1, 3)
        filter_value = getattr(self._source, 'filter_3D', None)
        if not torch.is_tensor(filter_value) or filter_value.shape != (len(scales), 1):
            raise ValueError('Appearance refinement requires an existing aligned 3D filter')
        squared = scales.square()
        filtered = squared + filter_value.detach().square()
        coefficient = torch.sqrt(squared.prod(1).clamp_min(1e-12) / filtered.prod(1).clamp_min(1e-12))
        return filtered.sqrt(), self.get_opacity * coefficient[:, None]

    @property
    def get_opacity_with_3D_filter(self):
        return self.get_scaling_n_opacity_with_3D_filter[1]

    def get_covariance(self, scaling_modifier=1.):
        with torch.no_grad():
            return self._source.get_covariance(scaling_modifier).detach()


def _hash_value(value, digest):
    if torch.is_tensor(value):
        tensor = value.detach().contiguous().cpu()
        digest.update(str((str(tensor.dtype), tuple(tensor.shape))).encode())
        digest.update(tensor.numpy().tobytes())
    elif isinstance(value, np.ndarray):
        digest.update(str((value.dtype.str, value.shape)).encode())
        digest.update(value.tobytes())
    elif isinstance(value, dict):
        for key in sorted(value, key=str):
            digest.update(repr(key).encode())
            _hash_value(value[key], digest)
    elif isinstance(value, (tuple, list, set, frozenset)):
        for item in sorted(value, key=repr) if isinstance(value, (set, frozenset)) else value:
            _hash_value(item, digest)
    else:
        digest.update(repr(value).encode())


def invariant_fingerprint(model, selected_ids, cameras, *, fit_rest=False):
    """Bind frozen tensors, all networks/state, input poses and unowned radiance."""
    fields = ('_xyz', '_scaling', '_rotation', '_dynamic_local_delta', '_base_rgb',
              'dynamic_obj_local_xyz', 'dynamic_obj_ids', 'dygs', 'filter_3D',
              '_dynamic_recovery_started', '_dynamic_recovery_latest_real_uid',
              '_training_frozen_dynamic_obj_ids', '_recovery_render_only_obj_ids',
              'active_sh_degree', 'max_sh_degree')
    if not fit_rest:
        fields += ('_features_rest',)
    digest = hashlib.sha256()
    for name in fields:
        digest.update(name.encode())
        _hash_value(getattr(model, name, None), digest)
    networks = [getattr(model, 'dynamic_residual_mlp', None)]
    networks.extend(network for _, network in sorted((getattr(model, '_dynamic_recovery_mlps', None) or {}).items()))
    for network in networks:
        if network is not None:
            _hash_value(network.state_dict(), digest)
            _hash_value([parameter.requires_grad for parameter in network.parameters()], digest)
    ids = model.dynamic_obj_ids.to(model._xyz.device)
    dynamic = model.dygs.to(device=ids.device, dtype=torch.bool)
    owned = dynamic & torch.isin(ids, ids.new_tensor(list(selected_ids)))
    for name in ('_features_dc', '_opacity') + (('_features_rest',) if fit_rest else ()):
        digest.update(name.encode())
        _hash_value(getattr(model, name).detach()[~owned], digest)
    for uid, meta in sorted(cameras.items(), key=lambda item: int(item[0])):
        _hash_value((uid, meta.get('R'), meta.get('T'), meta.get('dynamic_obj_poses')), digest)
    return digest.hexdigest()


def _camera_from_metadata(meta, rgb_dir, device):
    import cv2
    from utils.camera_utils import Camera
    uid = int(meta['uid'])
    image = cv2.imread(str(Path(rgb_dir) / ('%010d.png' % uid)))
    shape = (int(meta['image_height']), int(meta['image_width']))
    if image is None or image.shape != shape + (3,):
        raise ValueError('Missing/invalid original training RGB for UID ' + str(uid))
    rgb = torch.as_tensor(cv2.cvtColor(image, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).copy(),
                          device=device, dtype=torch.float32) / 255.
    camera = Camera(uid, rgb, None, torch.eye(4, device=device), meta['projection_matrix'],
        *[meta[key] for key in ('fx', 'fy', 'cx', 'cy', 'FoVx', 'FoVy', 'image_height', 'image_width')], device=device)
    # Only original training metadata; never copy the evaluation cache.
    for name in ('timestamp', 'dynamic_boxes3d', 'dynamic_obj_poses', '_dynamic_objects_resolved',
                 '_dynamic_pose_uid', '_dynamic_pose_frame_time', '_dynamic_pose_loop_version', 'loop_pose_version'):
        if name in meta:
            setattr(camera, name, meta[name])
    if not camera.update_RT(meta['R'], meta['T'], source='historical_appearance_original_estimated_pose'):
        raise ValueError('Invalid original estimated training pose')
    with torch.no_grad():
        for name in ('exposure_a', 'exposure_b'):
            if meta.get(name) is not None:
                target = getattr(camera, name)
                value = torch.as_tensor(meta[name], device=device, dtype=target.dtype)
                if value.numel() != target.numel() or not bool(torch.isfinite(value).all()):
                    raise ValueError('Invalid original training exposure: ' + name)
                target.copy_(value.reshape_as(target))
    for name in ('cam_rot_delta', 'cam_trans_delta', 'exposure_a', 'exposure_b'):
        value = getattr(camera, name, None)
        if torch.is_tensor(value):
            value.requires_grad_(False)
    return camera


def _renderer():
    from gaussian_splatting.gaussian_renderer import render
    return render


def refine_dynamic_appearance(model, training_cameras, config, rgb_dir, *, rounds, output_dir,
                              dc_lr=.0025, opacity_lr=.01, seed=0, progress_callback=None,
                              fit_rest=False, rest_lr=.000125):
    """Fixed-round, view-balanced owned appearance updates; return JSON-safe summary."""
    from types import SimpleNamespace
    # Validate iteration arguments before writing outputs or changing model rows.
    if type(rounds) is not int or rounds < 0 or type(seed) is not int:
        raise ValueError('rounds must be nonnegative integer and seed an integer')
    ids = model.dynamic_obj_ids[model.dygs.bool()].unique().tolist()
    views, rejected = select_training_views(training_cameras, ids)
    from main.lio.lio_mapping_guard import decision as motion_admission
    admitted, motion_rejections = [], []
    for view in views:
        admission = motion_admission(config, SimpleNamespace(**view['metadata']))
        if admission['allowed']:
            admitted.append(view)
        else:
            motion_rejections.append(dict(uid=view['uid'], **admission))
            reason = 'motion_guard:' + admission['reason']
            rejected[reason] = rejected.get(reason, 0) + 1
    views = admitted
    if not views:
        raise ValueError('No measured original training SAM views are recoverable: ' + json.dumps(rejected))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    per_object = Counter(obj_id for view in views for obj_id in view['masks'])
    inventory = dict(views=len(views), object_pairs=sum(per_object.values()),
        per_object_pairs={str(key): value for key, value in sorted(per_object.items())}, rejected=rejected,
        motion_guard_rejected_views=motion_rejections,
        view_objects=[dict(uid=view['uid'], object_ids=sorted(view['masks']),
            training_sam_pixels={str(key): int(mask.sum()) for key, mask in view['masks'].items()}) for view in views])
    (output_dir / 'training_inventory.json').write_text(json.dumps(inventory, indent=2) + '\n')
    cfg = dict(config, Training=dict(config.get('Training', {}), dynamic_depth_loss_weight=0.))
    before = invariant_fingerprint(model, per_object, training_cameras, fit_rest=fit_rest)
    leaves = CompactAppearanceParameters(model, per_object, dc_lr, opacity_lr,
                                        fit_rest=fit_rest, rest_lr=rest_lr)
    pipeline = SimpleNamespace(**config['pipeline_params'])
    background = model._xyz.new_full((3,), float(config.get('model_params', {}).get('white_background', False)))
    renderer, total_steps = _renderer(), 0
    try:
        with (output_dir / 'per_step.jsonl').open('x') as stream:
            for round_index, position, view in iter_training_views(views, rounds, seed):
                camera = _camera_from_metadata(view['metadata'], rgb_dir, model._xyz.device)
                if cfg.get('Backend', {}).get('Mapping', {}).get('apply_exposure', False):
                    if any(view['metadata'].get(name) is None for name in ('exposure_a', 'exposure_b')):
                        raise ValueError('Exposure-enabled refinement requires original saved exposures')
                owners = sorted(view['masks'])
                with dynamic_render_context(model, camera, cfg):
                    proxy = leaves.proxy(owners)
                    package, contributions = render_owned_dynamic(renderer, camera, proxy, pipeline, background, owners)
                    if package is None or not bool(torch.isfinite(package['render']).all()):
                        raise RuntimeError('Invalid appearance render for UID ' + str(view['uid']))
                    loss, stats = package['render'].reshape(-1)[:0].sum(), {}
                    pixels = sum(int(mask.sum()) for mask in view['masks'].values())
                    for obj_id, mask in view['masks'].items():
                        package['dynamic_contribution_alpha'] = contributions[obj_id]
                        obj_loss, item = dynamic_reconstruction_loss(package, camera, cfg, mask=mask)
                        weight = int(mask.sum()) / pixels
                        loss = loss + weight * obj_loss
                        stats[str(obj_id)] = item
                    if not bool(torch.isfinite(loss)) or not loss.requires_grad:
                        raise RuntimeError('Invalid or detached appearance loss')
                    loss.backward()
                    changes = leaves.step(owners)
                total_steps += 1
                record = dict(step=total_steps, round=round_index, position=position, uid=view['uid'],
                              object_ids=owners, loss=float(loss.detach()), objects=stats, appearance_updates=changes)
                stream.write(json.dumps(record, allow_nan=False) + '\n')
                stream.flush()
                if progress_callback is not None:
                    progress_callback(record)
                del camera, proxy, package, contributions, loss
        after = invariant_fingerprint(model, per_object, training_cameras, fit_rest=fit_rest)
        if after != before:
            raise RuntimeError('Appearance refinement changed protected model/camera state')
        summary = dict(status='PASS_APPEARANCE_REFINEMENT_INVARIANTS', rounds=rounds, seed=seed,
            steps=total_steps, training_views=len(views), training_object_pairs=sum(per_object.values()),
            per_object_steps={str(key): item['steps'] for key, item in leaves.objects.items()},
            per_object_update_evidence={str(key): {name: item[name] for name in
                tuple(name + suffix for name in leaves.parameter_names
                      for suffix in ('_nonzero_gradient_steps', '_changed_steps'))}
                for key, item in leaves.objects.items()},
            dc_lr=dc_lr, opacity_lr=opacity_lr, fit_rest=fit_rest,
            rest_lr=rest_lr if fit_rest else None, depth_loss_weight=0.,
            active_sh_degree=getattr(model, 'active_sh_degree', None),
            max_sh_degree=getattr(model, 'max_sh_degree', None),
            motion_guard_rejected_views=motion_rejections,
            protected_state_sha256_before=before, protected_state_sha256_after=after,
            protected_state_equal=True, allowed_updates=['selected_dynamic_features_dc', 'selected_dynamic_opacity']
                + (['selected_dynamic_features_rest_raw'] if fit_rest else []),
            mask_authority='original backend measured training SAM bits with matching UID/shape; never evaluation cache or fixed scoring masks',
            optimizer_protocol='new independent compact Adam per object, stepped only when that measured object owns this view',
            schedule='each fixed-seed shuffled round visits all legal original training views exactly once; no evaluation-based early stop')
        (output_dir / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
        return summary
    except Exception as error:
        (output_dir / 'failure.json').write_text(json.dumps(dict(status='FAIL_REFINEMENT', steps=total_steps,
            error=type(error).__name__ + ': ' + str(error)), indent=2) + '\n')
        raise
