"""Fail-open, CPU-only frontend bridge for the isolated SAM2 process.

The parent imports neither SAM2 nor torch here. An enabled session sends only
RGB bytes and prompt arrays to its lazy worker. Instance masks enrich measured
LiDAR indices, never camera depth or object pose observations.
"""
import json
import math
from pathlib import Path
import time

import numpy as np


def _numpy(value, dtype=None):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _json(value):
    if isinstance(value, dict):
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return _json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _raw_indices(box, count):
    value = _numpy(box.get('motionbev_point_indices', box.get('point_indices', [])))
    if value.size and not np.issubdtype(value.dtype, np.integer):
        raise ValueError('box point indices are not integers')
    indices = np.unique(value.astype(np.int64, copy=False).reshape(-1))
    if np.any((indices < 0) | (indices >= count)):
        raise ValueError('box point indices outside current raw scan')
    return indices


class SAM2FrontendSession:
    def __init__(self, config, *, worker_factory=None, geometry=None, logger=None):
        self.config = config
        self.training = config.get('Training', {})
        self.enabled = bool(self.training.get('use_sam2_dynamic', False))
        self._worker_factory = worker_factory
        self._geometry_module = geometry
        self._logger = logger
        self._worker = None
        self._known = {}
        self._mask_history = {}
        self._sent_ids = set()
        self._last_uid = None
        self._last_timestamp = None
        self._shape = None
        self._last_warning = None
        self._packet_failure = None
        self._failure_error_type = ''
        self._epoch = 0
        self._closed = False

    def _log(self, message):
        if self._logger is not None:
            self._logger(message, tag='SAM2Dynamic')
        else:
            import logging
            logging.getLogger(__name__).warning(message)

    def _warn(self, reason, error_type=''):
        key = (reason, error_type)
        if self._last_warning != key:
            self._log('SAM2 fallback to MotionBEV observations: ' + reason +
                      (' (' + error_type + ')' if error_type else ''))
            self._last_warning = key

    def _geometry(self):
        if self._geometry_module is None:
            from main.dynamic import sam2_geometry
            self._geometry_module = sam2_geometry
        return self._geometry_module

    def _client(self):
        if self._worker is None:
            factory = self._worker_factory
            if factory is None:
                from main.dynamic.sam2_worker import SAM2Worker
                factory = SAM2Worker
            self._worker = factory(self.config)
        return self._worker

    def reset(self):
        """Reset this sequence's worker memory and source-ID association."""
        if self._worker is not None:
            try:
                self._worker.reset()
            except Exception as error:
                self._warn('worker reset failed: ' + str(error), type(error).__name__)
                self.close()
        self._known.clear()
        self._mask_history.clear()
        self._sent_ids.clear()
        self._last_uid = self._last_timestamp = self._shape = None
        self._packet_failure = self._last_warning = None
        self._failure_error_type = ''
        self._epoch += 1
        self._closed = False

    def close(self):
        """Only close this session's child process; safe on repeated shutdown."""
        worker, self._worker = self._worker, None
        self._closed = True
        self._known.clear()
        self._mask_history.clear()
        self._sent_ids.clear()
        if worker is not None:
            try:
                worker.close()
            except Exception as error:
                self._warn('worker close failed: ' + str(error), type(error).__name__)

    def _rgb(self, camera):
        height, width = int(camera.image_height), int(camera.image_width)
        rgb = _numpy(camera.original_image)
        if rgb.shape == (3, height, width):
            rgb = rgb.transpose(1, 2, 0)
        if rgb.shape != (height, width, 3) or not np.isfinite(rgb).all():
            raise ValueError('invalid camera RGB shape or nonfinite values')
        if rgb.dtype != np.uint8:
            if np.any((rgb < 0) | (rgb > 1)):
                raise ValueError('floating camera RGB must be in [0,1]')
            rgb = np.rint(rgb * 255).astype(np.uint8)
        return np.ascontiguousarray(rgb)

    def _validate_packet(self, packet, uid, timestamp, shape):
        if not isinstance(packet, dict) or packet.get('uid') != uid:
            raise ValueError('worker packet UID mismatch')
        packet_time = float(packet.get('timestamp', float('nan')))
        if not math.isfinite(packet_time) or abs(packet_time - timestamp) > 1e-6:
            raise ValueError('worker packet timestamp mismatch')
        if tuple(packet.get('shape', ())) != tuple(shape):
            raise ValueError('worker packet image shape mismatch')
        if not isinstance(packet.get('instances'), dict):
            raise ValueError('worker instances must be a source-ID dictionary')
        instances = {}
        for source_id, instance in packet['instances'].items():
            source_id = int(source_id)
            if source_id not in self._known or not isinstance(instance, dict):
                raise ValueError('worker returned an unknown source track ID')
            mask = _numpy(instance.get('mask'))
            if mask.shape != tuple(shape) or mask.dtype != np.bool_:
                raise ValueError('worker instance mask shape/dtype mismatch')
            score = instance.get('score')
            if score is not None and not math.isfinite(float(score)):
                raise ValueError('worker instance score is nonfinite')
            instances[source_id] = dict(instance, mask=mask)
        return instances

    def _finish(self, camera, stats, start, masks=None, accepted=None):
        stats['elapsed_ms'] = (time.perf_counter() - start) * 1000
        camera._sam2_dynamic_stats = _json(stats)
        camera._sam2_observed_uid = int(camera.uid)
        camera._sam2_observed_epoch = self._epoch
        self._last_uid = int(camera.uid)
        self._last_timestamp = float(getattr(camera, 'timestamp', camera.uid))
        self._shape = (int(camera.image_height), int(camera.image_width))
        try:
            self._export(camera, stats, masks or {}, accepted or {})
        except Exception as error:
            # Diagnostic filesystem errors cannot corrupt an already validated
            # observation or hide a successful/failed inference status.
            self._warn('diagnostic export failed: ' + str(error), type(error).__name__)
        return camera._sam2_dynamic_stats

    def _fallback(self, camera, stats, start, reason, error_type=''):
        if self._worker is not None:
            self._packet_failure = str(reason)
            self._failure_error_type = error_type
            self.close()
            self._closed = False
        stats.update(status='fallback', reason=str(reason), error_type=error_type)
        # Computed geometry is staged until commit. A rejected transaction has
        # inserted zero points even if its intermediate checks found candidates.
        stats.update(accepted_objects=0, added_points=0, propagated_2d_objects=0)
        for item in stats.get('objects', {}).values():
            if item.get('status') in ('accepted', 'propagated_2d_only'):
                item.update(status='motionbev_fallback', reason='observation_transaction_rejected', added_points=0)
        self._warn(str(reason), error_type)
        result = self._finish(camera, stats, start)
        if not self.training.get('sam2_fail_open', True):
            self.close()
            raise RuntimeError('SAM2Dynamic failed: ' + str(reason))
        return result

    def observe(self, camera):
        """Enrich this frame before tracking, initialization or mapping masks."""
        if not self.enabled:
            return {'status': 'disabled'}
        uid = int(camera.uid)
        if (getattr(camera, '_sam2_observed_uid', None) == uid and
                getattr(camera, '_sam2_observed_epoch', None) == self._epoch):
            return camera._sam2_dynamic_stats
        started = time.perf_counter()
        timestamp = float(getattr(camera, 'timestamp', uid))
        shape = (int(camera.image_height), int(camera.image_width))
        stats = dict(uid=uid, timestamp=timestamp, image_shape=shape, epoch=self._epoch,
                     status='pending', objects={}, accepted_objects=0,
                     added_points=0, propagated_2d_objects=0,
                     motionbev_fallback_objects=0, synthetic_points_created=0)
        if self._closed:
            return self._fallback(camera, stats, started, 'session is closed')
        if not math.isfinite(timestamp):
            return self._fallback(camera, stats, started, 'nonfinite camera timestamp')
        if self._last_uid is not None and (uid <= self._last_uid or shape != self._shape
                or timestamp < self._last_timestamp):
            self.reset()
            stats['epoch'] = self._epoch
        if self._packet_failure is not None:
            return self._fallback(camera, stats, started, self._packet_failure,
                                  self._failure_error_type or 'InvalidWorkerPacket')
        try:
            raw = _numpy(getattr(camera, 'lidar', None))
            if raw.ndim != 2 or raw.shape[1] < 3:
                return self._fallback(camera, stats, started, 'missing raw LiDAR observation')
            geometry = self._geometry()
            history_minimum_coverage = float(self.training.get('sam2_mask_history_min_seed_coverage', .75))
            if not math.isfinite(history_minimum_coverage) or not 0. <= history_minimum_coverage <= 1.:
                raise ValueError('invalid SAM2 history seed coverage')
            boxes = list(getattr(camera, 'dynamic_boxes3d', None) or [])
            prompts, originals, visible_counts = {}, {}, {}
            initial_min = max(1, int(self.training.get('sam2_min_initial_points', 12)))
            refresh_min = max(1, int(self.training.get('sam2_min_refresh_points', 20)))
            max_objects = max(1, min(8, int(self.training.get('sam2_max_objects', 8))))
            for box in boxes:
                source_id = int(box.get('id', -1))
                if source_id <= 0:
                    continue
                object_stats = stats['objects'].setdefault(source_id, {})
                try:
                    original = _raw_indices(box, len(raw))
                    originals[source_id] = original
                    prompt = geometry.prompt_from_camera(camera, box, self.config)
                    visible_count = len(prompt['pool_indices'])
                    visible_counts[source_id] = visible_count
                    object_stats['prompt'] = prompt.get('stats', {})
                    if source_id not in self._known:
                        if len(original) < initial_min or visible_count < initial_min:
                            object_stats.update(status='motionbev_fallback', reason='insufficient_initial_visible_seeds')
                            continue
                        if len(self._known) >= max_objects:
                            object_stats.update(status='motionbev_fallback', reason='worker_object_budget')
                            continue
                        self._known[source_id] = dict(last_visible_seed_uid=uid)
                    elif visible_count:
                        self._known[source_id]['last_visible_seed_uid'] = uid
                    prompts[source_id] = dict(points=prompt['points'], labels=prompt['labels'],
                        refresh=(len(original) >= refresh_min or source_id not in self._sent_ids))
                except Exception as error:
                    object_stats.update(status='motionbev_fallback', reason=str(error), error_type=type(error).__name__)
                    self._warn('invalid prompt for source ' + str(source_id) + ': ' + str(error), type(error).__name__)
            if not self._known:
                stats.update(status='no_prompts', reason='no qualified stable MotionBEV object')
                stats['motionbev_fallback_objects'] = len(boxes)
                return self._finish(camera, stats, started)
            rgb = self._rgb(camera)
            packet = self._client().process(rgb, uid, timestamp, prompts)
            worker_stats = packet.get('stats', {}) if isinstance(packet, dict) else {}
            stats['worker'] = worker_stats
            if worker_stats.get('status') != 'ok':
                self._packet_failure = str(worker_stats.get('reason', 'worker did not return ok status'))
                self._failure_error_type = worker_stats.get('error_type', '')
                self.close()
                self._closed = False
                return self._fallback(camera, stats, started,
                    worker_stats.get('reason', 'worker did not return ok status'), worker_stats.get('error_type', ''))
            try:
                instances = self._validate_packet(packet, uid, timestamp, shape)
                # The worker emits every active object's mask, including empty
                # masks; dropped and budget-rejected sources are absent. Use
                # its actual bounded state rather than accumulating detector IDs.
                active_ids = set(map(int, worker_stats.get('active_source_ids', instances)))
                if active_ids != set(instances) or len(active_ids) > max_objects:
                    raise ValueError('worker active source IDs disagree with instance masks or object budget')
            except Exception as error:
                self._packet_failure = str(error)
                self._failure_error_type = type(error).__name__
                self.close()
                # Latch malformed packets until an explicit sequence reset.
                self._closed = False
                return self._fallback(camera, stats, started, str(error), type(error).__name__)
            retired = set(self._known) - active_ids
            self._known = {source_id: self._known[source_id] for source_id in active_ids}
            self._mask_history = {source_id: history for source_id, history in self._mask_history.items()
                                  if source_id in active_ids}
            self._sent_ids = active_ids.copy()
            stats.update(active_source_ids=sorted(active_ids), retired_source_ids=sorted(retired))
            mask_checks = {}
            if self.training.get('sam2_dynamic_refine_on_geometry_failure', False):
                refine_prompts = {}
                repairable = {'insufficient_seed_coverage', 'no_seed_connected_component', 'empty_mask',
                    'mask_exceeds_seed_geometry_envelope', 'mask_temporal_area_spike',
                    'mask_temporal_area_collapse', 'mask_temporal_position_inconsistent'}
                minimum_positive = max(1, int(self.training.get('sam2_min_prompt_points', 3)))
                for source_id, instance in instances.items():
                    original = originals.get(source_id, np.empty(0, np.int64))
                    cleaned, validation = geometry.clean_instance_mask(instance['mask'], camera, original, self.config,
                        previous=self._mask_history.get(source_id))
                    mask_checks[source_id] = (cleaned, validation)
                    prompt = prompts.get(source_id)
                    if (cleaned is None and validation.get('reason') in repairable
                            and not instance.get('prompted', False) and prompt is not None
                            and len(original) >= refresh_min and visible_counts.get(source_id, 0) >= refresh_min
                            and np.count_nonzero(np.asarray(prompt['labels']) == 1) >= minimum_positive):
                        refine_prompts[source_id] = prompt
                        stats['objects'].setdefault(source_id, {}).update(
                            initial_mask_validation=validation,
                            initial_worker_mask_pixels=int(instance['mask'].sum()),
                            refine_requested=True, refine_reason=validation['reason'])
                if refine_prompts:
                    # One batch reuses the current child RGB/features. Calling
                    # process() again would append/reset temporal state instead.
                    refined_packet = self._client().refine_current(uid, timestamp, refine_prompts)
                    refinement = refined_packet.get('stats', {}) if isinstance(refined_packet, dict) else {}
                    stats['worker_refinement'] = refinement
                    if refinement.get('status') != 'ok':
                        return self._fallback(camera, stats, started,
                            'SAM2 current-frame refinement failed: ' +
                            str(refinement.get('reason', 'worker did not return ok status')),
                            refinement.get('error_type', 'SAM2RefinementError'))
                    refined = self._validate_packet(refined_packet, uid, timestamp, shape)
                    if (set(refined) != active_ids or
                            set(map(int, refinement.get('active_source_ids', refined))) != active_ids or
                            set(map(int, refinement.get('refined_source_ids', ()))) != set(refine_prompts)):
                        raise ValueError('SAM2 refinement source IDs disagree with the requested active sources')
                    for source_id in refine_prompts:
                        instance = refined[source_id]
                        if not instance.get('prompted', False):
                            raise ValueError('SAM2 refinement did not prompt the requested source')
                        instances[source_id] = instance
                        original = originals[source_id]
                        mask_checks[source_id] = geometry.clean_instance_mask(
                            instance['mask'], camera, original, self.config,
                            previous=self._mask_history.get(source_id))
                        stats['objects'][source_id]['refine_succeeded'] = mask_checks[source_id][0] is not None
            # Validate all masks before resolving ownership or completing any
            # scan. A source's results must not depend on worker dictionary order.
            from main.dynamic.sam2_mask_quality import (exclusive_instance_masks, mask_history,
                                                reserve_original_points)
            for source_id, instance in instances.items():
                if source_id not in mask_checks:
                    mask_checks[source_id] = geometry.clean_instance_mask(instance['mask'], camera,
                        originals.get(source_id, np.empty(0, np.int64)), self.config,
                        previous=self._mask_history.get(source_id))
            independent, ownership = exclusive_instance_masks(
                {source: item[0] for source, item in mask_checks.items() if item[0] is not None},
                camera, originals, self.config)
            for source, value in independent.items():
                if ownership.get(source, {}).get('removed_conflicting_pixels', 0):
                    mask_checks[source] = geometry.clean_instance_mask(value, camera, originals[source], self.config,
                        previous=self._mask_history.get(source))
            accepted, raw_masks = {}, {}
            tracking_union = np.zeros(shape, bool)
            max_propagation = max(0, int(self.training.get('sam2_max_2d_propagation_frames', 5)))
            max_fraction = float(self.training.get('sam2_mask_max_image_fraction', .35))
            for source_id, instance in instances.items():
                mask = instance['mask']
                raw_masks[source_id] = mask
                object_stats = stats['objects'].setdefault(source_id, {})
                object_stats.update(worker_mask_pixels=int(mask.sum()), score=instance.get('score'),
                                    prompted=bool(instance.get('prompted', False)))
                original = originals.get(source_id, np.empty(0, np.int64))
                if source_id in mask_checks:
                    cleaned, clean_stats = mask_checks[source_id]
                else:
                    cleaned, clean_stats = geometry.clean_instance_mask(mask, camera, original, self.config)
                object_stats['mask_validation'] = clean_stats
                if source_id in ownership:
                    object_stats['ownership'] = ownership[source_id]
                if cleaned is None:
                    object_stats.update(status='motionbev_fallback', reason=clean_stats.get('reason', 'mask_validation_failed'))
                    age = uid - self._known[source_id]['last_visible_seed_uid']
                    if (clean_stats.get('reason') == 'no_visible_seed_anchor' and mask.any()
                            and 0 < age <= max_propagation and mask.sum() <= mask.size * max_fraction):
                        # A visual track can continue without a 3D observation.
                        # It never becomes a new box or synthetic depth support.
                        tracking_union |= mask
                        object_stats['status'] = 'propagated_2d_only'
                        stats['propagated_2d_objects'] += 1
                    continue
                enriched, completion_stats = geometry.complete_points(camera, cleaned, original, self.config)
                enriched = np.unique(np.r_[original, np.asarray(enriched, np.int64)]).astype(np.int64)
                if np.any((enriched < 0) | (enriched >= len(raw))):
                    raise ValueError('completion returned indices outside current raw scan')
                before_reservation = len(enriched)
                if self.training.get('sam2_mask_exclusive_ownership', True):
                    enriched = reserve_original_points(enriched, original, source_id, originals)
                completion_stats['rejected_foreign_original_points'] = before_reservation-len(enriched)
                added = np.setdiff1d(enriched, original)
                completion_stats.update(added_count=len(added), accepted_count=len(enriched))
                object_stats.update(status='accepted', completion=completion_stats, added_points=len(added))
                accepted[source_id] = dict(mask=cleaned, indices=enriched, original=original, added=added)
                accepted[source_id]['completion'] = completion_stats
                tracking_union |= cleaned
                stats['accepted_objects'] += 1
                stats['added_points'] += len(added)
            # All effects are staged until packets and geometry have passed.
            # Existing Dataset cached dicts, label arrays and depth remain owned
            # by Dataset; this Camera receives independent replacement arrays.
            updated_boxes = []
            for box in boxes:
                source_id = int(box.get('id', -1))
                if source_id not in accepted:
                    updated_boxes.append(box)
                    stats['motionbev_fallback_objects'] += 1
                    continue
                item = accepted[source_id]
                new_box = dict(box)
                new_box.update(geometry.pack_instance_mask(item['mask'], uid))
                new_box.update(point_indices=item['indices'].copy(), point_count=len(item['indices']),
                    motionbev_point_indices=item['original'].copy(), sam2_added_point_indices=item['added'].copy(),
                    sam2_source_track_ids=(source_id,),
                    sam2_geometry_min=np.min(raw[item['indices'], :3], axis=0).copy())
                ground = item['completion'].get('ground', {})
                if ground.get('status') == 'estimated' and ground.get('coefficients_z_eq_ax_by_c') is not None:
                    new_box['sam2_ground_plane'] = np.asarray(ground['coefficients_z_eq_ax_by_c'], np.float64).copy()
                updated_boxes.append(new_box)
            updated_candidates = []
            for box in getattr(camera, 'dynamic_init_boxes3d', None) or []:
                original = _raw_indices(box, len(raw))
                matches = [source_id for source_id, item in accepted.items()
                           if np.intersect1d(original, item['original']).size]
                if not matches:
                    updated_candidates.append(box)
                    continue
                combined = np.zeros(shape, bool)
                for source_id in matches:
                    combined |= accepted[source_id]['mask']
                indices = np.unique(np.concatenate([original] +
                    [accepted[source_id]['indices'] for source_id in matches]))
                new_box = dict(box)
                new_box.update(geometry.pack_instance_mask(combined, uid))
                new_box.update(point_indices=indices.copy(), point_count=len(indices),
                    motionbev_point_indices=original.copy(), sam2_added_point_indices=np.setdiff1d(indices, original),
                    sam2_source_track_ids=tuple(matches), sam2_geometry_min=np.min(raw[indices, :3], axis=0).copy())
                if len(matches) == 1:
                    ground = accepted[matches[0]]['completion'].get('ground', {})
                    if ground.get('status') == 'estimated' and ground.get('coefficients_z_eq_ax_by_c') is not None:
                        new_box['sam2_ground_plane'] = np.asarray(ground['coefficients_z_eq_ax_by_c'], np.float64).copy()
                updated_candidates.append(new_box)
            enriched_labels = None
            if accepted:
                label_mask = getattr(camera, 'dynamic_lidar_mask', None)
                if label_mask is None:
                    label_mask = np.zeros(len(raw), bool)
                label_mask = _numpy(label_mask, bool)
                if label_mask.shape != (len(raw),):
                    raise ValueError('raw dynamic label mask shape mismatch')
                enriched_labels = label_mask.copy()
                for item in accepted.values():
                    enriched_labels[item['indices']] = True
            updated_tracking = None
            if tracking_union.any():
                import cv2
                radius = max(0, int(self.training.get('sam2_tracking_mask_dilate', 3)))
                conservative = tracking_union
                if radius:
                    conservative = cv2.dilate(tracking_union.astype(np.uint8),
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))).astype(bool)
                old_tracking = getattr(camera, 'dynamic_image_mask', None)
                if old_tracking is not None and _numpy(old_tracking).shape != shape:
                    raise ValueError('tracking dynamic mask image shape mismatch')
                updated_tracking = (conservative.copy() if old_tracking is None else
                                    _numpy(old_tracking, bool) | conservative)
            updated_depth = None
            if accepted:
                # Exact raw depth is retained. The static mapping copy loses
                # foreground supported by the depth-protected SAM silhouette.
                union = np.zeros(shape, bool)
                for item in accepted.values():
                    union |= item['mask']
                depth = getattr(camera, 'lidar_depth', None)
                if depth is not None:
                    depth = _numpy(depth).copy()
                    if depth.shape != shape:
                        raise ValueError('static LiDAR depth image shape mismatch')
                    depth[union] = 0
                    updated_depth = depth
                camera.dynamic_boxes3d = updated_boxes
                camera.dynamic_init_boxes3d = updated_candidates
                camera.dynamic_lidar_mask = enriched_labels
                if updated_depth is not None:
                    camera.lidar_depth = updated_depth
                for name in ('_dynamic_reconstruction_mask_cache', '_dynamic_reconstruction_object_mask_cache',
                             '_dynamic_training_mask_cache'):
                    camera.__dict__.pop(name, None)
            if updated_tracking is not None:
                camera.dynamic_image_mask = updated_tracking
            # Update reliability memory only after the Camera transaction commits.
            # Rejected masks never replace the last trustworthy silhouette.
            for source_id, item in accepted.items():
                coverage = stats['objects'][source_id]['mask_validation'].get('seed_coverage', 0.)
                if coverage < history_minimum_coverage:
                    stats['objects'][source_id]['quality_history_updated'] = False
                    continue
                history = mask_history(item['mask'], camera, item['original'],
                    quality=stats['objects'][source_id]['mask_validation'].get('quality'))
                if history is not None:
                    self._mask_history[source_id] = history
                    stats['objects'][source_id]['quality_history_updated'] = True
            stats.update(status=('ok' if accepted or stats['propagated_2d_objects'] else 'motionbev_fallback'),
                         reason='' if accepted or stats['propagated_2d_objects'] else 'no supported SAM instance')
            if stats['status'] == 'motionbev_fallback':
                self._warn(stats['reason'])
            else:
                self._last_warning = None
            return self._finish(camera, stats, started, raw_masks, accepted)
        except Exception as error:
            if self._worker is not None:
                self._packet_failure = str(error)
                self._failure_error_type = type(error).__name__
                self.close()
                self._closed = False
            return self._fallback(camera, stats, started, str(error), type(error).__name__)

    def _export(self, camera, stats, masks, accepted):
        results = self.config.get('Results', {})
        if not results.get('export_sam2_dynamic', False) or not results.get('save_dir'):
            return
        output = Path(results['save_dir']) / 'sam2_dynamic'
        output.mkdir(parents=True, exist_ok=True)
        with (output / 'frames.jsonl').open('a') as stream:
            stream.write(json.dumps(_json(stats), allow_nan=False) + '\n')
        interval = max(1, int(results.get('export_sam2_dynamic_interval', 5)))
        if int(camera.uid) % interval:
            return
        arrays = {}
        for source_id, mask in masks.items():
            prefix = 'source_' + str(source_id) + '_'
            arrays[prefix + 'raw_mask_bits'] = np.packbits(mask.reshape(-1))
            arrays[prefix + 'mask_shape'] = np.asarray(mask.shape, np.int32)
        for source_id, item in accepted.items():
            prefix = 'source_' + str(source_id) + '_'
            arrays[prefix + 'accepted_mask_bits'] = np.packbits(item['mask'].reshape(-1))
            arrays[prefix + 'motionbev_point_indices'] = item['original']
            arrays[prefix + 'enriched_point_indices'] = item['indices']
            arrays[prefix + 'added_point_indices'] = item['added']
        if arrays:
            directory = output / 'observations'
            directory.mkdir(exist_ok=True)
            np.savez_compressed(str(directory / ('%06d.npz' % int(camera.uid))), **arrays)


def observe_sam2_dynamic(frontend, camera):
    """Main-loop hook; the disabled path imports no worker or SAM geometry."""
    if not frontend.config.get('Training', {}).get('use_sam2_dynamic', False):
        return None
    session = getattr(frontend, '_sam2_dynamic_session', None)
    if session is None:
        session = SAM2FrontendSession(frontend.config, logger=getattr(frontend, '_sam2_logger', None))
        frontend._sam2_dynamic_session = session
    if bool(getattr(frontend, 'reset', False)) and session._last_uid is not None:
        session.reset()
    return session.observe(camera)


def close_sam2_dynamic(frontend):
    session = getattr(frontend, '_sam2_dynamic_session', None)
    if session is not None:
        session.close()
