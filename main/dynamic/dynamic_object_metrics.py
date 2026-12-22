"""Object completeness proxies from current observations, never GT silhouettes.

Coverage measures each object's visible contribution in joint depth order.
ROI image/depth errors describe the joint rendering on supported observations;
they are not instance ground truth, amodal completeness or tracking ID accuracy.
"""
import copy
import math

import numpy as np
import torch

from main.dynamic.dynamic_masks import reconstruction_dynamic_mask
from main.dynamic.dynamic_eval_observations import (cached_eval_boxes, cached_object_roi,
    cached_raw_depth, current_eval_observations)


def observed_object_roi(camera, boxes, config, *, use_cache=True):
    """Use measured SAM/LiDAR support, including render-only recovery returns."""
    if use_cache and boxes and all('_dynamic_eval_cached_object_id' in box for box in boxes):
        ids = sorted(set(int(box['_dynamic_eval_cached_object_id']) for box in boxes))
        if len(ids) == 1:
            return cached_object_roi(camera, ids[0])
        parts = [cached_object_roi(camera, obj_id) for obj_id in ids]
        masks = [mask for mask, _ in parts if mask is not None]
        return (np.logical_or.reduce(masks) if masks else None), dict(
            mask_source='current_sam2_or_raw_lidar_hull_proxy',
            mask_status='cached_union' if masks else 'unavailable',
            sam2_boxes=sum(info.get('sam2_boxes', 0) for _, info in parts))
    proxy = copy.copy(camera)
    proxy.dynamic_boxes3d = [dict(box) for box in boxes]
    for box in proxy.dynamic_boxes3d:
        box.pop("_observation_recovery_render_only", None)
    cfg = dict(config)
    cfg["Training"] = dict(config.get("Training", {}),
                           use_dynamic_reconstruction_mask=True,
                           use_sam2_dynamic=True)
    ids = sorted(set(int(box["id"]) for box in boxes))
    mask = reconstruction_dynamic_mask(proxy, cfg, object_ids=ids, include_candidates=False)
    stats = getattr(proxy, "_dynamic_reconstruction_mask_stats", {})
    if stats.get('used_legacy', False):
        mask = None
        stats = dict(stats, status='unavailable')
    return mask, dict(mask_source="current_sam2_or_raw_lidar_hull_proxy",
                      mask_status=stats.get("status", "unavailable"),
                      mask_reason=stats.get("fallback_reason", ""),
                      sam2_boxes=int(stats.get("sam2_boxes", 0)))


def observed_objects(camera):
    grouped = {}
    boxes = getattr(camera, 'dynamic_boxes3d', None) or []
    cache = current_eval_observations(camera)
    if not boxes or (cache is not None and cache.get('object_ids_resolved', False)):
        boxes = cached_eval_boxes(camera)
    for box in boxes:
        obj_id = int(box.get("id", -1))
        if obj_id >= 0:
            grouped.setdefault(obj_id, []).append(box)
    for obj_id in getattr(camera, "dynamic_obj_poses", None) or {}:
        grouped.setdefault(int(obj_id), [])
    return grouped


@torch.no_grad()
def render_object_contributions(renderer, camera, model, pipeline, background, object_ids):
    """One RGB-marker pass per three objects, with all scene occluders retained."""
    if not object_ids:
        return {}
    xyz = model._xyz
    ids = getattr(model, "dynamic_obj_ids", None)
    dynamic = getattr(model, "dygs", None)
    if not torch.is_tensor(ids) or not torch.is_tensor(dynamic) or len(xyz) == 0:
        return {}
    ids, dynamic = ids.to(xyz.device), dynamic.to(device=xyz.device, dtype=torch.bool)
    contributions = {}
    object_ids = sorted(set(map(int, object_ids)))
    for offset in range(0, len(object_ids), 3):
        group = object_ids[offset:offset + 3]
        markers = xyz.new_zeros((len(xyz), 3))
        for channel, obj_id in enumerate(group):
            markers[:, channel] = (dynamic & (ids == obj_id)).to(xyz.dtype)
        package = renderer(camera, model, pipeline, torch.zeros_like(background),
                           override_color=markers)
        if package is None:
            continue
        marker = package.get("render")
        if not torch.is_tensor(marker) or tuple(marker.shape) != (
                3, int(camera.image_height), int(camera.image_width)):
            continue
        for channel, obj_id in enumerate(group):
            contributions[obj_id] = marker[channel]
    return contributions


@torch.no_grad()
def dynamic_object_metrics(camera, model, config, package, target, contributions,
                           *, render_status="rendered"):
    """JSON-safe records, including missing model/pose and unsupported objects."""
    image = package["render"].detach().clamp(0., 1.)
    target = target.to(image)
    threshold = float(config.get("Results", {}).get("dynamic_eval_alpha_threshold", .5))
    if not math.isfinite(threshold) or not 0. < threshold <= 1.:
        raise ValueError("dynamic_eval_alpha_threshold must be finite and in (0,1]")
    groups = observed_objects(camera)
    ids, dynamic = getattr(model, "dynamic_obj_ids", None), getattr(model, "dygs", None)
    poses = getattr(camera, "dynamic_obj_poses", None) or {}
    pose_only_ids = set(getattr(camera, 'render_only_dynamic_obj_ids', ()))
    records = []
    for obj_id, boxes in sorted(groups.items()):
        mask, mask_info = observed_object_roi(camera, boxes, config) if boxes else (None, dict(
            mask_source="none", mask_status="no_current_observation", sam2_boxes=0))
        roi = torch.zeros(image.shape[-2:], device=image.device, dtype=torch.bool)
        if mask is not None and np.asarray(mask).shape == tuple(roi.shape):
            roi = torch.as_tensor(mask, device=image.device, dtype=torch.bool)
        count = int(roi.sum())
        row_count = 0
        if torch.is_tensor(ids) and torch.is_tensor(dynamic) and ids.numel() == dynamic.numel():
            row_count = int(((ids == obj_id) & dynamic.to(device=ids.device, dtype=torch.bool)).sum())
        source_ids = sorted(set(int(source) for box in boxes for source in
                            (box.get("source_track_ids", [box.get("track_id", obj_id)]) or [])
                            if source is not None and int(source) >= 0))
        record = dict(object_id=obj_id, frame_uid=int(camera.uid),
                      timestamp=float(getattr(camera, "timestamp", camera.uid)),
                      source_ids=source_ids, gaussians=row_count, pose_available=obj_id in poses,
                      pose_status=(["predicted"] if obj_id in pose_only_ids else sorted(set(
                          box.get("_dynamic_pose_quality", {}).get("status",
                              "predicted" if box.get("predicted", False) else "unspecified") for box in boxes))),
                      render_only=(obj_id in pose_only_ids or any(
                          box.get("_observation_recovery_render_only", False) for box in boxes)),
                      support_pixels=count, alpha_threshold=threshold,
                      is_ground_truth_silhouette=False, **mask_info)
        alpha = contributions.get(obj_id)
        alpha_valid = (torch.is_tensor(alpha) and tuple(alpha.shape) == tuple(roi.shape)
                       and bool(torch.isfinite(alpha).all()))
        if row_count == 0:
            status = "missing_model"
        elif obj_id not in poses:
            status = "missing_pose"
        elif not alpha_valid:
            status = "contribution_unavailable"
        else:
            status = "rendered"
        if count == 0:
            status = "no_observation_support"
        record["status"] = status
        record["scene_render_status"] = render_status
        # Missing models/poses remain explicit zero coverage samples when their
        # current observations support an ROI. They cannot disappear from means.
        if alpha_valid and row_count and obj_id in poses:
            alpha = alpha.to(image).clamp(0., 1.)
        else:
            alpha = image.new_zeros(roi.shape)
        covered = roi & (alpha >= threshold)
        record.update(covered_pixels=int(covered.sum()),
                      coverage_fraction=float(covered.sum()) / count if count else None,
                      mean_visible_alpha=float(alpha[roi].mean()) if count else None)
        rgb_valid = roi & torch.isfinite(target).all(0)
        record["rgb_valid_pixels"] = int(rgb_valid.sum())
        if bool(rgb_valid.any()):
            error = image[:, rgb_valid] - target[:, rgb_valid]
            mse = float(error.square().mean())
            record.update(joint_roi_rgb_mae=float(error.abs().mean()), joint_roi_rgb_mse=mse,
                          joint_roi_psnr=-10. * math.log10(max(mse, 1e-12)))
        raw_depth = getattr(camera, "lidar_depth_raw", None)
        rendered_depth = package.get("depth")
        record.update(raw_depth_pixels=0, covered_raw_depth_pixels=0)
        cached_depth = cached_raw_depth(camera, obj_id) if raw_depth is None else None
        if (raw_depth is not None or cached_depth is not None) and rendered_depth is not None:
            pred = torch.as_tensor(rendered_depth, device=image.device, dtype=image.dtype)
            if cached_depth is not None and pred.numel() == roi.numel():
                indices = torch.as_tensor(cached_depth[0], device=image.device, dtype=torch.long)
                raw = torch.as_tensor(cached_depth[1], device=image.device, dtype=image.dtype)
                valid = (indices >= 0) & (indices < roi.numel()) & torch.isfinite(raw) & (raw > .1)
                indices, raw = indices[valid], raw[valid]
                measured = roi.reshape(-1)[indices]
                values = pred.reshape(-1)[indices]
                depth_valid = measured & covered.reshape(-1)[indices] & torch.isfinite(values) & (values > .1)
                record.update(raw_depth_pixels=int(measured.sum()), covered_raw_depth_pixels=int(depth_valid.sum()))
                if bool(depth_valid.any()):
                    error = values[depth_valid] - raw[depth_valid]
                    record.update(joint_depth_mae_raw_m=float(error.abs().mean()),
                                  joint_depth_rmse_raw_m=float(error.square().mean().sqrt()))
            elif raw_depth is not None:
                raw = torch.as_tensor(raw_depth, device=image.device, dtype=image.dtype)
                if raw.numel() == roi.numel() and pred.numel() == roi.numel():
                    raw, pred = raw.reshape_as(roi), pred.reshape_as(roi)
                    measured = roi & torch.isfinite(raw) & (raw > .1)
                    depth_valid = measured & covered & torch.isfinite(pred) & (pred > .1)
                    record.update(raw_depth_pixels=int(measured.sum()),
                                  covered_raw_depth_pixels=int(depth_valid.sum()))
                    if bool(depth_valid.any()):
                        error = pred[depth_valid] - raw[depth_valid]
                        record.update(joint_depth_mae_raw_m=float(error.abs().mean()),
                                      joint_depth_rmse_raw_m=float(error.square().mean().sqrt()))
        records.append(record)
    return records


class DynamicMetricSummary:
    """Streaming frame/object means, weighted coverage and observed continuity."""
    def __init__(self):
        self.objects = {}

    def add(self, records, evaluation_position):
        for record in records:
            key = str(record["object_id"])
            item = self.objects.setdefault(key, dict(observed_samples=0, supported_samples=0,
                support_pixels=0, covered_pixels=0, coverage_sum=0., visible_samples=0,
                missing_model_samples=0, missing_pose_samples=0, unsupported_samples=0,
                observation_segments=0, visible_segments=0, source_id_changes=0,
                status_counts={},
                roi_rgb_mse_sum=0., roi_rgb_samples=0, _last_position=None,
                _last_visible_position=None, _last_sources=None, first_uid=record["frame_uid"],
                last_uid=record["frame_uid"]))
            if item["_last_position"] != evaluation_position - 1:
                item["observation_segments"] += 1
            sources = record["source_ids"]
            if item["_last_sources"] is not None and sources != item["_last_sources"]:
                item["source_id_changes"] += 1
            item.update(_last_sources=sources, _last_position=evaluation_position,
                        last_uid=record["frame_uid"])
            item["observed_samples"] += 1
            item["status_counts"][record["status"]] = item["status_counts"].get(record["status"], 0) + 1
            item["support_pixels"] += record["support_pixels"]
            item["covered_pixels"] += record["covered_pixels"]
            if record["coverage_fraction"] is not None:
                item["supported_samples"] += 1
                item["coverage_sum"] += record["coverage_fraction"]
            else:
                item["unsupported_samples"] += 1
            if not record["gaussians"]:
                item["missing_model_samples"] += 1
            if not record["pose_available"]:
                item["missing_pose_samples"] += 1
            if record["covered_pixels"]:
                item["visible_samples"] += 1
                if item["_last_visible_position"] != evaluation_position - 1:
                    item["visible_segments"] += 1
                item["_last_visible_position"] = evaluation_position
            if "joint_roi_rgb_mse" in record:
                item["roi_rgb_samples"] += 1
                item["roi_rgb_mse_sum"] += record["joint_roi_rgb_mse"]

    def result(self):
        objects = {}
        for key, value in self.objects.items():
            item = {name: number for name, number in value.items()
                    if not name.startswith("_") and name not in ("coverage_sum", "roi_rgb_mse_sum")}
            item["mean_sample_coverage_fraction"] = (value["coverage_sum"] / value["supported_samples"]
                                                     if value["supported_samples"] else None)
            item["pixel_weighted_coverage_fraction"] = (value["covered_pixels"] / value["support_pixels"]
                                                        if value["support_pixels"] else None)
            item["mean_sample_joint_roi_rgb_mse"] = (value["roi_rgb_mse_sum"] / value["roi_rgb_samples"]
                                                      if value["roi_rgb_samples"] else None)
            objects[key] = item
        pixels = sum(value["support_pixels"] for value in self.objects.values())
        covered = sum(value["covered_pixels"] for value in self.objects.values())
        samples = sum(value["supported_samples"] for value in self.objects.values())
        return dict(schema_version=1, is_ground_truth_silhouette=False,
                    observation_scope="current raw-LiDAR-supported SAM/hull proxy",
                    continuity_scope="observed evaluation samples; source changes are not ID switches",
                    aggregation_scope="sample mean across supported object-frame ROIs; pixel mean weights their support pixels",
                    support_pixels=pixels, covered_pixels=covered, supported_object_samples=samples,
                    mean_sample_coverage_fraction=(sum(value["coverage_sum"] for value in self.objects.values())
                                                   / samples if samples else None),
                    pixel_weighted_coverage_fraction=covered / pixels if pixels else None,
                    objects=objects)
