"""Causal, bounded in-memory frame adapter around the official SAM2 predictor."""
from collections import OrderedDict
import importlib
import math

import numpy as np


class _FrameStore:
    """Absolute frame indices with bounded storage; never loads future frames."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.frames = OrderedDict()
        self.count = 0

    def append(self, tensor):
        index = self.count
        self.count += 1
        self.frames[index] = tensor
        while len(self.frames) > self.capacity:
            self.frames.popitem(last=False)
        return index

    def __getitem__(self, index):
        if index not in self.frames:
            raise IndexError("SAM2 requested an evicted or future RGB frame: %r" % index)
        return self.frames[index]

    def __len__(self):
        return self.count


class SAM2VideoStream:
    def __init__(self, predictor, config=None):
        self.predictor = predictor
        self.training = (config or {}).get("Training", config or {})
        self.window = max(2, min(16, int(self.training.get("sam2_window_frames", 8))))
        self.max_objects = max(1, min(8, int(self.training.get("sam2_max_objects", 8))))
        self.max_missed = max(0, int(self.training.get("sam2_max_missed_frames", 10)))
        self.refresh_interval = max(1, int(self.training.get("sam2_refresh_interval", 5)))
        self.min_positive = max(1, int(self.training.get("sam2_min_prompt_points", 3)))
        self.max_prompt_points = max(self.min_positive, min(128, int(
            self.training.get("sam2_max_prompt_points", 64))))
        self.reset()

    def reset(self):
        self.state = None
        self.frames = None
        self.objects = {}
        self.last_uid = self.last_timestamp = self.shape = None
        self._last_packet = None
        self._refined_uid = None

    def _frame_tensor(self, rgb):
        import torch
        from PIL import Image
        size = int(self.predictor.image_size)
        resized = np.asarray(Image.fromarray(rgb).resize((size, size))).copy()
        image = torch.from_numpy(resized).permute(2, 0, 1).float().div_(255.)
        mean = image.new_tensor([.485, .456, .406])[:, None, None]
        std = image.new_tensor([.229, .224, .225])[:, None, None]
        return image.sub_(mean).div_(std)

    def _initialize(self, rgb):
        self.frames = _FrameStore(self.window)
        self.frames.append(self._frame_tensor(rgb))
        # Only the frame source is adapted. Official init_state, backbone,
        # memory encoder, prompts, propagation, and decoder remain unchanged.
        module = importlib.import_module(type(self.predictor).__module__)
        original_loader = module.load_video_frames

        def current_frame_loader(video_path, image_size, **kwargs):
            if video_path is not self.frames or image_size != self.predictor.image_size:
                raise ValueError("Unexpected SAM2 in-memory loader request")
            return self.frames, rgb.shape[0], rgb.shape[1]

        module.load_video_frames = current_frame_loader
        try:
            self.state = self.predictor.init_state(
                self.frames, offload_video_to_cpu=True,
                offload_state_to_cpu=True, async_loading_frames=False)
        finally:
            module.load_video_frames = original_loader

    def _prompt(self, item, height, width):
        points = np.asarray(item.get("points", []), dtype=np.float32).reshape(-1, 2)
        labels = np.asarray(item.get("labels", []), dtype=np.int32).reshape(-1)
        if len(points) != len(labels):
            raise ValueError("SAM2 prompt point/label counts differ")
        valid = (np.isfinite(points).all(1) & np.isin(labels, [0, 1]) &
                 (points[:, 0] >= 0) & (points[:, 0] < width) &
                 (points[:, 1] >= 0) & (points[:, 1] < height))
        points, labels = points[valid], labels[valid]
        # Keep positive points first when limiting a large caller prompt.
        order = np.r_[np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)]
        order = order[:self.max_prompt_points]
        return points[order], labels[order]

    def _trim(self, index):
        noncond_limit = min(7, self.window - 1)
        for obj_idx, outputs in self.state["output_dict_per_obj"].items():
            for key, limit in (("cond_frame_outputs", 2),
                               ("non_cond_frame_outputs", noncond_limit)):
                values = outputs[key]
                for frame in sorted(values)[:-limit]:
                    del values[frame]
            cond = set(outputs["cond_frame_outputs"])
            retained = cond | set(outputs["non_cond_frame_outputs"])
            for name in ("point_inputs_per_obj", "mask_inputs_per_obj"):
                values = self.state[name][obj_idx]
                for frame in list(values):
                    if frame not in cond:
                        del values[frame]
            tracked = self.state["frames_tracked_per_obj"][obj_idx]
            for frame in list(tracked):
                if frame not in retained:
                    del tracked[frame]
            for values in self.state["temp_output_dict_per_obj"][obj_idx].values():
                values.clear()
        for frame in list(self.state["cached_features"]):
            if frame != index:
                del self.state["cached_features"][frame]

    def _drop(self, source_id):
        self.predictor.remove_object(self.state, source_id, strict=False, need_output=False)
        self.objects.pop(source_id, None)

    def _stats(self):
        outputs = self.state["output_dict_per_obj"] if self.state is not None else {}
        return {
            "status": "ok", "online_streaming": True,
            "future_frames_loaded": False, "active_objects": len(self.objects),
            "active_source_ids": sorted(self.objects),
            "resident_rgb_frames": len(self.frames.frames) if self.frames else 0,
            "resident_conditioning_outputs": sum(len(x["cond_frame_outputs"]) for x in outputs.values()),
            "resident_nonconditioning_outputs": sum(len(x["non_cond_frame_outputs"]) for x in outputs.values()),
            "frame_index": self.frames.count - 1 if self.frames else None,
        }

    def process(self, rgb, uid, timestamp, prompts):
        import torch
        uid, timestamp = int(uid), float(timestamp)
        if not math.isfinite(timestamp):
            raise ValueError("SAM2 timestamp must be finite")
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("SAM2 expects an HxWx3 uint8 RGB image")
        height, width = rgb.shape[:2]
        reason = None
        if self.last_uid is not None and (uid <= self.last_uid or timestamp < self.last_timestamp):
            reason = "time_or_uid_discontinuity"
        elif self.shape is not None and self.shape != (height, width):
            reason = "image_shape_changed"
        if reason:
            self.reset()
        self.shape = (height, width)
        cleaned = {int(source_id): (*self._prompt(item, height, width),
                                   bool(item.get("refresh", False)))
                   for source_id, item in prompts.items()}
        strong = {source_id for source_id, (_, labels, _) in cleaned.items()
                  if int((labels == 1).sum()) >= self.min_positive}
        result = {"uid": uid, "timestamp": timestamp, "shape": [height, width], "instances": {}}
        prompted = set()
        dropped = []
        with torch.inference_mode():
            if self.state is None:
                if any(cleaned[source_id][2] for source_id in strong):
                    self._initialize(rgb)
            else:
                self.frames.append(self._frame_tensor(rgb))
                self.state["num_frames"] = len(self.frames)
            if self.state is not None:
                index = self.frames.count - 1
                for source_id, meta in list(self.objects.items()):
                    if source_id in strong:
                        meta["last_evidence"] = index
                    if index - meta["last_evidence"] > self.max_missed:
                        self._drop(source_id)
                        dropped.append(source_id)
                for source_id in sorted(strong):
                    points, labels, refresh = cleaned[source_id]
                    new = source_id not in self.objects
                    if new and not refresh:
                        continue
                    if new and len(self.objects) >= self.max_objects:
                        continue
                    if not new and not (refresh and index - self.objects[source_id]["last_prompt"] >= self.refresh_interval):
                        continue
                    self.predictor.add_new_points_or_box(
                        self.state, frame_idx=index, obj_id=source_id,
                        points=points, labels=labels, clear_old_points=True)
                    self.objects.setdefault(source_id, {"empty_frames": 0})
                    self.objects[source_id].update(last_evidence=index, last_prompt=index)
                    prompted.add(source_id)
                if self.objects:
                    for output_index, ids, logits in self.predictor.propagate_in_video(
                            self.state, start_frame_idx=index, max_frame_num_to_track=0):
                        if output_index != index:
                            raise RuntimeError("SAM2 emitted a stale or future frame")
                        masks = (logits[:, 0] > 0).detach().cpu().numpy()
                        for source_id, mask in zip(ids, masks):
                            source_id = int(source_id)
                            meta = self.objects[source_id]
                            meta["empty_frames"] = 0 if mask.any() else meta["empty_frames"] + 1
                            if meta["empty_frames"] > self.max_missed:
                                dropped.append(source_id)
                                continue
                            # Object presence is not a calibrated mask IoU.
                            result["instances"][source_id] = {
                                "mask": np.asarray(mask, dtype=bool), "score": None,
                                "prompted": source_id in prompted,
                            }
                    for source_id in dropped:
                        if source_id in self.objects:
                            self._drop(source_id)
                    self._trim(index)
                if not self.objects:
                    self.state, self.frames = None, None
        self.last_uid, self.last_timestamp = uid, timestamp
        result["stats"] = self._stats()
        result["stats"].update(reset_reason=reason, prompted_ids=sorted(prompted),
                               dropped_ids=dropped, rejected_new_ids=sorted(strong - set(self.objects) - set(dropped)))
        self._last_packet = result
        self._refined_uid = None
        return result

    def refine_current(self, uid, timestamp, prompts):
        """Reinitialize selected visual memories once on the last arrived frame.

        This never appends RGB or advances evidence/expiration counters. Removing
        only the requested source prevents a failed visual identity from acting
        as the decoder's same-frame mask prior. Source IDs remain authoritative.
        """
        import torch
        if not self.training.get("sam2_dynamic_refine_on_geometry_failure", False):
            raise ValueError("SAM2 geometry-failure refinement is disabled")
        uid, timestamp = int(uid), float(timestamp)
        if (self._last_packet is None or self.state is None or self.frames is None or
                uid != self.last_uid or not math.isfinite(timestamp) or timestamp != self.last_timestamp):
            raise ValueError("SAM2 refinement requires the current successfully processed frame")
        if self._refined_uid == uid:
            raise ValueError("SAM2 permits only one refinement batch per frame")
        height, width = self.shape
        index = self.frames.count - 1
        cleaned = {int(source_id): self._prompt(item, height, width)
                   for source_id, item in prompts.items()}
        if not cleaned or not set(cleaned).issubset(self.objects):
            raise ValueError("SAM2 refinement requires existing source IDs")
        for source_id, (points, labels) in cleaned.items():
            if int((labels == 1).sum()) < self.min_positive:
                raise ValueError("SAM2 refinement requires strong current positive prompts")
            if self.objects[source_id]["last_prompt"] == index:
                raise ValueError("SAM2 source was already prompted on this frame")
        # Validation above is atomic: invalid requests cannot remove an object.
        self._refined_uid = uid
        original = self._last_packet
        instances = {source_id: dict(item) for source_id, item in original["instances"].items()}
        with torch.inference_mode():
            for source_id in sorted(cleaned):
                meta = dict(self.objects[source_id])
                self.predictor.remove_object(self.state, source_id, strict=True, need_output=False)
                points, labels = cleaned[source_id]
                self.predictor.add_new_points_or_box(
                    self.state, frame_idx=index, obj_id=source_id,
                    points=points, labels=labels, clear_old_points=True)
                # Current-frame evidence was already counted by process().
                meta["last_prompt"] = index
                self.objects[source_id] = meta
            found = set()
            for output_index, ids, logits in self.predictor.propagate_in_video(
                    self.state, start_frame_idx=index, max_frame_num_to_track=0):
                if output_index != index:
                    raise RuntimeError("SAM2 refinement emitted a stale or future frame")
                masks = (logits[:, 0] > 0).detach().cpu().numpy()
                for source_id, mask in zip(ids, masks):
                    source_id = int(source_id)
                    if source_id in cleaned:
                        instances[source_id] = dict(mask=np.asarray(mask, dtype=bool),
                                                    score=None, prompted=True)
                        found.add(source_id)
            if found != set(cleaned):
                raise RuntimeError("SAM2 refinement lost a requested source ID")
            self._trim(index)
        result = dict(uid=uid, timestamp=timestamp, shape=list(self.shape), instances=instances)
        stats = dict(original["stats"])
        stats.update(self._stats())
        stats.update(same_frame_refinement=True, refined_source_ids=sorted(cleaned),
                     prompted_ids=sorted(set(stats.get("prompted_ids", [])) | set(cleaned)))
        result["stats"] = stats
        self._last_packet = result
        return result
