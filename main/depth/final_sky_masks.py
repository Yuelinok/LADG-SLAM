"""Generate native-size semantic sky masks from a causal RGB stream."""

import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from main.dynamic.sam2_runtime import build_predictor
from main.dynamic.sam2_video_stream import SAM2VideoStream
from utils.logging_utils import Log


_SEGFORMER_MODEL = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
_SKY_ID = 1
_MAX_TEACHER_WIDTH = 768


def _source_frames(dataset, cameras):
    color_paths = getattr(dataset, "color_paths", None)
    if not color_paths:
        raise ValueError("Automatic sky masks require an offline dataset with RGB image paths")
    frames = []
    stems = set()
    for uid, camera in sorted(cameras.items()):
        if uid < 0 or uid >= len(color_paths):
            raise ValueError(f"No dataset RGB path for final sky frame {uid}")
        source = Path(color_paths[uid])
        if source.stem in stems:
            raise ValueError(f"Duplicate final sky mask filename for image {source}")
        stems.add(source.stem)
        shape = (int(camera.image_height), int(camera.image_width))
        frames.append((int(uid), source, shape))
    return frames


def _load_rgb(dataset, path, expected_shape):
    with Image.open(path) as image:
        rgb = np.array(image.convert("RGB"))
    if getattr(dataset, "distorted", False):
        import cv2

        rgb = cv2.remap(rgb, dataset.map1x, dataset.map1y, cv2.INTER_LINEAR)
    if rgb.shape[:2] != expected_shape:
        raise ValueError(f"RGB shape {rgb.shape[:2]} does not match camera {expected_shape}: {path}")
    return rgb


def _load_teacher(settings, device):
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    source = settings.get("segformer_model") or _SEGFORMER_MODEL
    if not isinstance(source, (str, Path)):
        raise ValueError("segformer_model must be a model ID or directory")
    local_only = settings.get("segformer_local_files_only", False)
    if not isinstance(local_only, bool):
        raise ValueError("segformer_local_files_only must be true or false")
    source = str(Path(source).expanduser())
    revision = "21b3847fae21ddee674abd31129307b6a1235bd9" if source == _SEGFORMER_MODEL else None
    processor = SegformerImageProcessor.from_pretrained(source, revision=revision, local_files_only=local_only)
    model = SegformerForSemanticSegmentation.from_pretrained(source, revision=revision, local_files_only=local_only)
    sky_class = next((int(index) for label, index in model.config.label2id.items()
                      if label.casefold() == "sky"), None)
    if sky_class is None:
        raise ValueError(f"SegFormer model {source} does not define a sky class")
    return processor, model.to(device).eval(), sky_class


def _semantic_sky(rgb, teacher, device):
    processor, model, sky_class = teacher
    pixels = processor(images=rgb, return_tensors="pt")["pixel_values"].to(device)
    height, width = pixels.shape[-2:]
    if width > _MAX_TEACHER_WIDTH:
        size = (max(1, round(height * _MAX_TEACHER_WIDTH / width)), _MAX_TEACHER_WIDTH)
        pixels = F.interpolate(pixels, size=size, mode="bilinear", align_corners=False)
    logits = model(pixels).logits
    labels = F.interpolate(logits, size=rgb.shape[:2], mode="bilinear", align_corners=False)
    return (labels.argmax(dim=1)[0] == sky_class).cpu().numpy()


def _start_stream(stream, rgb, uid, mask, timestamp):
    # Initialize the same bounded state as point prompting, using a dense
    # semantic prompt to preserve disconnected portions of the first sky mask.
    stream.shape = rgb.shape[:2]
    stream._initialize(rgb)
    stream.predictor.add_new_mask(stream.state, frame_idx=0, obj_id=_SKY_ID, mask=mask)
    outputs = list(stream.predictor.propagate_in_video(
        stream.state, start_frame_idx=0, max_frame_num_to_track=0))
    if len(outputs) != 1:
        raise RuntimeError(f"SAM2 returned {len(outputs)} outputs for the first sky frame {uid}")
    frame, ids, logits = outputs[0]
    if frame != 0 or list(ids) != [_SKY_ID] or tuple(logits.shape) != (1, 1, *mask.shape):
        raise RuntimeError(f"SAM2 returned an unexpected initial sky mask for frame {uid}")
    stream.objects[_SKY_ID] = dict(empty_frames=0, last_evidence=0, last_prompt=0)
    stream._trim(0)
    stream.last_uid, stream.last_timestamp = uid, timestamp
    return (logits[0, 0] > 0).cpu().numpy()


def _save_mask(directory, frame, mask, generated):
    uid, source, shape = frame
    if mask.shape != shape or mask.dtype != np.bool_:
        raise ValueError(f"Invalid segmentation mask for final frame {uid} ({source})")
    target = directory / (source.stem + ".png")
    partial = target.with_suffix(".partial")
    Image.fromarray(mask.astype(np.uint8) * 255).save(partial, format="PNG")
    partial.replace(target)
    generated[uid] = target
    return int(mask.sum())


class SkyMaskStream:
    """Use a semantic prompt when sky first appears, then propagate it with SAM2."""

    def __init__(self, config, settings, *, tag="OnlineSkyFreeSpace", max_missed_frames=sys.maxsize):
        training = config.get("Training", {})
        self.settings = settings
        self.tag = tag
        self.device = torch.device(training.get("sam2_device") or "cuda")
        self.sam2_config = {"Training": {
            "sam2_repo_path": training.get("sam2_repo_path", "submodules/sam2"),
            "sam2_checkpoint": training.get("sam2_checkpoint", "checkpoints/sam2.1_hiera_base_plus.pt"),
            "sam2_model_config": training.get("sam2_model_config", "sam2/configs/sam2.1/sam2.1_hiera_b+.yaml"),
            "sam2_window_frames": 8,
            "sam2_max_objects": 1,
            # The semantic prompt stays valid after a long interval without sky.
            "sam2_max_missed_frames": max_missed_frames,
        }}
        self.use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.close()

    def close(self):
        self._teacher = self._stream = None
        self._last_uid = self._last_timestamp = self._shape = None

    def process_camera(self, camera):
        height, width = int(camera.image_height), int(camera.image_width)
        rgb = camera.original_image
        if torch.is_tensor(rgb):
            rgb = rgb.detach().cpu().numpy()
        rgb = np.asarray(rgb)
        if rgb.shape == (3, height, width):
            rgb = rgb.transpose(1, 2, 0)
        if rgb.shape != (height, width, 3):
            raise ValueError(f"Invalid RGB shape for sky frame {camera.uid}: {rgb.shape}")
        if rgb.dtype != np.uint8:
            if not np.isfinite(rgb).all() or np.any((rgb < 0) | (rgb > 1)):
                raise ValueError("Floating sky camera RGB must be finite and in [0, 1]")
            rgb = np.rint(rgb * 255).astype(np.uint8)
        return self.process(np.ascontiguousarray(rgb), camera.uid, getattr(camera, "timestamp", camera.uid))

    def process_dataset_frame(self, dataset, uid, camera, timestamp):
        _, source, shape = _source_frames(dataset, {uid: camera})[0]
        return self.process(_load_rgb(dataset, source, shape), uid, timestamp)

    @torch.inference_mode()
    def process(self, rgb, uid, timestamp):
        uid, timestamp = int(uid), float(timestamp)
        if not math.isfinite(timestamp):
            raise ValueError(f"Sky frame {uid} requires a finite timestamp")
        if self._last_uid is not None and (uid <= self._last_uid or timestamp < self._last_timestamp):
            raise ValueError(f"Sky frame {uid} arrived out of order after {self._last_uid}")
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Sky segmentation expects an HxWx3 uint8 RGB image")
        shape = rgb.shape[:2]
        if self._shape is not None and shape != self._shape:
            raise ValueError(f"Sky camera shape changed from {self._shape} to {shape} at frame {uid}")
        mask = self._seed(rgb, uid, timestamp) if self._stream is None else self._propagate(rgb, uid, timestamp)
        if mask.shape != shape or mask.dtype != np.bool_:
            raise RuntimeError(f"Unexpected sky mask shape or dtype for frame {uid}")
        self._last_uid, self._last_timestamp, self._shape = uid, timestamp, shape
        return mask

    def _seed(self, rgb, uid, timestamp):
        # Constructing networks can consume RNG used by scan sampling in the
        # same frontend process. The segmentation owns its initialization.
        devices = [self.device] if self.device.type == "cuda" else []
        if self._teacher is None:
            try:
                with torch.random.fork_rng(devices=devices):
                    self._teacher = _load_teacher(self.settings, self.device)
            except Exception as exc:
                raise RuntimeError(f"Unable to load SegFormer for sky masking: {exc}") from exc
        prompt = _semantic_sky(rgb, self._teacher, self.device)
        if not prompt.any():
            return prompt
        self._teacher = None
        Log(f"Seeding SAM2 sky from frame {uid}", tag=self.tag)
        with torch.random.fork_rng(devices=devices):
            predictor = build_predictor(self.sam2_config, kind="video", device=str(self.device))
        stream = SAM2VideoStream(predictor, self.sam2_config)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            mask = _start_stream(stream, rgb, uid, prompt, timestamp)
        self._stream = stream
        return mask

    def _propagate(self, rgb, uid, timestamp):
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            packet = self._stream.process(rgb, uid, timestamp, {})
        result = packet["instances"].get(_SKY_ID)
        if result is None or packet["stats"]["future_frames_loaded"]:
            raise RuntimeError(f"SAM2 propagation lost the causal sky track at frame {uid}")
        return result["mask"]


@torch.inference_mode()
def generate_final_sky_masks(dataset, cameras, config, directory):
    """Prompt SAM2 on the first frame with semantic sky, then propagate causally."""
    frames = _source_frames(dataset, cameras)
    if not frames:
        return {}
    settings = config.get("Results", {}).get("final_sky_cleanup") or {}
    directory = Path(directory)
    tag = "FinalSkyCleanup"
    Log(f"Generating sky masks for {len(frames)} frames from a SegFormer prompt and SAM2", tag=tag)
    stream = SkyMaskStream(config, settings, tag=tag, max_missed_frames=len(frames))
    generated = {}
    sky_pixels = empty = 0
    try:
        for index, frame in enumerate(frames):
            uid, source, shape = frame
            mask = stream.process(_load_rgb(dataset, source, shape), uid, float(index))
            if index == 0:
                directory.mkdir(parents=True, exist_ok=True)
            count = _save_mask(directory, frame, mask, generated)
            sky_pixels += count
            empty += count == 0
    finally:
        stream.close()
    Log(f"Generated {len(generated)} sky masks with {sky_pixels} sky pixels and {empty} empty frames in {directory}",
        tag=tag)
    return generated
