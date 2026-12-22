"""Causal bounded SAM2 streams for an established physical object."""

import contextlib
import logging
import os

import cv2
import numpy as np
import torch

from main.dynamic.sam2_runtime import build_predictor
from main.dynamic.sam2_video_stream import SAM2VideoStream


def _roi(shape, center, width, height):
    width = min(shape[1], int(width))
    height = min(shape[0], int(height))
    x = int(np.clip(center[0] - width / 2, 0, shape[1] - width))
    y = int(np.clip(center[1] - height / 2, 0, shape[0] - height))
    return (x, y, x + width, y + height)


def _step_view(stream, rgb, roi, seed, previous):
    x, y, xx, yy = roi
    view = rgb[y:yy, x:xx]
    if stream.state is None:
        if seed is None:
            return None
        stream._initialize(view)
        stream.predictor.add_new_mask(stream.state, 0, 1, seed[y:yy, x:xx])
        idx = 0
    else:
        idx = len(stream.frames)
        stream.frames.append(stream._frame_tensor(view))
        stream.state["num_frames"] = len(stream.frames)
    label = None
    with open(os.devnull, "w") as dev, contextlib.redirect_stderr(dev):
        for frame, ids, logits in stream.predictor.propagate_in_video(
            stream.state, start_frame_idx=idx, max_frame_num_to_track=0
        ):
            if frame == idx and list(ids) == [1]:
                label = (logits[0, 0] > 0).cpu().numpy().astype(np.uint8)
    stream._trim(idx)
    if label is None:
        return None
    n, labels, stats, centers = cv2.connectedComponentsWithStats(label, 8)
    chosen = None
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        pos = centers[i] + [x, y]
        delta = np.linalg.norm(pos - previous)
        if area < 12 or delta > 20:
            continue
        score = delta - 0.002 * min(area, 150)
        if chosen is None or score < chosen[0]:
            chosen = (score, i)
    if chosen is None:
        return None
    out = np.zeros(rgb.shape[:2], bool)
    out[y:yy, x:xx] = labels == chosen[1]
    return out


def instance_mask(owner, oid, uid, rgb, gray, measured, old):
    if getattr(owner, "_continuation_sam_unavailable", False):
        return None, False
    try:
        return _instance_mask(owner, oid, uid, rgb, gray, measured, old)
    except (ImportError, OSError, torch.cuda.OutOfMemoryError) as error:
        logging.getLogger(__name__).warning(
            "SAM2 instance continuation unavailable; using image matching and current LiDAR: %s", error
        )
        owner._continuation_streams = {}
        owner._continuation_sam = None
        owner._continuation_sam_unavailable = True
        return None, False


def _instance_mask(owner, oid, uid, rgb, gray, measured, old):
    streams = getattr(owner, "_continuation_streams", {})
    owner._continuation_streams = streams
    for obj, st in list(streams.items()):
        if uid - st["uid"] > 2:
            streams.pop(obj, None)
    st = streams.get(oid)
    if st is not None and uid <= st["uid"]:
        return None, True
    if st is None:
        if measured is None or old is None or len(streams) >= 2:
            return None, False
        x, y, w, h = cv2.boundingRect(measured.astype(np.uint8))
        if not 10 <= w <= 100 or not 7 <= h <= 95:
            return None, False
        model = getattr(owner, "_continuation_sam", None)
        if model is None:
            model = build_predictor(owner.config)
            owner._continuation_sam = model
        center = np.array([x + w * 0.5, y + h * 0.5])
        lookahead = np.clip(old["image_velocity"] * 0.8, -90.0, 90.0)
        rois = [
            _roi(gray.shape, center + lookahead, max(420, 7 * w), max(170, 4.5 * h)),
            _roi(gray.shape, center + lookahead, max(320, 5.5 * w), max(125, 3.0 * h)),
        ]
        st = dict(
            streams=[SAM2VideoStream(model, owner.config) for _ in rois],
            rois=rois,
            uid=uid - 1,
            failures=0,
            rect=np.array([x, y, w, h]),
            center=center,
            previous=gray.copy(),
        )
        streams[oid] = st
    x, y, w, h = st["rect"]
    left = max(0, x - 3)
    top = max(0, y - 3)
    right = min(gray.shape[1], x + w + 3)
    bottom = min(gray.shape[0], y + h + 3)
    patch = st["previous"][top:bottom, left:right]
    dx = max(14, int(w * 0.30))
    dy = max(10, int(h * 0.20))
    x0 = max(0, left - dx)
    y0 = max(0, top - dy)
    search = gray[
        y0 : min(gray.shape[0], bottom + dy), x0 : min(gray.shape[1], right + dx)
    ]
    _, corr, _, loc = cv2.minMaxLoc(
        cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
    )
    prior = st["center"] + np.array([x0 + loc[0] - left, y0 + loc[1] - top])
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        a, b = (
            _step_view(stream, rgb, roi, measured, prior)
            for stream, roi in zip(st["streams"], st["rois"])
        )
    st["uid"] = uid
    if a is not None and b is not None:
        agreement = np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b))
        ys, xs = np.where(b)
        center = np.array([xs.mean(), ys.mean()])
        rect = np.array(cv2.boundingRect(b.astype(np.uint8)))
        mismatch = np.linalg.norm(prior - center)
        if (
            agreement >= 0.56
            and corr >= 0.55
            and mismatch <= max(3.0, min(8.0, min(rect[2:]) * 0.2))
            and min(rect[2:]) >= 6
            and len(ys) >= 25
        ):
            st.update(failures=0, rect=rect, center=center, previous=gray.copy())
            return (b, rect, float(corr), float(agreement)), True
    st["failures"] += 1
    if st["failures"] >= 3:
        streams.pop(oid, None)
    return None, True
