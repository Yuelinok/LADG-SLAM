"""Causal RGB instance tracking with current scan depth for render-only poses."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from main.dynamic.dynamic_observation_recovery import MARKER, _numpy, _visible_scan
from main.dynamic.sam2_geometry import unpack_instance_mask


def _bbox(mask):
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    return np.array([x, y, w, h], dtype=np.int32)


def _crop(image, rect):
    x, y, w, h = rect
    return image[y : y + h, x : x + w]


def _center(rect):
    return rect[:2] + (rect[2:] - 1) / 2


def _iou(left, right):
    overlap = np.prod(
        np.maximum(
            0,
            np.minimum(left[:2] + left[2:], right[:2] + right[2:])
            - np.maximum(left[:2], right[:2]),
        )
    )
    return overlap / max(1.0, np.prod(left[2:]) + np.prod(right[2:]) - overlap)


def _appearance(image):
    return cv2.resize(image, (24, 16), interpolation=cv2.INTER_AREA).astype(np.float32)


def _corr(a, b):
    a = a - np.mean(a)
    b = b - np.mean(b)
    return float(np.sum(a * b) / max(1.0, np.linalg.norm(a) * np.linalg.norm(b)))


def _match(gray, state, dt):
    old = state["rect"]
    prediction = _center(old) + state["image_velocity"] * dt
    rx, ry = np.minimum([80, 45], np.maximum([14, 9], old[2:] * 0.45)).astype(int)
    best = None
    # A size change must earn a higher appearance score at this frame.
    for factor in (1.0, 0.94, 1.06):
        w, h = np.maximum([7, 5], np.rint(old[2:] * factor)).astype(int)
        x, y = np.rint(prediction - [w / 2, h / 2]).astype(int)
        left, top = max(0, x - rx), max(0, y - ry)
        right, bottom = min(gray.shape[1], x + w + rx), min(gray.shape[0], y + h + ry)
        if right - left < w or bottom - top < h:
            continue
        template = cv2.resize(state["patch"], (w, h))
        if template.std() < 5.0:
            continue
        response = cv2.matchTemplate(
            gray[top:bottom, left:right], template, cv2.TM_CCOEFF_NORMED
        )
        _, score, _, pos = cv2.minMaxLoc(response)
        box = np.array([left + pos[0], top + pos[1], w, h], dtype=int)
        anchor_score = _corr(_appearance(_crop(gray, box)), state["anchor_appearance"])
        if score < 0.64 or anchor_score < 0.48:
            continue
        value = score + 0.18 * anchor_score - 0.012 * abs(factor - 1.0) / 0.06
        if best is None or value > best[0]:
            best = (value, box, score, anchor_score)
    return best


def _surface(scan, rect, mask, depth, reserved):
    if scan is None or not np.isfinite(depth) or depth <= 0.1:
        return None
    raw, xyz, pix, visible = scan
    x, y, w, h = rect
    if min(w, h) < 4:
        return None
    uv = pix[visible]
    keep = (
        (uv[:, 0] >= x)
        & (uv[:, 0] < x + w)
        & (uv[:, 1] >= y)
        & (uv[:, 1] < y + 0.85 * h)
        & ~reserved[uv[:, 1], uv[:, 0]]
    )
    ids = visible[keep]
    if len(ids) < 3:
        return None
    uv = pix[ids] - [x, y]
    ids = ids[mask[uv[:, 1], uv[:, 0]]]
    ids = ids[np.abs(xyz[ids, 2] - depth) < max(3.0, 0.065 * depth)]
    if len(ids) < 3:
        return None
    ordered = ids[np.argsort(xyz[ids, 2])]
    groups = np.split(ordered, np.nonzero(np.diff(xyz[ordered, 2]) > 0.85)[0] + 1)
    groups = [
        rows
        for rows in groups
        if len(np.unique(pix[rows], axis=0)) >= 3
        and np.ptp(pix[rows, 0]) >= max(2.0, 0.12 * w)
    ]
    if not groups:
        return None
    rows = max(
        groups,
        key=lambda g: (min(15, len(g)) - 0.7 * abs(np.median(xyz[g, 2]) - depth)),
    )
    return rows, float(np.median(xyz[rows, 2]))


def _initialize(gray, camera, pose, mask, scan, uid, when, old=None):
    rect = _bbox(mask)
    if rect[2] < 8 or rect[3] < 5:
        return None
    rotation, center = map(_numpy, pose)
    cam_center = _numpy(camera.R) @ center + _numpy(camera.T)
    if cam_center[2] <= 0.1:
        return None
    depth = cam_center[2]
    patch = _crop(gray, rect).copy()
    local = _crop(mask, rect).copy()
    surface = _surface(scan, rect, local, depth, np.zeros_like(mask))
    if surface is None:
        return None
    uv = cam_center[:2] / depth * [camera.fx, camera.fy] + [camera.cx, camera.cy]
    velocity = np.zeros(2)
    z_velocity = 0.0
    if old is not None and 0 < when - old["time"] < 0.35:
        dt = when - old["time"]
        velocity = (
            0.5 * old["image_velocity"]
            + 0.5 * (_center(rect) - _center(old["rect"])) / dt
        )
        depth_dt = when - old["depth_time"]
        if 0 < depth_dt <= 1.5:
            z_velocity = 0.5 * old["depth_velocity"] + 0.5 * (surface[1] - old["depth"]) / depth_dt
        size_history = old["size_history"][-39:]
    else:
        size_history = []
    dimensions = np.r_[rect[2:], np.sqrt(local.sum())]
    size_history = size_history + [dimensions * surface[1]]
    return dict(
        size_history=size_history,
        last_range_time=when,
        uid=uid,
        time=when,
        rect=rect,
        mask=local,
        patch=patch,
        anchor_appearance=_appearance(patch),
        image_velocity=velocity,
        depth=surface[1],
        depth_velocity=z_velocity,
        depth_time=when,
        uv_offset=(uv - _center(rect)) * depth / [camera.fx, camera.fy],
        z_offset=depth - surface[1],
        rotation=rotation.copy(),
        world_center=center.copy(),
        last_3d_time=when,
    )


def track_current(owner, camera):
    """Update render tracks and return the projected scan for this observation's surface history."""
    uid = int(camera.uid)
    when = getattr(camera, "timestamp", None)
    if when is None or not np.isfinite(when) or getattr(camera, "original_image", None) is None:
        return
    when = float(when)
    poses = getattr(camera, "dynamic_obj_poses", None)
    if poses is None:
        return
    # A new map may reuse numeric object IDs. A reset must also retire its
    # image instances, including the stopped SAM2 memory for the previous map.
    version = int(getattr(getattr(owner, "gaussians", None), "loop_map_version", 0))
    if (
        getattr(owner, "_continuation_registry", None) is not owner.dynamic_objects
        or getattr(owner, "_continuation_map_version", None) != version
    ):
        owner._continuation_tracks = {}
        owner._continuation_streams = {}
        owner._continuation_uid = -1
        owner._continuation_registry = owner.dynamic_objects
        owner._continuation_map_version = version
    if uid == getattr(owner, "_continuation_uid", -1):
        return
    states = getattr(owner, "_continuation_tracks", {})
    if uid < getattr(owner, "_continuation_uid", -1):
        return
    owner._continuation_uid, owner._continuation_tracks = uid, states
    boxes = getattr(camera, "dynamic_boxes3d", None)
    if boxes is None:
        boxes = camera.dynamic_boxes3d = []
    active = {int(b["id"]): b for b in boxes if int(b.get("id", -1)) in poses}
    mask_boxes = []
    shape = (int(camera.image_height), int(camera.image_width))
    for b in list(boxes) + list(getattr(camera, "dynamic_init_boxes3d", ()) or ()):
        if b.get("predicted", False) or b.get(MARKER, False):
            continue
        mask = unpack_instance_mask(b, shape=shape, uid=uid)
        if mask is not None:
            mask_boxes.append((b, mask, _bbox(mask)))
    masks_for_id = {
        int(b["id"]): mask for b, mask, _ in mask_boxes if active.get(int(b.get("id", -1))) is b
    }
    if not states and not masks_for_id:
        return
    rgb = _numpy(camera.original_image)
    if rgb.ndim != 3:
        return
    if rgb.shape[0] == 3:
        rgb = rgb.transpose(1, 2, 0)
    if rgb.dtype != np.uint8:
        rgb = np.uint8(np.clip(rgb, 0, 1) * 255.0)
    gray = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
    scan = _visible_scan(camera)
    report = []
    for oid in sorted(set(states) | set(masks_for_id)):
        if oid not in owner.dynamic_objects:
            states.pop(oid, None)
            getattr(owner, "_continuation_streams", {}).pop(oid, None)
            continue
        state = states.get(oid)
        segment = None
        segmented = False
        if owner.config["Training"].get("dynamic_continuation_sam2", False):
            from main.dynamic.dynamic_instance_continuation import instance_mask

            segment, segmented = instance_mask(
                owner, oid, uid, rgb, gray, masks_for_id.get(oid), state
            )
        if oid in masks_for_id:
            if (
                state is not None
                or int(owner.dynamic_objects.get(oid, {}).get("hits", 0)) >= 2
            ):
                seeded = _initialize(
                    gray, camera, poses[oid], masks_for_id[oid], scan, uid, when, state
                )
                if seeded is not None:
                    states[oid] = seeded
                    report.append(
                        dict(id=oid, mode="measured", bbox=seeded["rect"].tolist())
                    )
                    continue
        if state is None:
            continue
        dt = when - state["time"]
        if not 0 < dt <= 0.3 or uid - state["uid"] > 2:
            states.pop(oid, None)
            continue
        if segment is not None:
            silhouette, rect, ncc, anchor_score = segment
        else:
            if segmented:
                continue
            match = _match(gray, state, dt)
            if match is None:
                continue
            _, rect, ncc, anchor_score = match
        independent = [
            (b, m, r)
            for b, m, r in mask_boxes
            if int(b.get("id", -1)) not in active and _iou(rect, r) > 0.4
        ]
        occupied = np.zeros(shape, bool)
        for other, m in masks_for_id.items():
            if other != oid:
                occupied |= m
        if _crop(occupied, rect).mean() > 0.35:
            states.pop(oid, None)
            continue
        mask = cv2.resize(
            state["mask"].astype(np.uint8),
            tuple(rect[2:]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        if segment is not None:
            mask = _crop(silhouette, rect).copy()
        elif independent:
            _, candidate, rect = max(independent, key=lambda t: _iou(rect, t[2]))
            mask = _crop(candidate, rect).copy()
        uv = _center(rect)
        current = dict(
            id=oid,
            mode="image_only",
            bbox=rect.tolist(),
            match=float(ncc),
            reference_match=float(anchor_score),
            dual_sam=bool(segment is not None),
        )
        elapsed = when - state["depth_time"]
        expected_depth = state["depth"] + state["depth_velocity"] * elapsed
        surface = _surface(scan, rect, mask, expected_depth, occupied)
        size = np.r_[rect[2:], np.sqrt(mask.sum())]
        mode = None
        if surface is not None:
            rows, z = surface
            mode = "current_scan"
        elif (
            segment is not None
            and len(state["size_history"]) >= 8
            and owner.config["Training"].get(
                "dynamic_continuation_monocular_range", False
            )
        ):
            # Known object size is calibrated solely on earlier frames with true range.
            # A present silhouette is mandatory even for an angular-size estimate.
            dimensions = np.median(state["size_history"], axis=0)
            estimates = dimensions / size
            angular = float(np.median(estimates))
            uncertainty = max(
                angular / min(size[:2]), float(np.max(np.abs(estimates - angular)))
            )
            current.update(angular_depth_m=angular, angular_uncertainty_m=uncertainty)
            if (
                min(size[:2]) >= 6
                and angular > 0
                and uncertainty <= 0.22 * angular
                and abs(angular - expected_depth) < 0.25 * angular
                and when - state["last_range_time"] <= 22.0
            ):
                # Pixel quantization of a distant silhouette otherwise causes metre-scale jumps.
                discrepancy = np.clip(
                    angular - expected_depth,
                    -max(0.7, 8 * elapsed),
                    max(0.7, 8 * elapsed),
                )
                z = expected_depth + 0.35 * discrepancy
                rows = np.empty(0, dtype=np.int64)
                mode = "monocular_size"
        if mode is not None:
            depth = z + state["z_offset"]
            xy = (uv - [camera.cx, camera.cy]) * depth / [camera.fx, camera.fy] + state[
                "uv_offset"
            ]
            center = _numpy(camera.R).T @ (np.r_[xy, depth] - _numpy(camera.T))
            dt3 = when - state["last_3d_time"]
            if (
                depth > 0.1
                and 0 < dt3 <= 1.5
                and np.linalg.norm(center - state["world_center"]) <= 0.5 + 55.0 * dt3
            ):
                if oid not in poses:
                    pose = tuple(
                        torch.as_tensor(a, device=owner.device, dtype=torch.float32)
                        for a in (state["rotation"], center)
                    )
                    # A monocular estimate carries no point membership. Render-only camera
                    # metadata cannot become a training surface, exclusion mask or new anchor.
                    box = (
                        owner._make_dynamic_box_from_lidar_points(
                            scan[0][rows], rows, oid, predicted=True, pose_world=pose
                        )
                        if len(rows)
                        else None
                    )
                    if box is not None:
                        box.update(
                            {
                                MARKER: True,
                                "_dynamic_pose_quality": dict(
                                    status="predicted",
                                    reason="image_and_current_scan",
                                    current_uid=uid,
                                ),
                            }
                        )
                        boxes.append(box)
                    poses[oid] = pose
                    camera.render_only_dynamic_obj_ids = tuple(sorted(
                        set(getattr(camera, "render_only_dynamic_obj_ids", ())) | {oid}
                    ))
                current.update(mode=mode, points=int(len(rows)), depth_m=z)
                if mode == "current_scan":
                    state["last_range_time"] = when
                    state["size_history"] = (state["size_history"] + [size * z])[-40:]
                beta = 0.25 if mode == "current_scan" else 0.035
                state["depth_velocity"] = (1.0 - beta) * state[
                    "depth_velocity"
                ] + beta * (z - state["depth"]) / elapsed
                state.update(
                    depth=z, depth_time=when, world_center=center, last_3d_time=when
                )
        if independent:
            state["anchor_appearance"] = _appearance(_crop(gray, rect))
        vel = 0.55 * state["image_velocity"] + 0.45 * (uv - _center(state["rect"])) / dt
        state.update(
            rect=rect.copy(),
            uid=uid,
            time=when,
            mask=mask,
            patch=_crop(gray, rect).copy(),
            image_velocity=vel,
        )
        report.append(current)
    if report:
        camera._dynamic_continuation_stats = report
    save_dir = owner.config.get("Results", {}).get("save_dir")
    if save_dir and owner.config["Training"].get("dynamic_continuation_diagnostics", False) and (
        report or states
    ):
        path = Path(save_dir) / "dynamic_continuation.jsonl"
        with path.open("a") as f:
            f.write(json.dumps(dict(uid=uid, timestamp=when, objects=report)) + "\n")
    return scan


def match_current_source(owner, camera, box, excluded):
    """Rebind a newly numbered measured source to a live, unique RGB/range track."""
    states = getattr(owner, "_continuation_tracks", {})
    if not states or getattr(camera, "original_image", None) is None:
        return None
    if getattr(owner, "_continuation_registry", owner.dynamic_objects) is not owner.dynamic_objects:
        return None
    version = int(getattr(getattr(owner, "gaussians", None), "loop_map_version", 0))
    if getattr(owner, "_continuation_map_version", version) != version:
        return None
    uid = int(camera.uid)
    now = getattr(camera, "timestamp", None)
    if now is None or not np.isfinite(now):
        return None
    now = float(now)
    candidates = [
        (oid, state)
        for oid, state in states.items()
        if oid in owner.dynamic_objects
        and oid not in excluded
        and uid - state["uid"] == 1
        and 0.0 < now - state["time"] < 0.3
    ]
    if not candidates:
        return None
    mask = unpack_instance_mask(
        box, shape=(int(camera.image_height), int(camera.image_width)), uid=uid
    )
    if (
        mask is None
        or getattr(camera, "lidar", None) is None
        or getattr(camera, "lidar_extrinsic", None) is None
    ):
        return None
    from main.dynamic.dynamic_visual_motion import _measurements

    uv, world, _ = _measurements(camera, box, original=True)
    if len(uv) < 6:
        return None
    cam_xyz = world @ _numpy(camera.R).T + _numpy(camera.T)
    observed = _bbox(mask)
    rgb = _numpy(camera.original_image)
    if rgb.shape[0] == 3:
        rgb = rgb.transpose(1, 2, 0)
    if rgb.dtype != np.uint8:
        rgb = np.uint8(np.clip(rgb, 0, 1) * 255)
    gray = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
    scores = []
    for oid, state in candidates:
        dt = now - state["time"]
        rough = _center(state["rect"]) + state["image_velocity"] * dt
        if np.linalg.norm(rough - _center(observed)) > max(
            22.0, 0.65 * np.max(observed[2:])
        ):
            continue
        image_match = _match(gray, state, dt)
        if image_match is None:
            continue
        overlap = _iou(image_match[1], observed)
        if overlap < 0.40:
            continue
        expected = state["depth"] + state["depth_velocity"] * (
            now - state["depth_time"]
        )
        near = np.abs(cam_xyz[:, 2] - expected) < max(3.0, 0.07 * expected)
        if near.sum() < 6 or float(near.mean()) < 0.6:
            continue
        scores.append((overlap + 0.25 * image_match[2], oid))
    scores.sort(reverse=True)
    if not scores or (len(scores) > 1 and scores[0][0] - scores[1][0] < 0.15):
        return None
    return scores[0][1]
