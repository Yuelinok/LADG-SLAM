"""Read-only timestamped pose reference. Never supplies a tracking pose or loss.

TUM records are world-from-sensor, quaternion xyzw. IMU references are converted
to the tracked camera using T_w_c = T_w_imu @ inverse(T_c_imu).
"""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def valid_pose(pose):
    p = np.asarray(pose, dtype=np.float64)
    return (p.shape == (4, 4) and np.isfinite(p).all()
            and np.allclose(p[3], [0, 0, 0, 1], atol=1e-6)
            and np.allclose(p[:3, :3].T @ p[:3, :3], np.eye(3), atol=1e-4)
            and abs(np.linalg.det(p[:3, :3]) - 1.) < 1e-4)


def pose_errors(reference, estimate):
    delta = np.linalg.inv(reference) @ estimate
    rotation = Rotation.from_matrix(delta[:3, :3]).magnitude()
    return float(np.linalg.norm(delta[:3, 3])), float(np.degrees(rotation))


class TrajectoryReference:
    def __init__(self, path, sensor="camera", camera_from_imu=None, max_time_diff=.1):
        self.path = str(Path(path).expanduser().resolve())
        rows = np.loadtxt(self.path, comments="#", ndmin=2)
        if rows.shape[1] != 8 or not len(rows) or not np.isfinite(rows).all():
            raise ValueError("reference must contain finite TUM timestamp xyz qx qy qz qw rows")
        if np.any(np.diff(rows[:, 0]) <= 0):
            raise ValueError("reference timestamps must be strictly increasing")
        norms = np.linalg.norm(rows[:, 4:], axis=1)
        if np.any(np.abs(norms - 1.) > .01):
            raise ValueError("reference quaternions are not normalized")
        self.timestamps = rows[:, 0].copy()
        self.poses = np.repeat(np.eye(4)[None], len(rows), axis=0)
        self.poses[:, :3, 3] = rows[:, 1:4]
        self.poses[:, :3, :3] = Rotation.from_quat(rows[:, 4:]).as_matrix()
        self.sensor = sensor
        self.camera_from_imu = None
        if sensor == "imu":
            if camera_from_imu is None or not valid_pose(camera_from_imu):
                raise ValueError("IMU reference requires a calibrated camera_from_imu transform")
            self.poses = self.poses @ np.linalg.inv(camera_from_imu)
            self.camera_from_imu = np.asarray(camera_from_imu, dtype=np.float64).copy()
        elif sensor != "camera":
            raise ValueError("reference sensor must be camera or imu")
        self.max_time_diff = float(max_time_diff)
        if not np.isfinite(self.max_time_diff) or self.max_time_diff < 0:
            raise ValueError("invalid reference timestamp tolerance")
        self.timestamps.setflags(write=False)
        self.poses.setflags(write=False)

    def match(self, timestamp):
        if timestamp is None or not np.isfinite(timestamp):
            return None
        i = int(np.searchsorted(self.timestamps, timestamp))
        choices = [j for j in (i-1, i) if 0 <= j < len(self.timestamps)]
        j = min(choices, key=lambda k: abs(self.timestamps[k] - timestamp))
        error = abs(float(self.timestamps[j] - timestamp))
        return (j, self.poses[j], error) if error <= self.max_time_diff else None

    def metadata(self):
        return dict(path=self.path, format="tum", input_sensor=self.sensor,
                    evaluated_sensor="camera", max_time_diff_s=self.max_time_diff, records=len(self.timestamps),
                    camera_from_imu=None if self.camera_from_imu is None else self.camera_from_imu.tolist())


def from_config(config, dataset):
    cfg = config.get("Results", {})
    path = cfg.get("trajectory_reference_path")
    if not path:
        return None
    sensor = cfg.get("trajectory_reference_sensor", "camera")
    calibrated = getattr(dataset, "oxts_cam_from_imu_calibrated", False)
    extrinsic = getattr(dataset, "oxts_cam_from_imu", None) if calibrated else None
    return TrajectoryReference(path, sensor, extrinsic, cfg.get("trajectory_reference_max_time_diff", .1))


def checkpoint_errors(owner, view, w2c):
    """Fixed first-camera gauge for all checkpoints, independent of selection."""
    if not owner.config.get("Results", {}).get("trajectory_reference_path"):
        return None, {}
    context = getattr(owner, "_tracking_reference_context", None)
    if context is None:
        try:
            ref = from_config(owner.config, owner.dataset)
            # Freeze the anchor on first use; do not refit alignment at each step.
            anchor = owner.cameras[min(owner.cameras)]
            matched = ref.match(getattr(anchor, "timestamp", None))
            if matched is None:
                raise ValueError("initial camera has no timestamp match in reference")
            anchor_w2c = np.eye(4)
            anchor_w2c[:3, :3] = anchor.R.detach().cpu().numpy()
            anchor_w2c[:3, 3] = anchor.T.detach().cpu().numpy()
            context = dict(reference=ref, alignment=matched[1] @ anchor_w2c,
                           metadata=dict(ref.metadata(), alignment="fixed_initial_camera_se3", anchor_frame=int(anchor.uid),
                                         anchor_timestamp=float(anchor.timestamp)))
        except (ValueError, OSError, AttributeError, KeyError) as exc:
            context = dict(metadata=dict(available=False, error=str(exc)))
        owner._tracking_reference_context = context
    ref = context.get("reference")
    matched = None if ref is None else ref.match(getattr(view, "timestamp", None))
    if matched is None:
        return context["metadata"], dict(reference_pose_valid=False)
    translation, rotation = pose_errors(matched[1], context["alignment"] @ np.linalg.inv(w2c))
    return context["metadata"], dict(reference_pose_valid=True, reference_timestamp_error_s=matched[2],
        reference_translation_error_m=translation, reference_rotation_error_deg=rotation)


def align_positions(reference, estimate, correct_scale=False):
    """Umeyama rigid/similarity alignment; no unaligned fallback on degeneracy."""
    x, y = estimate[:, :3, 3], reference[:, :3, 3]
    mx, my = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x-mx, y-my
    u, singular, vt = np.linalg.svd(yc.T @ xc / len(x))
    if len(x) < 3 or singular[1] <= max(1e-12, singular[0]*1e-10):
        raise ValueError("insufficient non-collinear positions for trajectory alignment")
    sign = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2] = -1
    rotation = (u * sign) @ vt
    scale = float(np.dot(singular, sign) / np.mean(np.sum(xc*xc, axis=1))) if correct_scale else 1.
    aligned = estimate.copy()
    aligned[:, :3, :3] = rotation @ estimate[:, :3, :3]
    aligned[:, :3, 3] = scale*(x @ rotation.T) + my - scale*(rotation @ mx)
    return aligned, scale


def evaluate_trajectory(reference, estimates, timestamps, frame_ids):
    """Metric SE(3), scale-corrected Sim(3), and unscaled consecutive-pair RPE."""
    if not (len(estimates) == len(timestamps) == len(frame_ids)):
        raise ValueError("estimate, timestamp and frame-ID counts must match")
    matched, used, dropped = [], set(), []
    for pose, stamp, uid in zip(estimates, timestamps, frame_ids):
        match = reference.match(stamp)
        if match is None or not valid_pose(pose) or match[0] in used:
            dropped.append(int(uid))
            continue
        used.add(match[0])
        matched.append((int(uid), float(stamp), pose, match[1], match[2]))
    result = dict(reference=reference.metadata(), requested_frames=len(frame_ids), matched_frames=len(matched),
                  dropped_frame_ids=dropped, rpe_pair_scope="consecutive_matched_evaluation_frames",
                  association="nearest_unique_reference_timestamp")
    if not matched:
        result["error"] = "no_associated_poses"
        return result, [], [], []
    ids = [v[0] for v in matched]
    est, gt = np.asarray([v[2] for v in matched]), np.asarray([v[3] for v in matched])
    result.update(frame_ids=ids, max_timestamp_error_s=max(v[4] for v in matched))
    for mode in ("se3", "sim3"):
        try:
            aligned, scale = align_positions(gt, est, mode == "sim3")
            errors = np.linalg.norm(aligned[:, :3, 3]-gt[:, :3, 3], axis=1)
            result[mode] = dict(ate_rmse_m=float(np.sqrt(np.mean(errors**2))),
                               ate_mean_m=float(errors.mean()), ate_max_m=float(errors.max()), scale=scale)
        except ValueError as exc:
            result[mode] = dict(error=str(exc), ate_rmse_m=None)
    translation, rotation = [], []
    for i in range(1, len(matched)):
        t, r = pose_errors(np.linalg.inv(gt[i-1]) @ gt[i], np.linalg.inv(est[i-1]) @ est[i])
        translation.append(t); rotation.append(r)
    if translation:
        result["rpe"] = dict(pairs=len(translation), translation_rmse_m=float(np.sqrt(np.mean(np.square(translation)))),
                             rotation_rmse_deg=float(np.sqrt(np.mean(np.square(rotation)))),
                             min_frame_gap=min(np.diff(ids)).item(), max_frame_gap=max(np.diff(ids)).item(),
                             min_time_gap_s=float(np.min(np.diff([v[1] for v in matched]))),
                             max_time_gap_s=float(np.max(np.diff([v[1] for v in matched]))),
                             scale_corrected=False)
    return result, ids, est.tolist(), gt.tolist()
