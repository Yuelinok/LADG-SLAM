"""LiDAR-frame motion state and deterministic global object association.

Measurements, predictions, and display box dimensions serve different purposes.
In particular, a smoothed box must never become the next motion measurement.
All centers below are expressed in the *current* scan's LiDAR coordinates.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def elapsed_time(dataset, previous, current):
    """Use sensor timestamps where available, explicitly tag the frame fallback."""
    timestamps = getattr(dataset, "image_timestamps", ())
    if timestamps is None:
        timestamps = ()
    # Some loaders retain pre-subsampling timestamps. Do not use an array
    # whose indices demonstrably refer to a different image population.
    color_paths = getattr(dataset, "color_paths", None)
    if color_paths is not None and len(timestamps) != len(color_paths):
        return float(max(1, current - previous)), "frames"
    try:
        delta = float(timestamps[current]) - float(timestamps[previous])
        if np.isfinite(delta) and delta > 1e-6:
            return delta, "seconds"
    except (IndexError, KeyError, TypeError, ValueError):
        pass
    return float(max(1, current - previous)), "frames"


def canonical_candidates(candidates):
    """Cluster labels depend on DBSCAN input order; geometry defines birth order."""
    def key(candidate):
        return (tuple(np.asarray(candidate["center"], dtype=float)),
                tuple(np.asarray(candidate["box_min"], dtype=float)),
                tuple(np.asarray(candidate["box_max"], dtype=float)),
                tuple(np.sort(np.asarray(candidate["point_indices"], dtype=np.int64))))
    return sorted(candidates, key=key)


def transport_track(track, transform, box_corners):
    """Transport positions with SE(3), but velocity with its rotation only."""
    rotation, translation = transform[:3, :3], transform[:3, 3]
    for name in ("center", "measurement_center", "predicted_center"):
        if name in track:
            track[name] = (rotation @ track[name] + translation).astype(np.float32)
    track["velocity"] = (rotation @ track.get("velocity", np.zeros(3))).astype(np.float32)
    corners = box_corners(track["box_min"], track["box_max"])
    moved = corners @ rotation.T + translation
    track["box_min"] = moved.min(axis=0).astype(np.float32)
    track["box_max"] = moved.max(axis=0).astype(np.float32)
    # Keep the measured dimensions separate from display smoothing as well.
    if "measurement_size" in track:
        size = track["measurement_size"]
        track["measurement_size"] = (np.abs(rotation) @ size).astype(np.float32)


def predict_track(dataset, track, previous, current):
    """Advance once per input scan, including scans with no object detection."""
    measurement = np.asarray(track.get("measurement_center", track["center"]), dtype=np.float32)
    track.setdefault("measurement_center", measurement.copy())
    track.setdefault("measurement_frame", previous if previous is not None else current)
    track.setdefault("measurement_size", track["box_max"] - track["box_min"])
    predicted = np.asarray(track.get("predicted_center", measurement), dtype=np.float32).copy()
    if previous is not None:
        delta, clock = elapsed_time(dataset, previous, current)
        if track.get("velocity_clock") == clock:
            predicted += track["velocity"] * delta
    track["predicted_center"] = predicted.astype(np.float32)


def global_assignment(tracks, candidates, distance_gate, use_3d=True):
    """Maximise gated matches, then minimise motion and dimension disagreement.

    Private dummy columns allow every existing track to be unmatched. Their
    cost dominates the sum of all valid edge costs, so a cheap greedy pair
    cannot displace a second valid match. Row/column ordering is deterministic.
    """
    if not tracks or not candidates:
        return []
    dimensions = 3 if use_3d else 2
    count = len(tracks)
    unmatched = 2.0 * (count + 1)
    costs = np.full((count, len(candidates) + count), unmatched * (count + 1))
    costs[:, len(candidates):] = unmatched
    valid_edges = np.zeros((count, len(candidates)), dtype=bool)
    base_gate = max(1e-6, float(distance_gate))
    for row, track in enumerate(tracks):
        # Misses increase uncertainty by a bounded amount; velocity, rather
        # than an indefinitely widened gate, accounts for target travel.
        gate = base_gate * (1.0 + 0.25 * min(4, int(track.get("misses", 0))))
        predicted = np.asarray(track.get("predicted_center", track["center"]))
        old_size = np.maximum(track.get("measurement_size", track["box_max"] - track["box_min"]), 0.1)
        for column, candidate in enumerate(candidates):
            distance = np.linalg.norm((predicted - candidate["center"])[:dimensions])
            if not np.isfinite(distance) or distance > gate:
                continue
            size = np.maximum(candidate["box_max"] - candidate["box_min"], 0.1)
            # A weak term only: partial LiDAR surfaces can change dimensions.
            shape_cost = float(np.minimum(np.abs(np.log(size / old_size)), 2.0).mean())
            costs[row, column] = distance / gate + 0.15 * shape_cost
            valid_edges[row, column] = True
    rows, columns = linear_sum_assignment(costs)
    return [(int(row), int(column)) for row, column in zip(rows, columns)
            if column < len(candidates) and valid_edges[row, column]]


def update_measurement(dataset, track, candidate, idx, smooth_alpha):
    """Update velocity from exact measured displacement after ego transport."""
    measured = np.asarray(candidate["center"], dtype=np.float32)
    previous_frame = int(track.get("measurement_frame", idx))
    if previous_frame < idx:
        delta, clock = elapsed_time(dataset, previous_frame, idx)
        velocity = (measured - track.get("measurement_center", track["center"])) / delta
        if np.isfinite(velocity).all():
            # Reject an implausible velocity estimate rather than letting a
            # noisy centroid launch all following predictions across the scene.
            speed = float(np.linalg.norm(velocity))
            if clock != "seconds" or speed <= 80.0:
                if track.get("velocity_clock") == clock:
                    velocity = 0.5 * track["velocity"] + 0.5 * velocity
                track["velocity"] = velocity.astype(np.float32)
                track["velocity_clock"] = clock
            else:
                track.pop("velocity_clock", None)
    old_size = np.maximum(track["box_max"] - track["box_min"], 0.0)
    measured_size = candidate["box_max"] - candidate["box_min"]
    smoothed_size = smooth_alpha * old_size + (1.0 - smooth_alpha) * measured_size
    # Smooth dimensions at the actual measured center: translation smoothing
    # would put a moving object's prompt/box behind its current LiDAR returns.
    track["center"] = measured.copy()
    track["box_min"] = (measured - 0.5 * smoothed_size).astype(np.float32)
    track["box_max"] = (measured + 0.5 * smoothed_size).astype(np.float32)
    track["measurement_center"] = measured.copy()
    track["measurement_size"] = measured_size.astype(np.float32)
    track["measurement_frame"] = idx
    track["predicted_center"] = measured.copy()


def initialise_motion(track, idx):
    track["measurement_center"] = track["center"].copy()
    track["measurement_size"] = (track["box_max"] - track["box_min"]).copy()
    track["measurement_frame"] = idx
    track["predicted_center"] = track["center"].copy()
    track["velocity"] = np.zeros(3, dtype=np.float32)
