#!/usr/bin/env python3
"""Prepare complete KITTI raw manifests and optional camera-02 TUM references.

Use synchronized, rectified drives, not the cropped Odometry image sequences.
With --output-root, the prepared tree links to the original sensor data.
No existing file is replaced.
"""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_kitti_sequences import (
    SEQUENCES, calibration_file, normalize_sequences, resolve_drive,
)


# Inclusive raw UIDs for the official Odometry training poses. Some drives
# continue after the reference ends. Only the reference uses this window.
RAW_RANGES = {
    "00": (0, 4540), "01": (0, 1100), "02": (0, 4660),
    "04": (0, 270), "05": (0, 2760), "06": (0, 1100), "07": (0, 1100),
    "08": (1100, 5170), "09": (0, 1590), "10": (0, 1200),
}


def timestamps(path, *, oxts=False):
    """Parse KITTI wall times as UTC, independent of the machine's timezone."""
    stamps = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        seconds, dot, fraction = line.strip().partition(".")
        try:
            instant = datetime.strptime(seconds, "%Y-%m-%d %H:%M:%S")
            if dot and (not fraction.isdigit() or len(fraction) > 9):
                raise ValueError("invalid fraction")
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: invalid KITTI timestamp") from exc
        # The loader truncates OXTS nanoseconds before parsing microseconds.
        # RGB and Velodyne use the original full fraction, rounded on export.
        seconds_utc = int(instant.replace(tzinfo=timezone.utc).timestamp())
        precision = 6 if oxts else 9
        # Never round the image-clock GT through a float: Unix timestamps
        # cannot represent individual nanoseconds in double precision.
        stamp = f"{seconds_utc}." + fraction[:precision].ljust(precision, "0")
        if stamps and float(stamp) <= float(stamps[-1]):
            raise ValueError(f"{path}:{line_number}: timestamps must increase")
        stamps.append(stamp)
    if not stamps:
        raise ValueError(f"Empty timestamp file: {path}")
    return stamps


def sensor_index(sensor, suffix):
    stamps = timestamps(sensor / "timestamps.txt")
    files = sorted((sensor / "data").glob("*" + suffix))
    if len(files) != len(stamps):
        raise ValueError(f"{sensor}: {len(files)} files for {len(stamps)} timestamps")
    lines = []
    for uid, (path, stamp) in enumerate(zip(files, stamps)):
        if path.name != f"{uid:010d}{suffix}" or not path.is_file():
            raise ValueError(f"{sensor}: expected contiguous raw data from UID 0; missing {uid}")
        lines.append(f"{float(stamp):.6f} data/{path.name}\n")
    return stamps, "".join(lines)


def camera_offset(calibration):
    offsets = {}
    for line in calibration.read_text().splitlines():
        key, _, values = line.partition(":")
        if key not in ("P_rect_00", "P_rect_02"):
            continue
        projection = np.asarray(values.split(), dtype=np.float64)
        if projection.size != 12 or not np.isfinite(projection).all() or key in offsets:
            raise ValueError(f"{calibration}: invalid {key}")
        projection = projection.reshape(3, 4)
        try:
            offsets[key] = np.linalg.solve(projection[:, :3], projection[:, 3])
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"{calibration}: singular {key}") from exc
    if len(offsets) != 2:
        raise ValueError(f"{calibration}: need both P_rect_00 and P_rect_02")
    return offsets["P_rect_02"] - offsets["P_rect_00"]


def reference_text(sequence, poses_root, calibration, stamps):
    """Convert world-from-cam0 to world-from-cam2 without changing world origin."""
    import cv2

    first, last = RAW_RANGES[sequence]
    if len(stamps) <= last:
        raise ValueError(f"{sequence}: reference needs raw UIDs {first} through {last}")
    name = sequence + ".txt"
    candidates = (poses_root / name, poses_root / "poses" / name,
                  poses_root / "dataset" / "poses" / name)
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Missing Odometry poses {name} under {poses_root}")
    rows = np.loadtxt(path, ndmin=2)
    expected = last - first + 1
    if rows.shape != (expected, 12) or not np.isfinite(rows).all():
        raise ValueError(f"{path}: expected {expected} finite rows of 12 numbers")
    poses = rows.reshape(-1, 3, 4)
    rotations = poses[:, :, :3]
    if not (np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-4)
            and np.allclose(np.linalg.det(rotations), 1.0, atol=1e-4)):
        raise ValueError(f"{path}: invalid rotation matrix")

    # Rectified camera axes are parallel. The lever arm rotates with each pose.
    positions = poses[:, :, 3] - rotations @ camera_offset(calibration)
    lines = []
    for uid, (rotation, position) in enumerate(zip(rotations, positions), first):
        vector = cv2.Rodrigues(rotation)[0].ravel()
        angle = np.linalg.norm(vector)
        xyz = vector * (np.sin(angle / 2) / angle) if angle else vector
        values = (*position, *xyz, np.cos(angle / 2))
        lines.append(stamps[uid] + " " + " ".join(f"{x:.9f}" for x in values) + "\n")
    return "".join(lines)


def write_missing(path, text):
    """Publish a complete file without overwriting a concurrent writer."""
    if path.is_file():
        print(f"Kept existing {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8") as tmp:
        tmp.write(text)
        tmp.flush()
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            if not path.is_file():
                raise
            print(f"Kept existing {path}")
        else:
            print(f"Created {path}")


def link_inputs(source, destination):
    links = {name: source / name for name in (
        "image_02/data", "image_02/timestamps.txt", "velodyne_points/data",
        "velodyne_points/timestamps.txt", "oxts",
    )}
    for name in ("calib_cam_to_cam.txt", "calib_velo_to_cam.txt", "calib_imu_to_velo.txt"):
        links[name] = calibration_file(source, name)
    for name, target in links.items():
        link = destination / name
        if not target.exists():
            raise FileNotFoundError(f"Missing raw input: {target}")
        if link.exists() or link.is_symlink():
            if not link.samefile(target):
                raise FileExistsError(f"{link} does not point to {target}")
            continue
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(target.resolve(), target_is_directory=target.is_dir())


def prepare_sequence(sequence, dataset_root, output_root=None, poses_root=None,
                     gt_root=None, gt_clock="image"):
    drive = SEQUENCES[sequence]
    source = resolve_drive(dataset_root, drive)
    target = source if output_root is None else output_root / drive
    if output_root is not None and target.resolve() == source.resolve():
        raise ValueError("Choose a separate output root or omit --output-root")
    image_times, images = sensor_index(source / "image_02", ".png")
    scan_times, scans = sensor_index(source / "velodyne_points", ".bin")
    if len(image_times) != len(scan_times):
        raise ValueError(f"{drive}: RGB and LiDAR counts differ")
    outputs = {target / "image_02/rgb.txt": images, target / "velodyne_points/lidar.txt": scans}
    if poses_root is not None:
        gt = (gt_root or (output_root or dataset_root) / "gt") / (drive + "_Ours.txt")
        if gt.is_file():
            print(f"Kept existing {gt}")
        else:
            stamps = image_times
            if gt_clock == "oxts":
                stamps = timestamps(source / "oxts/timestamps.txt", oxts=True)
                if len(stamps) != len(image_times):
                    raise ValueError(f"{drive}: OXTS and RGB counts differ")
            calibration = calibration_file(source, "calib_cam_to_cam.txt")
            outputs[gt] = reference_text(sequence, poses_root, calibration, stamps)
            first, last = RAW_RANGES[sequence]
            print(f"{sequence}: camera 02, {gt_clock} clock, reference raw {first}..{last}")
    if output_root is not None:
        for directory in (target, target / "image_02", target / "velodyne_points"):
            if directory.is_symlink():
                raise ValueError(f"Refusing to write manifests through symlink: {directory}")
        link_inputs(source, target)
    print(f"{sequence}: {len(image_times)} raw frames")
    for path, content in outputs.items():
        write_missing(path, content)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True, help="Synced KITTI raw root")
    parser.add_argument("--sequences", nargs="+", default=list(SEQUENCES),
                        help="Odometry IDs, e.g. 04 08 (default: all supported, excluding 03)")
    parser.add_argument("--output-root", type=Path,
                        help="Create a linked dataset here instead of writing indices in place")
    parser.add_argument("--poses-root", type=Path, help="Optional unzipped KITTI Odometry poses directory")
    parser.add_argument("--gt-root", type=Path, help="TUM output directory (default: prepared root/gt)")
    parser.add_argument("--gt-clock", choices=("image", "oxts"), default="image",
                        help="Image exposure in ns (default), or OXTS labels at loader precision")
    args = parser.parse_args(argv)
    if args.gt_root and not args.poses_root:
        parser.error("--gt-root requires --poses-root")
    try:
        sequences = normalize_sequences(args.sequences)
    except ValueError:
        parser.error("Select sequence IDs from " + ", ".join(SEQUENCES))
    try:
        for sequence in sequences:
            prepare_sequence(sequence, args.dataset_root, args.output_root,
                             args.poses_root, args.gt_root, args.gt_clock)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
