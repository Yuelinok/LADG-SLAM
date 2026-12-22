"""Report saved KITTI batch metrics without loading models, GT or GPU libraries."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys


METRICS = ("psnr", "ssim", "lpips")
COLUMNS = (
    "sequence", "mode", "status", "raw_frames", "rendered_frames",
    "kf_matched", "kf_frames", "kf_sim3_ate_rmse_m", "kf_sim3_ate_max_m",
    "dense_matched", "dense_frames", "dense_sim3_ate_rmse_m", "dense_sim3_ate_max_m",
    "processing_fps", "processing_s", "wall_s",
    "kf_peak_gpu_memory_gb", "kf_peak_gpu_resident_gaussians_k",
    "full_masked_psnr_db", "full_masked_ssim", "full_masked_lpips",
    "sam2_non_sky_psnr_db", "sam2_non_sky_ssim", "sam2_non_sky_lpips", "reason",
)


class Unverified(Exception):
    """The run lacks evidence for a requested measurement."""


def read_object(text):
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data


def number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"invalid {name}")
    return value


def check_timing(text, run, row):
    records = re.findall(r"^PipelineWallStats: (.+)$", text, re.MULTILINE)
    if len(records) != 1:
        raise Unverified("expected one PipelineWallStats record")
    stats = read_object(records[0])
    frames = run["raw_frame_count"]
    if type(frames) is not int or frames <= 0 or stats["N_frames"] != frames:
        raise ValueError("processed frames do not match the raw drive")
    if stats["excludes_final_render_and_shutdown"] is not True:
        raise Unverified("unexpected processing time scope")
    seconds = number(stats["processing_wall_s"], "processing time")
    fps = number(stats["fps"], "processing FPS")
    wall = number(run["wall_s"], "total time")
    if seconds <= 0 or wall < seconds or not math.isclose(fps, frames / seconds, rel_tol=1e-6):
        raise ValueError("inconsistent processing FPS or total time")
    row.update(raw_frames=frames, processing_s=seconds, processing_fps=fps, wall_s=wall)


def read_ate(text, directory, row):
    # The separate periodic/evo summaries may use different alignment or frames.
    sections = re.findall(r"^Eval: Final trajectory accuracy\n((?:  [^\n]+\n?)+)", text, re.MULTILINE)
    if len(sections) != 1 or "  alignment=sim3" not in sections[0].splitlines():
        raise Unverified("no final Sim(3) reference alignment (check GT)")
    missing = []
    for label, prefix, filename in (("keyframes", "kf", "traj_tum_final.txt"),
                                    ("all_frames", "dense", "traj_tum_all_final.txt")):
        match = re.search(rf"^  {label} matched=(\d+)/(\d+) ate_rmse_m=(\S+)([^\n]*)",
                          sections[0], re.MULTILINE)
        if not match:
            missing.append(label)
            continue
        matched, total = int(match[1]), int(match[2])
        # Only part of a raw drive may overlap GT; never use that overlap as
        # the expected number of processed or rendered frames.
        if not 0 <= matched <= total <= row["raw_frames"] or (
                prefix == "dense" and total != row["raw_frames"]):
            raise ValueError(f"inconsistent {label} trajectory counts")
        trajectory = directory / "plot" / filename
        if trajectory.is_file():
            with trajectory.open(encoding="utf-8") as stream:
                if sum(bool(line.strip()) for line in stream) != total:
                    raise ValueError(f"{filename} row count mismatch")
        row[prefix + "_matched"] = matched
        row[prefix + "_frames"] = total
        if matched < 3 or match[3] == "N/A":
            missing.append(label)
            continue
        ate = number(float(match[3]), label + " ATE")
        if ate < 0:
            raise ValueError(f"negative {label} ATE")
        row[prefix + "_sim3_ate_rmse_m"] = ate
        maximum = re.search(r"\bate_max_m=(\S+)", match[4])
        if not maximum or maximum[1] == "N/A":
            missing.append(label + " MAX")
            continue
        max_ate = number(float(maximum[1]), label + " MAX")
        if max_ate < ate:
            raise ValueError(f"{label} MAX is below RMSE")
        row[prefix + "_sim3_ate_max_m"] = max_ate
    if missing:
        raise Unverified("no valid Sim(3) ATE for " + ", ".join(missing))


def read_resources(directory, row):
    """Check the independent maxima of device-wide GB and resident Gaussians in K."""
    with (directory / "keyframe_resources.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    if len(records) < 2 or records[-1]["row_type"] != "peak":
        raise Unverified("missing keyframe samples or final peak row")
    samples, peak = records[:-1], records[-1]
    if any(sample["row_type"] != "keyframe" for sample in samples):
        raise ValueError("unexpected keyframe resource row")
    indices = [int(sample["frame_idx"]) for sample in samples]
    if len(set(indices)) != len(indices) or min(indices) < 0 or max(indices) >= row["raw_frames"]:
        raise ValueError("duplicate or out-of-range keyframe resource sample")
    if "kf_frames" in row and len(samples) < row["kf_frames"]:
        raise Unverified("incomplete keyframe resource samples")
    missing = []
    for field, output in (("gpu_memory_used_gb", "kf_peak_gpu_memory_gb"),
                          ("gpu_resident_gaussian_count_k", "kf_peak_gpu_resident_gaussians_k")):
        if any(not record.get(field) for record in records):
            missing.append(field)
            continue
        values = [number(float(sample[field]), field) for sample in samples]
        if min(values) < 0 or max(values) != number(float(peak[field]), field):
            raise ValueError(f"inconsistent keyframe peak for {field}")
        row[output] = max(values)
    if missing:
        raise Unverified("missing keyframe measurements: " + ", ".join(missing))


def read_render(directory, row):
    scores = directory / "psnr" / "before_opt"
    result = read_object((scores / "final_result.json").read_text(encoding="utf-8"))
    expected = row["raw_frames"]
    if result["eval_mode"] != "full_masked" or result.get("keyframes_only"):
        raise Unverified("expected native full_masked evaluation")
    for field in ("render_failure_frame_count", "empty_render_frame_count", "excluded_frame_count"):
        if result[field] != 0:
            raise ValueError(f"{field}={result[field]}")
    if (result["frame_population_complete"] is not True
            or result["selected_frame_count"] != expected or result["eval_frame_count"] != expected):
        raise ValueError("incomplete full_masked frame population")

    # Exported PNGs are coverage evidence only. They are side-by-side, 8-bit
    # previews; neither mask's scores should ever be recomputed from them.
    images = directory / "render" / "res"
    stamps = set()
    non_sky_sums = {key: 0.0 for key in METRICS}
    with (scores / "frame_population.jsonl").open(encoding="utf-8") as stream:
        for uid, line in enumerate(stream):
            frame = read_object(line)
            if (uid >= expected or frame["frame_uid"] != uid or frame["render_status"] != "rendered"
                    or frame["metrics_scored"] is not True or frame.get("background_fallback")):
                raise ValueError(f"invalid or missing render at raw frame {uid}")
            stamp = number(frame["timestamp"], "frame timestamp")
            stamps.add(f"{stamp:.6f}.png")
            for key in METRICS:
                non_sky_sums[key] += number(frame["sam2_non_sky_" + key], "non-sky " + key)
    if len(stamps) != expected or not images.is_dir():
        raise ValueError("missing renders or duplicate frame timestamps")
    exported = {p.name for p in images.glob("*.png") if p.is_file() and p.stat().st_size}
    if stamps != exported:
        raise ValueError("render/res does not match the evaluated frames")
    row["rendered_frames"] = expected
    for prefix, source in (("full_masked", "mean_"), ("sam2_non_sky", "mean_sam2_non_sky_")):
        if prefix == "sam2_non_sky" and result["sam2_non_sky_frame_count"] != expected:
            raise ValueError("incomplete SAM2 non-sky frame population")
        values = {field: number(result[source + field], source + field) for field in METRICS}
        if prefix == "sam2_non_sky":
            for key, total in non_sky_sums.items():
                if not math.isclose(total / expected, values[key], rel_tol=1e-6, abs_tol=1e-9):
                    raise ValueError(f"SAM2 non-sky {key} differs from per-frame scores")
        row[prefix + "_psnr_db"] = values["psnr"]
        row[prefix + "_ssim"] = values["ssim"]
        row[prefix + "_lpips"] = values["lpips"]


def report_run(batch, run, mode):
    seq = run["sequence"]
    row = dict(sequence=seq, mode=mode, status="PASS", reason="")
    try:
        status, code = run.get("status"), run.get("returncode")
        if status in ("failed", "interrupted", "unavailable") or code not in (0, None):
            raise ValueError(f"run {status}, exit={code}")
        if status != "completed" or type(code) is not int:
            raise Unverified(f"run {status}, exit={code}")
        # Resolve from the local batch, never from the original host's log/config paths.
        results = batch / ("seq" + seq) / "results"
        directories = [p for p in results.glob("*/*") if p.is_dir()]
        if len(directories) != 1:
            raise Unverified(f"expected one result directory, found {len(directories)}")
        directory = directories[0]
        if directory.parent.name != run["drive"] + "_image_02":
            raise ValueError("result directory belongs to a different drive")
        text = (directory / "terminal_summary.txt").read_text(encoding="utf-8")
        lines = text.rstrip().splitlines()
        if not lines or lines[-1] not in ("SLAM: Done.", "MonoGS: Done."):
            raise Unverified("missing final Done marker")
        check_timing(text, run, row)
        missing = []
        for reader, args in ((read_ate, (text, directory, row)),
                             (read_resources, (directory, row)),
                             (read_render, (directory, row))):
            try:
                reader(*args)
            except (Unverified, FileNotFoundError, KeyError) as exc:
                missing.append(str(exc))
        if missing:
            raise Unverified("; ".join(missing))
    except (Unverified, OSError, KeyError) as exc:
        row.update(status="UNVERIFIED", reason=str(exc))
    except (ValueError, TypeError, OverflowError, csv.Error) as exc:
        # Never publish numbers for a failed run, even if old artifacts exist.
        row = dict(sequence=seq, mode=mode, status="FAILED", reason=str(exc))
    return row


def evaluate_batch(path):
    summary = path / "summary.json" if path.is_dir() else path
    data = read_object(summary.read_text(encoding="utf-8"))
    sequences = data["sequences"]
    if not isinstance(sequences, list) or not sequences or not all(
            isinstance(s, str) and re.fullmatch("[0-9]{2}", s) for s in sequences):
        raise ValueError("invalid or missing sequence list")
    runs = {run["sequence"]: run for run in data["runs"]}
    if len(set(sequences)) != len(sequences) or len(runs) != len(data["runs"]) or not runs.keys() <= set(sequences):
        raise ValueError("duplicate or unexpected sequence")
    if type(data["dynamic"]) is not bool:
        raise ValueError("invalid dynamic mode")
    mode = "dynamic" if data["dynamic"] else "static"
    rows = []
    for seq in sequences:
        if seq not in runs or data.get("dry_run"):
            reason = "dry run" if data.get("dry_run") else "sequence not started"
            rows.append(dict(sequence=seq, mode=mode, status="UNVERIFIED", reason=reason))
        else:
            rows.append(report_run(summary.parent, runs[seq], mode))
    statuses = {row["status"] for row in rows}
    if "FAILED" in statuses or data.get("status") in ("failed", "interrupted"):
        return rows, 1
    if "UNVERIFIED" in statuses or data.get("status") != "completed":
        return rows, 2
    return rows, 0


def evaluate(path, other_batch=None):
    rows, code = evaluate_batch(path)
    if other_batch is None:
        return rows, code
    others, other_code = evaluate_batch(other_batch)
    if rows[0]["mode"] != others[0]["mode"]:
        raise ValueError("cannot combine static and dynamic batches")
    duplicates = {row["sequence"] for row in rows} & {row["sequence"] for row in others}
    if duplicates:
        raise ValueError("duplicate sequences across batches: " + ", ".join(sorted(duplicates)))
    combined = sorted(rows + others, key=lambda row: row["sequence"])
    return combined, 1 if 1 in (code, other_code) else max(code, other_code)


def print_table(rows):
    print("| Seq | Mode | Status | Raw / rendered | KF ATE | Dense ATE | Processing FPS | Total s "
          "| GPU GB | Resident K | Full masked | SAM2 non-sky |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        def fmt(key, digits=3):
            return f"{row[key]:.{digits}f}" if key in row else "—"

        def trajectory(prefix):
            if prefix + "_matched" not in row:
                return "—"
            return (fmt(prefix + "_sim3_ate_rmse_m", 6) + " / " + fmt(prefix + "_sim3_ate_max_m", 6)
                    + f" ({row[prefix + '_matched']}/{row[prefix + '_frames']})")

        def scores(prefix):
            if prefix + "_psnr_db" not in row:
                return "—"
            return " / ".join((fmt(prefix + "_psnr_db"), fmt(prefix + "_ssim", 4), fmt(prefix + "_lpips", 4)))

        print("| " + " | ".join((row["sequence"], row["mode"], row["status"],
              fmt("raw_frames", 0) + " / " + fmt("rendered_frames", 0), trajectory("kf"), trajectory("dense"),
              fmt("processing_fps"), fmt("wall_s", 2), fmt("kf_peak_gpu_memory_gb"),
              fmt("kf_peak_gpu_resident_gaussians_k"), scores("full_masked"), scores("sam2_non_sky"))) + " |")
    print("\nATE: Sim(3) translation RMSE / MAX in metres (matched/estimated poses). "
          "Rendering: native float PSNR (dB) / SSIM / LPIPS. "
          "Processing FPS excludes final rendering and shutdown; total seconds include both. "
          "GPU GB and resident K are separate maxima sampled after keyframes: device-wide "
          "memory (10^9 bytes, not a process peak) and GPU-resident Gaussians (10^3).")
    for row in rows:
        if row["reason"]:
            print(f"\n{row['sequence']}: {row['reason']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog="Exit: 0 verified, 1 failed, 2 unverified or invalid input.")
    parser.add_argument("batch", type=Path, help="batch directory or its summary.json")
    parser.add_argument("other_batch", type=Path, nargs="?", help="second non-overlapping batch in the same mode")
    parser.add_argument("--csv", type=Path, help="write unrounded metrics to a new CSV file instead of Markdown")
    args = parser.parse_args(argv)
    try:
        rows, code = evaluate(args.batch, args.other_batch)
        if args.csv:
            with args.csv.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
        else:
            print_table(rows)
        print("Batch: " + ("PASS", "FAILED", "UNVERIFIED")[code], file=sys.stderr)
        return code
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
