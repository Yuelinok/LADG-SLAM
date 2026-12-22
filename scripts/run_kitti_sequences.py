#!/usr/bin/env python3
"""KITTI LIO + Gaussian mapping. Process complete raw drives in input order (excluding 03).

  python scripts/run_kitti_sequences.py --sequences 04 08 --dynamic
  python scripts/run_kitti_sequences.py --sequences 04 08 --static --dry-run
"""
import argparse
from collections import Counter
import copy
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from main import PROJECT_NAME
from utils.config_utils import LARGE_MAP_SEQUENCES, build_config, read_settings

SLAM_PATH = ROOT / 'slam.py'
DEFAULT_CONFIG = ROOT / "config.yaml"
PAPER_CONFIGS = {
    "standard": Path("configs/mono/kitti/drive_0113_dynamic_fast_kitti.yaml"),
    "large_map": Path("configs/mono/kitti/drive_0113_dynamic_fast_kitti08.yaml"),
}
SEQUENCES = {
    '00': '2011_10_03_drive_0027_sync', '01': '2011_10_03_drive_0042_sync',
    '02': '2011_10_03_drive_0034_sync',
    '04': '2011_09_30_drive_0016_sync', '05': '2011_09_30_drive_0018_sync',
    '06': '2011_09_30_drive_0020_sync', '07': '2011_09_30_drive_0027_sync',
    '08': '2011_09_30_drive_0028_sync', '09': '2011_09_30_drive_0033_sync',
    '10': '2011_09_30_drive_0034_sync',
}
SHANGHAI = timezone(timedelta(hours=8))


def now():
    return datetime.now(SHANGHAI).isoformat(timespec='seconds')


def normalize_sequences(values):
    result = {}
    for value in values:
        if not re.fullmatch(r'[0-9]{1,2}', str(value)):
            raise ValueError('Expected KITTI sequences 00-10 except 03, e.g. --sequences 00 05 06')
        sequence = '{:02d}'.format(int(value))
        if sequence not in SEQUENCES:
            raise ValueError('Expected KITTI sequences 00-10 except 03, e.g. --sequences 00 05 06')
        result[sequence] = None
    if not result:
        raise ValueError('Select at least one sequence')
    return list(result)


def resolve_drive(root, drive):
    root = Path(root).resolve();date = drive[:10]
    candidates = [root/drive/date/drive, root/date/drive, root/drive]
    return next((p for p in candidates if (p/'image_02').is_dir()), candidates[0])


def read_index(path):
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        fields = line.split(maxsplit=1)
        if len(fields) != 2 or not math.isfinite(float(fields[0])):
            raise ValueError('Invalid timestamp manifest: ' + str(path))
        rows.append((float(fields[0]), path.parent/fields[1].strip()))
    if not rows or any(b[0] <= a[0] for a, b in zip(rows, rows[1:])):
        raise ValueError('Empty or non-monotonic manifest: ' + str(path))
    return rows


def calibration_file(drive_path, name):
    return next((p/name for p in (drive_path, drive_path.parent) if (p/name).is_file()), drive_path/name)


def camera_calibration(path, original):
    values = {}
    for line in path.read_text().splitlines():
        key, sep, raw = line.partition(':')
        if sep and key in ('P_rect_02', 'S_rect_02'):
            values[key] = [float(v) for v in raw.split()]
    p, size = values.get('P_rect_02', []), values.get('S_rect_02', [])
    if len(p) != 12 or len(size) != 2 or not all(math.isfinite(x) for x in p+size):
        raise ValueError('Missing valid P_rect_02/S_rect_02: ' + str(path))
    if min(p[0], p[5], *size) <= 0 or any(int(x) != x for x in size):
        raise ValueError('Invalid camera focal length or size: ' + str(path))
    result = copy.deepcopy(original)
    result.update(fx=p[0], fy=p[5], cx=p[2], cy=p[6], width=int(size[0]), height=int(size[1]), distorted=False)
    return result


def label_directory(seq, root, explicit):
    drive = SEQUENCES[seq];short = str(int(drive.split('_drive_')[1].split('_')[0]))
    if seq in explicit:
        tokens = [str(explicit[seq])]
    else:
        tokens = [drive, seq]
        # Raw27 is both00 and07, raw34 both02 and10. A shared number alone
        # cannot identify its date; only 07 has a verified legacy directory named 27.
        counts = Counter(str(int(v.split('_drive_')[1].split('_')[0])) for v in SEQUENCES.values())
        if counts[short] == 1 or seq == "07":
            tokens.append(short)
    for token in dict.fromkeys(tokens):
        if not token or Path(token).name != token or token in ('.', '..'):
            raise ValueError('MotionBEV mapping values must be sequence directory names')
        for folder in (root/'sequences'/token/'predictions', root/token/'predictions'):
            if folder.is_dir():
                return folder, token
    return root/'sequences'/tokens[0]/'predictions', tokens[0]


def sequence_plan(settings, seq, motionbev_map=None):
    config = build_config(settings, seq)
    dataset = config["Dataset"]
    results = config["Results"]
    drive = SEQUENCES[seq]
    path = resolve_drive(settings["paths"]["dataset_root"], drive)
    errors = []
    notes = ["Full raw drive; reference used only for timestamp-matched evaluation."]
    dataset.update(dataset_path=str(path/"image_02")+os.sep,
                   dataset_path_lidar=str(path/"velodyne_points")+os.sep,
                   oxts_path=str(path/"oxts"))
    reference = Path(results["trajectory_reference_root"]) / (drive + "_Ours.txt")
    results["trajectory_reference_path"] = str(reference.resolve()) if reference.is_file() else None
    if results['trajectory_reference_path'] is None:
        notes.append('No matching trajectory reference; skipping reference evaluation.')
    images, scans = [], []
    for name, target in [('image_02/rgb.txt', images), ('velodyne_points/lidar.txt', scans)]:
        try:
            target.extend(read_index(path/name))
            missing = [str(p) for _, p in target if not p.is_file()]
            if missing:
                errors.append('{}: {} missing files, e.g. {}'.format(name, len(missing), missing[0]))
        except (OSError, ValueError) as error:
            errors.append(str(error))
    if images and scans and len(images) != len(scans):
        errors.append('RGB/LiDAR count mismatch: {}/{}'.format(len(images), len(scans)))
    for name, rows in [('RGB', images), ('LiDAR', scans)]:
        if any(not p.stem.isdigit() or int(p.stem) != i for i, (_, p) in enumerate(rows)):
            errors.append(name+' manifest must be contiguous and start at raw UID 0.')
    try:
        dataset['Calibration'] = camera_calibration(calibration_file(path, 'calib_cam_to_cam.txt'), dataset.get('Calibration', {}))
    except (OSError, ValueError) as error:
        errors.append(str(error))
    if not calibration_file(path, 'calib_velo_to_cam.txt').is_file():
        errors.append('Missing LiDAR calibration: ' + str(path))
    if config.get('Training', {}).get('use_lio_frontend_pose') or dataset.get('use_oxts_pose'):
        if not calibration_file(path, 'calib_imu_to_velo.txt').is_file():
            errors.append('Missing IMU calibration: ' + str(path))
        stamps = path/'oxts/timestamps.txt'
        if not stamps.is_file():
            errors.append('Missing OXTS timestamps: ' + str(stamps))
        elif images and len([s for s in stamps.read_text().splitlines() if s.strip()]) < len(images):
            errors.append('Not enough OXTS timestamps for the full raw drive')
        missing = [str(path/'oxts/data'/(p.stem+'.txt')) for _, p in images
            if not (path/'oxts/data'/(p.stem+'.txt')).is_file()]
        if missing:
            errors.append('Missing {} OXTS packets, e.g. {}'.format(len(missing), missing[0]))
    training = config.get('Training', {})
    dynamic_enabled = bool(training.get('use_dynamic_gaussians', False))
    uses_label_inputs = bool(dataset.get('use_motionbev_dynamic_mask') or training.get('use_sam2_dynamic') or dynamic_enabled)
    if not dynamic_enabled:
        notes.append('Static mapping: MotionBEV label preflight skipped.')
    if uses_label_inputs:
        root = Path(dataset['motionbev_prediction_path'])
        if not root.is_absolute():
            root = ROOT/root
        try:
            folder, token = label_directory(seq, root, motionbev_map or {})
            # A dedicated leaf prevents loose labels at a shared root from
            # overriding the selected sequence in the existing dataset loader.
            dataset.update(motionbev_prediction_path=str(folder.resolve()), motionbev_sequence=token)
            if not dynamic_enabled:
                # Keep per-drive input routing for any configured mask/SAM2
                # consumers, but missing labels must not block this batch run.
                pass
            elif not folder.is_dir():
                errors.append('Missing MotionBEV labels for this sequence: ' + str(folder))
            elif scans:
                invalid = []
                for index, (_, scan) in enumerate(scans):
                    # Match utils.dataset._motionbev_label_candidates exactly.
                    names = ['{:06d}'.format(index), '{:010d}'.format(index), scan.stem]
                    label = next((folder/(s+'.label') for s in dict.fromkeys(names) if (folder/(s+'.label')).is_file()), None)
                    if label is None or not scan.is_file() or scan.stat().st_size % 16 or label.stat().st_size*4 != scan.stat().st_size:
                        invalid.append(index)
                if invalid:
                    errors.append('Missing or misaligned MotionBEV labels: {} frames, first raw UID {}'.format(len(invalid), invalid[0]))
        except (OSError, ValueError) as error:
            errors.append(str(error))
    if seq == '08':
        notes.append('Odometry 08 reference covers raw 1100-5170; processing the full drive.')
    return dict(sequence=seq, drive=drive, config=config, errors=errors, notes=notes,
        raw_frame_count=len(images), input_scope='complete_raw_drive')


def save_json(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temporary.replace(path)


def read_run_progress(log_path, previous=None):
    """Read a bounded log tail and saved image count; never query the SLAM map."""
    log_path = Path(log_path)
    state = dict(phase='starting', processed_frames=None, rendered_images=0,
        last_line='', log_idle_s=0.)
    if previous:
        state.update(previous)
    text = ''
    try:
        with log_path.open('rb') as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(max(0, size-32768))
            text = stream.read(32768).decode('utf8', errors='replace')
        state['log_idle_s'] = max(0., time.time()-log_path.stat().st_mtime)
    except OSError:
        pass
    text = re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', text).replace('\r', '\n')
    lines = [re.sub(r'[\x00-\x08\x0b-\x1f\x7f]', '', line).strip()
        for line in text.splitlines() if line.strip()]
    if lines:
        state['last_line'] = lines[-1][:160]
    counts = [int(x) for x in re.findall(r'\bprocessed=(\d+)', text)]
    counts += [int(x)+1 for x in re.findall(r'\bframe=(\d+)', text)]
    counts += [int(x) for x in re.findall(r'PipelineTiming:\s*role=frontend\s+frames=\d+:(\d+)', text)]
    if state['processed_frames'] is not None:
        counts.append(state['processed_frames'])
    if counts:
        state['processed_frames'] = max(counts)
        if state['phase'] == 'starting':
            state['phase'] = 'processing'
    if 'PipelineWallStats:' in text:
        completed = re.findall(r'"N_frames"\s*:\s*(\d+)', text)
        if completed:
            state['processed_frames'] = int(completed[-1])
        if state['phase'] != 'rendering':
            state['phase'] = 'saving or exiting'
    if 'Eval rendering pose source:' in text:
        state['phase'] = 'rendering'
    # Each batch sequence owns a new results root. Count output images rather
    # than assuming the final evaluator writes a per-frame console message.
    try:
        state['rendered_images'] = sum(1 for folder in (log_path.parent/'results').glob('*/*/render/res')
            for _ in folder.glob('*.png'))
    except OSError:
        pass
    return state


def wait_with_progress(process, log_path, sequence, total_frames, *, interval=30., on_progress=None):
    """A timeout here prints status; it never aborts or skips a running sequence."""
    started = time.monotonic();state = None
    def report():
        nonlocal state
        state = read_run_progress(log_path, state)
        elapsed = time.monotonic()-started
        progress = 'no frame count yet' if state['processed_frames'] is None else 'frames {}/{}'.format(
            min(state['processed_frames'], total_frames) if total_frames else state['processed_frames'],
            total_frames if total_frames else '?')
        print('[{}] {} | {:.1f} min | {} | {} PNGs | log idle {} s'.format(
            sequence, state['phase'], elapsed/60., progress,
            state['rendered_images'], int(state['log_idle_s'])), flush=True)
        if state['last_line']:
            print('[{}] latest: {}'.format(sequence, state['last_line']), flush=True)
        if on_progress:
            on_progress(dict(state, elapsed_s=elapsed, updated_at=now(), pid=process.pid))
    print('[{}] PID={}; update every {:g} s; log: {}'.format(
        sequence, process.pid, interval, log_path), flush=True)
    while True:
        try:
            code = process.wait(timeout=interval)
        except subprocess.TimeoutExpired:
            report()
        else:
            report()
            return code


def stop_process(process):
    def group_alive():
        try:
            os.killpg(process.pid, 0)
            return True
        except ProcessLookupError:
            return False
    for sig, timeout in ((signal.SIGINT, 15), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        process.poll()  # Reap the leader; its workers may still own the group.
        if not group_alive():
            return
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            process.poll()
            if not group_alive():
                return
            time.sleep(.05)


def main(argv=None):
    parser = argparse.ArgumentParser(description=f"{PROJECT_NAME}: {__doc__}",
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Settings file (default: project config.yaml)")
    parser.add_argument("--correction_method", choices=("adaptive_surface_12",),
                        help="Depth correction in the paper profile (default: adaptive_surface_12)")
    parser.add_argument("--sequences", nargs="+", metavar="NN", help="Sequence IDs, e.g. 04 08 (default: run.sequences)")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--gt-root", type=Path)
    parser.add_argument("--motionbev-root", type=Path)
    parser.add_argument("--motionbev-map", type=Path, help="Optional JSON mapping of sequence IDs to label directories")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--cache-root", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dynamic", dest="dynamic", action="store_true", help="Map static and dynamic objects")
    modes.add_argument("--static", dest="dynamic", action="store_false", help="Map the static background only")
    parser.set_defaults(dynamic=None)
    parser.add_argument('--dry-run', action='store_true', help='Validate sensor inputs and write plans without starting SLAM')
    parser.add_argument('--fail-fast', action='store_true', help='Stop on the first unavailable or failed sequence')
    parser.add_argument('--progress-interval', type=float, default=30., help='Progress interval in seconds (default: 30; not a timeout)')
    args = parser.parse_args(argv)
    try:
        if not math.isfinite(args.progress_interval) or args.progress_interval <= 0:
            raise ValueError('--progress-interval must be positive and finite')
        # Both historical paths name recipes, not a second configuration hierarchy.
        # Always dispatch by sequence as in the original dynamic batch runner.
        config_path = args.config.expanduser().resolve()
        if not config_path.exists() and (args.config in PAPER_CONFIGS.values() or
                                         config_path in (ROOT / path for path in PAPER_CONFIGS.values())):
            config_path = DEFAULT_CONFIG
            print(f"Resolving {args.config.name} via {config_path}", flush=True)
        settings = read_settings(config_path)
        selected = normalize_sequences(args.sequences or settings["run"]["sequences"])
        if args.dynamic is not None:
            settings["run"]["dynamic"] = args.dynamic
        paths = settings["paths"]
        for key in ("dataset_root", "gt_root", "motionbev_root", "output_root", "cache_root", "depth_repo", "depth_checkpoint"):
            override = getattr(args, key, None)
            paths[key] = str(override.resolve() if override else (ROOT / Path(paths[key]).expanduser()).resolve())
        mapping = {}
        if args.motionbev_map:
            content = json.loads(args.motionbev_map.read_text())
            if not isinstance(content, dict):
                raise ValueError('Expected a JSON object for --motionbev-map')
            for key, value in content.items():
                key = normalize_sequences([key])[0]
                if key in mapping or not isinstance(value, str):
                    raise ValueError('Duplicate MotionBEV sequence ID or non-string value')
                mapping[key] = value
        output = Path(paths["output_root"])
        if args.output_root is None or output.is_dir():
            output = output / ('batch_kitti_'+datetime.now(SHANGHAI).strftime('%Y-%m-%d-%H-%M-%S-%f'))
        output.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    summary = dict(started_at=now(), config=str(config_path), requested_config=str(args.config),
        python=sys.executable,
        correction_method=args.correction_method or "adaptive_surface_12",
        dataset_root=paths["dataset_root"], sequences=selected, dry_run=args.dry_run,
        dynamic=settings["run"]["dynamic"],
        progress_interval_s=args.progress_interval,
        input_scope='complete_raw_drives; trajectory_reference_only_overlapping_timestamps', runs=[])
    summary_path = output/'summary.json';failed = False;interrupted = False
    def terminated(signum, frame):
        raise KeyboardInterrupt
    previous_sigterm = signal.signal(signal.SIGTERM, terminated)
    print('Batch directory: '+str(output), flush=True)
    save_json(summary_path, summary)
    try:
        for seq in selected:
            profile = "large_map" if seq in LARGE_MAP_SEQUENCES else "standard"
            print(f"[{seq}] Checking inputs ({profile}, {PAPER_CONFIGS[profile].name})...", flush=True)
            try:
                plan = sequence_plan(settings, seq, mapping)
            except (OSError, ValueError, KeyError) as error:
                plan = dict(sequence=seq, drive=SEQUENCES[seq], errors=[str(error)], notes=[],
                    raw_frame_count=None, input_scope='complete_raw_drive')
            entry = {key:value for key, value in plan.items() if key != 'config'}
            entry.update(profile=profile, reference_template=PAPER_CONFIGS[profile].name,
                status='unavailable' if plan['errors'] else 'planned', returncode=None)
            summary['runs'].append(entry)
            if plan['errors']:
                failed = True
                for error in plan['errors']:
                    print('[{}] Unavailable: {}'.format(seq, error), flush=True)
                save_json(summary_path, summary)
                if args.fail_fast:
                    break
                continue
            directory = output/('seq'+seq);directory.mkdir()
            config = plan["config"]
            config["Results"]["save_dir"] = str(directory / "results")
            if args.correction_method is not None:
                config["Backend"]["Mapping"]["monocular_static_depth"]["correction_method"] = args.correction_method
            config_path = directory/'config.yaml'
            config_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
            command = [sys.executable, "-u", str(SLAM_PATH), "--config", str(config_path)]
            entry.update(config=str(config_path), command=command, log=str(directory/'console.log'))
            for note in plan['notes']:
                print('[{}] {}'.format(seq, note), flush=True)
            print('[{}] {}'.format(seq, shlex.join(command)), flush=True)
            save_json(summary_path, summary)
            if args.dry_run:
                continue
            started = time.monotonic();entry.update(status='running', started_at=now())
            save_json(summary_path, summary)
            with Path(entry['log']).open('w') as log:
                process = None
                try:
                    process = subprocess.Popen(command, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    def update_progress(progress):
                        entry['progress'] = progress
                        save_json(summary_path, summary)
                    entry['pid'] = process.pid
                    entry['returncode'] = wait_with_progress(process, Path(entry['log']), seq,
                        plan['raw_frame_count'], interval=args.progress_interval, on_progress=update_progress)
                    entry['status'] = 'completed' if entry['returncode'] == 0 else 'failed'
                except KeyboardInterrupt:
                    interrupted = True
                    entry.update(status='interrupted')
                    if process is not None:
                        stop_process(process)
                    entry.update(status='interrupted', returncode=process.returncode if process else None)
                except OSError as error:
                    entry.update(status='failed', error=str(error))
                finally:
                    # A crashed main process can leave CUDA/SAM/backend workers
                    # alive. Clean that group before launching the next drive.
                    if process is not None:
                        stop_process(process)
            entry.update(finished_at=now(), wall_s=time.monotonic()-started)
            failed |= entry['status'] != 'completed'
            print('[{}] {}, log: {}'.format(seq, entry['status'], entry['log']), flush=True)
            save_json(summary_path, summary)
            if interrupted or (failed and args.fail_fast):
                break
    except KeyboardInterrupt:
        interrupted = True
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        summary.update(finished_at=now(), status='interrupted' if interrupted else 'failed' if failed else 'dry_run' if args.dry_run else 'completed')
        save_json(summary_path, summary)
    print('Batch {}; summary: {}'.format(summary['status'], summary_path), flush=True)
    return 130 if interrupted else 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
