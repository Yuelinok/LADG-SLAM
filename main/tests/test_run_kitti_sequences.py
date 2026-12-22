"""Profile selection, path isolation and worker snapshots without Torch or a GPU."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import yaml

from scripts import run_kitti_sequences as batch
from utils.config_utils import build_config, load_config, read_settings


DRIVES = batch.SEQUENCES


def make_drive(root, sequence, layout="nested", *, fx=718.856, fy=719.125,
               cx=607.1928, cy=185.2157, width=1241, height=376):
    drive = DRIVES[sequence]
    date = drive[:10]
    if layout == "nested":
        path = root / drive / date / drive
    elif layout == "date":
        path = root / date / drive
    elif layout == "flat":
        path = root / drive
    else:
        raise ValueError(layout)
    for sensor in ("image_02", "velodyne_points", "oxts"):
        (path / sensor / "data").mkdir(parents=True)
        (path / sensor / "timestamps.txt").write_text(
            "2011-10-03 12:00:00.000000000\n", encoding="utf8")
    (path / "image_02/data/0000000000.png").write_bytes(b"fixture image bytes")
    (path / "image_02/rgb.txt").write_text(
        "1317643200.0 data/0000000000.png\n", encoding="utf8")
    (path / "image_02/groundtruth.txt").write_text(
        "1317643200.0 0 0 0 0 0 0 1\n", encoding="utf8")
    (path / "velodyne_points/data/0000000000.bin").write_bytes(bytes(16))
    (path / "velodyne_points/lidar.txt").write_text(
        "1317643200.0 data/0000000000.bin\n", encoding="utf8")
    (path / "oxts/data/0000000000.txt").write_text(
        " ".join(["0"] * 30) + "\n", encoding="utf8")
    (path / "calib_cam_to_cam.txt").write_text(
        "P_rect_00: 500 0 100 0 0 500 100 0 0 0 1 0\n"
        "S_rect_00: 640 480\n"
        "P_rect_02: %s 0 %s 40 0 %s %s 0 0 0 1 0\n"
        "S_rect_02: %s %s\n"
        "R_rect_00: 1 0 0 0 1 0 0 0 1\n"
        % (fx, cx, fy, cy, width, height), encoding="utf8")
    (path / "calib_velo_to_cam.txt").write_text(
        "R: 1 0 0 0 1 0 0 0 1\nT: 0 0 0\n", encoding="utf8")
    (path / "calib_imu_to_velo.txt").write_text("R: 1 0 0 0 1 0 0 0 1\nT: 0 0 0\n")
    return path


class SequencePlanTests(unittest.TestCase):
    def test_sequences_are_validated_and_deduplicated_in_input_order(self):
        self.assertEqual(batch.normalize_sequences(["8", "02", "08", "05"]),
                         ["08", "02", "05"])
        supported = ["00", "01", "02", "04", "05", "06", "07", "08", "09", "10"]
        self.assertEqual(list(batch.SEQUENCES), supported)
        self.assertEqual(batch.normalize_sequences([str(int(x)) for x in supported]), supported)
        for invalid in (["03"], ["3"], ["11"], ["-1"], ["05", "x"], ["0.5"]):
            with self.subTest(invalid=invalid), self.assertRaises((ValueError, SystemExit)):
                batch.normalize_sequences(invalid)

    def test_drive_resolution_supports_all_documented_layouts(self):
        for layout in ("nested", "date", "flat"):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                expected = make_drive(root, "00", layout)
                self.assertEqual(Path(batch.resolve_drive(root, DRIVES["00"])), expected)

    def test_all_sequences_route_by_id_in_both_modes(self):
        settings = read_settings(batch.DEFAULT_CONFIG)
        for dynamic in (False, True):
            settings["run"]["dynamic"] = dynamic
            for seq in DRIVES:
                with self.subTest(seq=seq, dynamic=dynamic):
                    cfg = build_config(settings, seq)
                    large = seq in {"00", "02", "08"}
                    training = cfg["Training"]
                    self.assertTrue(training["use_lio_frontend_pose"])
                    self.assertTrue(training["use_loop_closure"])
                    self.assertTrue(training["use_sam2_dynamic"])
                    self.assertTrue(cfg["Dataset"]["use_motionbev_dynamic_mask"])
                    self.assertEqual(training["use_dynamic_gaussians"], dynamic)
                    self.assertEqual(cfg["Backend"]["type"], "gaussian_mapping")
                    mapping = cfg["Backend"]["Mapping"]
                    self.assertEqual(mapping["nonkeyframe_sample_count"], 50)
                    self.assertTrue(mapping["use_reconstruction_mask"])
                    self.assertFalse(mapping["use_pose_ba"])
                    self.assertTrue(cfg["pipeline_params"]["calibrated_pixel_centers"])
                    self.assertTrue(mapping["use_vcp"])
                    self.assertEqual(mapping["vcp_mode"], "validated_low_contribution")
                    self.assertEqual(mapping["vcp_every_keyframes"], 30)
                    self.assertEqual(mapping["online_sky_cleanup"].get("top_gap_prune_delay_mono_keyframes"),
                                     75 if seq == "01" else None)
                    self.assertEqual(cfg["pipeline_params"].get("native_rasterizer_variant"),
                                     "large_map_far150" if large else None)
                    self.assertEqual(cfg["Results"].get("release_backend_before_final_render", False), large)
                    expected = [{"max_points": 1250000, "keyframe": 50}, {"keyframe": 64}] if large else []
                    self.assertEqual(training["dynamic_mapping_budget_levels"], expected)
                    training["dynamic_mapping_budget_levels"].append({"keyframe": 99})

    def test_dry_run_uses_a_renamed_config_and_produces_independent_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = read_settings(batch.DEFAULT_CONFIG)
            settings["paths"].update(dataset_root=tmp, motionbev_root=tmp, gt_root=tmp)
            settings["tracking"]["kf_interval"] = 7
            path = root / "renamed.yaml"
            path.write_text(yaml.safe_dump(settings))
            for seq in ("04", "08"):
                make_drive(root, seq)
                labels = root / "sequences" / seq / "predictions"
                labels.mkdir(parents=True)
                (labels / "000000.label").write_bytes(bytes(4))
            reference = root / (DRIVES["08"] + "_Ours.txt")
            reference.touch()
            for mode in ("dynamic", "static"):
                folder = root / mode
                with redirect_stdout(io.StringIO()):
                    code = batch.main(["--config", str(path), "--sequences", "08", "04",
                                       "--" + mode, "--output-root", str(folder), "--dry-run"])
                self.assertEqual(code, 0)
                summary = json.loads((folder / "summary.json").read_text())
                self.assertEqual([r["profile"] for r in summary["runs"]], ["large_map", "standard"])
                for seq in ("04", "08"):
                    config = load_config(folder / ("seq" + seq) / "config.yaml")
                    self.assertNotIn("inherit_from", config)
                    self.assertNotIn("kitti_drive_overrides", config)
                    self.assertEqual(config["Training"]["kf_interval"], 7)
                    self.assertEqual(config["Dataset"]["Calibration"]["fx"], 718.856)
                    self.assertEqual(config["Dataset"]["motionbev_sequence"], seq)
                    self.assertEqual(config["Training"]["use_dynamic_gaussians"], mode == "dynamic")
                    self.assertEqual(config["Results"]["trajectory_reference_path"],
                                     str(reference) if seq == "08" else None)

    def test_reject_duplicate_or_unknown_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "user.yaml"
            original = batch.DEFAULT_CONFIG.read_text()
            for extra in ("run: {}", "extra: true"):
                path.write_text(original + "\n" + extra + "\n")
                with self.assertRaises(ValueError):
                    read_settings(path)

    def test_ambiguous_raw_id_is_never_shared_between_drives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sequences/27/predictions").mkdir(parents=True)
            self.assertEqual(batch.label_directory("07", root, {})[1], "27")
            self.assertNotEqual(batch.label_directory("00", root, {})[1], "27")

    def test_invalid_budgets_are_rejected_before_launch(self):
        settings = read_settings(batch.DEFAULT_CONFIG)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "user.yaml"
            for field, value in (("sam2_window_frames", 1), ("sam2_max_objects", 9),
                                 ("dynamic_mapping_extra_iterations", 257)):
                with self.subTest(field=field):
                    changed = dict(settings, dynamic=dict(settings["dynamic"], **{field: value}))
                    path.write_text(yaml.safe_dump(changed))
                    with self.assertRaisesRegex(ValueError, field):
                        read_settings(path)

    def test_window_must_hold_initial_keyframes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "user.yaml"
            settings = read_settings(batch.DEFAULT_CONFIG)
            settings["tracking"]["window_size"] = 3
            path.write_text(yaml.safe_dump(settings))
            with self.assertRaisesRegex(ValueError, "window_size"):
                read_settings(path)

    def test_paper_commands_select_their_respective_templates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seq in DRIVES:
                make_drive(root, seq)
                folder = root / "sequences" / seq / "predictions"
                folder.mkdir(parents=True)
                (folder / "000000.label").write_bytes(bytes(4))
            commands = (
                ("drive_0113_dynamic_fast_kitti08.yaml", ["00", "02", "08"]),
                ("drive_0113_dynamic_fast_kitti.yaml", ["01", "04", "05", "06", "07", "09", "10"]),
            )
            for template, group in commands:
                requested = "configs/mono/kitti/" + template
                output = root / ("out-" + group[0])
                with redirect_stdout(io.StringIO()):
                    code = batch.main([
                        "--config", requested,
                        "--sequences", *group, "--correction_method", "adaptive_surface_12", "--dynamic",
                        "--dataset-root", tmp, "--gt-root", tmp, "--motionbev-root", tmp,
                        "--output-root", str(output), "--dry-run",
                    ])
                self.assertEqual(code, 0)
                summary = json.loads((output / "summary.json").read_text())
                self.assertEqual(summary["sequences"], group)
                self.assertEqual(summary["requested_config"], requested)
                self.assertEqual({r["reference_template"] for r in summary["runs"]}, {template})
                for seq in group:
                    cfg = load_config(output / ("seq" + seq) / "config.yaml")
                    self.assertTrue(cfg["Training"]["use_dynamic_gaussians"])
                    self.assertEqual(cfg["Dataset"]["motionbev_sequence"], seq)
                    depth = cfg["Backend"]["Mapping"]["monocular_static_depth"]
                    self.assertEqual(depth["correction_method"], "adaptive_surface_12")
                    self.assertEqual(depth["surface_rank_policy"], "upper_tile")
                    self.assertEqual("native_rasterizer_variant" in cfg["pipeline_params"],
                                     seq in ("00", "02", "08"))

    def test_pre_rename_snapshot_preserves_mapping_settings(self):
        original = {
            "Dataset": {"dataset_path": "data/kitti/04/image_02"},
            "Backend": {"type": "gaussian_lic", "GaussianLIC": {"nonkeyframe_sample_count": 19}},
            "Training": {
                "use_lio_frontend_pose": True,
                "use_gaussian_lic_local_training": True,
                "gaussian_lic_gpu_history_view_cache_large_map_size": 17,
                "gaussian_lic_mapping_timing_sync": False,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp) / "config.yaml"
            snapshot.write_text(yaml.safe_dump(original))
            loaded = load_config(snapshot)
            self.assertEqual(loaded["Backend"], {"type": "gaussian_mapping",
                                                "Mapping": {"nonkeyframe_sample_count": 19}})
            self.assertTrue(loaded["Training"]["use_mapping_local_training"])
            self.assertEqual(loaded["Training"]["mapping_gpu_history_view_cache_large_map_size"], 17)
            self.assertFalse(loaded["Training"]["mapping_timing_sync"])
            self.assertEqual(yaml.safe_load(snapshot.read_text()), original)
            original["Training"]["mapping_gpu_history_view_cache_large_map_size"] = 32
            snapshot.write_text(yaml.safe_dump(original))
            with self.assertRaisesRegex(ValueError, "Conflicting mapping settings"):
                load_config(snapshot)

    def test_legacy_snapshot_preserves_nondefault_values_and_rejects_conflicts(self):
        training = {"use_lio_frontend_pose": True, "lidar_kiss_icp_max_iterations": 7,
                    "lidar_kiss_icp_fixed_threshold": 0.7, "lidar_kiss_icp_kernel_scale": 1.5,
                    "use_lio_patchworkpp_ground_source": False,
                    "use_lio_patchworkpp_ground_local_map": False,
                    "lidar_icp_patchworkpp_ground_source": False, "lio_patchworkpp_num_rings": 9}
        pipeline = {"gggs_kernel_size": 0.3, "gggs_require_depth": False,
                    "gggs_calibrated_pixel_centers": False, "native_rasterizer_variant": "kitti08_far150"}
        mapping = {"use_monogs_reconstruction_mask": False}
        original = {"Dataset": {"dataset_path": "data/kitti/08/image_02"}, "Training": training,
                    "Backend": {"type": "gaussian_mapping", "Mapping": mapping}, "pipeline_params": pipeline}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text(yaml.safe_dump(original))
            loaded = load_config(path)
            self.assertEqual(loaded["Training"], {
                "use_lio_frontend_pose": True, "robust_icp_max_iterations": 7,
                "robust_icp_fixed_threshold": 0.7, "robust_icp_kernel_scale": 1.5,
                "use_lio_polar_ground_source": False, "use_lio_polar_ground_local_map": False,
                "lidar_icp_polar_ground_source": False, "lio_ground_num_rings": 9})
            self.assertEqual(loaded["pipeline_params"], {
                "rasterizer_kernel_size": 0.3, "rasterizer_require_depth": False,
                "calibrated_pixel_centers": False, "native_rasterizer_variant": "large_map_far150"})
            self.assertEqual(loaded["Backend"]["Mapping"], {"use_reconstruction_mask": False})
            self.assertEqual(yaml.safe_load(path.read_text()), original)
            for section, key, value in ((training, "robust_icp_max_iterations", 12),
                                        (training, "lio_ground_num_rings", 20),
                                        (pipeline, "calibrated_pixel_centers", True),
                                        (mapping, "use_reconstruction_mask", True)):
                with self.subTest(key=key):
                    section[key] = value
                    path.write_text(yaml.safe_dump(original))
                    with self.assertRaisesRegex(ValueError, key):
                        load_config(path)
                    del section[key]

    def test_pruning_settings_in_both_snapshot_formats(self):
        for section in ("GaussianLIC", "Mapping"):
            with self.subTest(section=section), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "config.yaml"
                options = {"use_fastgs_vcp": True, "fastgs_vcp_mode": "validated_low_contribution",
                           "fastgs_vcp_every_keyframes": 17, "fastgs_vcp_max_candidates": 123}
                snapshot = {"Dataset": {"dataset_path": "data/kitti/04/image_02"},
                            "Training": {"use_lio_frontend_pose": True},
                            "Backend": {"type": "gaussian_mapping", section: options}}
                path.write_text(yaml.safe_dump(snapshot))
                params = load_config(path)['Backend']['Mapping']
                self.assertTrue(params["use_vcp"])
                self.assertEqual(params["vcp_mode"], "validated_low_contribution")
                self.assertEqual(params["vcp_every_keyframes"], 17)
                self.assertEqual(params["vcp_max_candidates"], 123)
                options["vcp_every_keyframes"] = 30
                path.write_text(yaml.safe_dump(snapshot))
                with self.assertRaisesRegex(ValueError, "Conflicting mapping settings"):
                    load_config(path)
