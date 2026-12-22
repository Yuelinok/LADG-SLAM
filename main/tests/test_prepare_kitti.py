"""Synthetic raw drives only; no CUDA, network access or installed datasets."""
from contextlib import redirect_stdout
from datetime import datetime, timedelta
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import prepare_kitti as prepare
from scripts import run_kitti_sequences as runner


class PrepareKittiTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.raw = self.base / "raw"
        self.output = self.base / "prepared"
        self.poses = self.base / "poses"
        self.poses.mkdir()
        self.drive = self.raw / "2011_09_30" / runner.SEQUENCES["04"]
        self.calib = self.drive.parent / "calib_cam_to_cam.txt"

    def make_drive(self, count=2):
        for sensor, suffix, fraction in (
            ("image_02", ".png", "347599616"),
            ("velodyne_points", ".bin", "349304064"),
            ("oxts", ".txt", "354663513"),
        ):
            folder = self.drive / sensor
            (folder / "data").mkdir(parents=True)
            stamps = []
            for uid in range(count):
                instant = datetime(2011, 9, 30, 11, 50, 40) + timedelta(seconds=uid)
                stamps.append(f"{instant}.{fraction}\n")
                (folder / "data" / f"{uid:010d}{suffix}").touch()
            (folder / "timestamps.txt").write_text("".join(stamps))
        self.calib.write_text(
            "P_rect_00: 100 0 0 1 0 100 0 0 0 0 1 0\n"
            "P_rect_02: 100 0 0 6 0 100 0 10 0 0 1 0\n"
            "S_rect_02: 1241 376\n"
        )
        (self.drive.parent / "calib_velo_to_cam.txt").touch()
        (self.drive.parent / "calib_imu_to_velo.txt").touch()

    def run_cli(self, *args):
        with redirect_stdout(io.StringIO()):
            result = prepare.main(["--dataset-root", str(self.raw), "--sequences", "04",
                                   *map(str, args)])
        self.assertEqual(result, 0)

    def test_indices_use_independent_clocks_and_never_overwrite(self):
        self.make_drive()
        self.run_cli()
        rgb = self.drive / "image_02/rgb.txt"
        lidar = self.drive / "velodyne_points/lidar.txt"
        self.assertEqual(rgb.read_text().splitlines()[0], "1317383440.347600 data/0000000000.png")
        self.assertEqual(lidar.read_text().splitlines()[0], "1317383440.349304 data/0000000000.bin")
        rgb.write_text("# Existing manifest\n" + rgb.read_text())
        original = rgb.read_bytes()
        self.run_cli()
        self.assertEqual(rgb.read_bytes(), original)
        self.assertEqual(len(runner.read_index(lidar)), 2)

    def test_external_root_keeps_full_raw_and_cam0_world_frame(self):
        self.make_drive(279)
        pose = np.eye(4)[:3]
        turned = np.array([[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3]])
        rows = np.tile(pose.reshape(12), (271, 1))
        rows[1] = turned.reshape(12)
        np.savetxt(self.poses / "04.txt", rows)
        gt_dir = self.base / "reference"
        flags = ("--output-root", self.output, "--poses-root", self.poses, "--gt-root", gt_dir)
        self.run_cli(*flags)
        drive = runner.resolve_drive(self.output, runner.SEQUENCES["04"])
        images = runner.read_index(drive / "image_02/rgb.txt")
        self.assertEqual(len(images), 279)
        self.assertTrue(images[-1][1].samefile(self.drive / "image_02/data/0000000278.png"))
        self.assertTrue((drive / "oxts").samefile(self.drive / "oxts"))
        self.assertTrue((drive / "calib_cam_to_cam.txt").samefile(self.calib))
        self.assertFalse((self.drive / "image_02/rgb.txt").exists())
        self.assertFalse((self.drive / "velodyne_points/lidar.txt").exists())
        reference = gt_dir / (runner.SEQUENCES["04"] + "_Ours.txt")
        self.assertEqual(reference.read_text().split()[0], "1317383440.347599616")
        result = np.loadtxt(reference)
        self.assertEqual(result.shape, (271, 8))
        np.testing.assert_allclose(result[0, 1:], [-0.05, -0.1, 0, 0, 0, 0, 1])
        np.testing.assert_allclose(result[1, 1:], [1.1, 1.95, 3, 0, 0, 2**-0.5, 2**-0.5])
        original = reference.read_bytes()
        self.run_cli(*flags, "--gt-clock", "oxts")
        self.assertEqual(reference.read_bytes(), original)
        self.run_cli(*flags[:-1], self.base / "imu", "--gt-clock", "oxts")
        imu_reference = self.base / "imu" / reference.name
        self.assertEqual(imu_reference.read_text().split()[0], "1317383440.354663")

    def test_odometry_08_begins_at_raw_1100_and_stops_at_5170(self):
        self.assertEqual(prepare.RAW_RANGES.keys(), runner.SEQUENCES.keys())
        self.make_drive()
        stamps = [f"{1317385576 + uid}.107650048" for uid in range(5177)]
        path = self.poses / "08.txt"
        np.savetxt(path, np.tile(np.eye(4)[:3].reshape(12), (4071, 1)))
        result = prepare.reference_text("08", self.poses, self.calib, stamps).splitlines()
        self.assertEqual(len(result), 4071)
        self.assertEqual(result[0].split()[0], "1317386676.107650048")
        self.assertEqual(result[-1].split()[0], stamps[5170])
        with self.assertRaisesRegex(ValueError, "through 5170"):
            prepare.reference_text("08", self.poses, self.calib, stamps[:5170])
        np.savetxt(path, np.eye(4)[:3].reshape(1, 12))
        with self.assertRaisesRegex(ValueError, "4071"):
            prepare.reference_text("08", self.poses, self.calib, stamps)

    def test_invalid_poses_and_frame_gaps_do_not_publish_files(self):
        self.make_drive(271)
        np.savetxt(self.poses / "04.txt", np.zeros((271, 12)))
        with self.assertRaisesRegex(ValueError, "rotation"):
            prepare.prepare_sequence("04", self.raw, poses_root=self.poses)
        self.assertFalse((self.drive / "image_02/rgb.txt").exists())
        scan = self.drive / "velodyne_points/data/0000000001.bin"
        scan.rename(scan.with_name("0000000300.bin"))
        with self.assertRaisesRegex(ValueError, "contiguous"):
            prepare.prepare_sequence("04", self.raw)
        self.assertFalse((self.drive / "image_02/rgb.txt").exists())

    def test_invalid_timestamp_is_not_silently_dropped(self):
        stamps = self.base / "timestamps.txt"
        for data in ("bad timestamp\n", "2011-09-30 11:50:40.123456789\n" * 2):
            with self.subTest(data=data), self.assertRaises(ValueError):
                stamps.write_text(data)
                prepare.timestamps(stamps)


if __name__ == "__main__":
    unittest.main()
