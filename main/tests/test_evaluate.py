"""CPU-only fixtures for the persisted KITTI report contract."""

import csv
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from scripts import evaluate


class SavedBatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.batch = Path(tmp.name) / "moved"
        self.run = dict(sequence="08", drive="2011_09_30_drive_0028_sync", status="completed",
                        returncode=0, wall_s=8.7, raw_frame_count=6, log="/old/host/console.log")
        self.summary = dict(sequences=["08"], dynamic=True, runs=[self.run], status="completed")
        self.directory = self.batch / "seq08/results/2011_09_30_drive_0028_sync_image_02/run"
        self.scores = self.directory / "psnr/before_opt"
        self.scores.mkdir(parents=True)
        self.images = self.directory / "render/res"
        self.images.mkdir(parents=True)
        self.stats = dict(N_frames=6, fps=2.0, processing_wall_s=3.0,
                          excludes_final_render_and_shutdown=True)
        self.trajectory = (
            "Eval: Final trajectory accuracy\n"
            "  gt_path=/original/path/trajectory.txt\n"
            "  alignment=sim3\n"
            "  max_time_diff_s=0.1\n"
            "  keyframes matched=3/4 ate_rmse_m=0.258123 ate_mean_m=0.123456 ate_max_m=0.431269 scale=1.000234\n"
            "  all_frames matched=4/6 ate_rmse_m=0.142843 ate_mean_m=0.112345 ate_max_m=0.325812 scale=0.997654\n\n")
        self.resources = (
            "row_type,frame_idx,timestamp,gpu_memory_used_gb,gpu_resident_gaussian_count_k\n"
            "keyframe,0,0,5.000000,100.000\n"
            "keyframe,2,2,7.123456,123.000\n"
            "keyframe,4,4,6.900000,151.145\n"
            "keyframe,5,5,6.800000,141.060\n"
            "peak,,,7.123456,151.145\n")
        self.result = dict(mean_psnr=21.07452, mean_ssim=0.71234, mean_lpips=0.3115,
                           mean_sam2_non_sky_psnr=22.1129, mean_sam2_non_sky_ssim=0.742,
                           mean_sam2_non_sky_lpips=0.293, sam2_non_sky_frame_count=6,
                           selected_frame_count=6, eval_frame_count=6, frame_population_complete=True,
                           empty_render_frame_count=0, render_failure_frame_count=0,
                           excluded_frame_count=0, eval_mode="full_masked", keyframes_only=False)
        self.frames = [dict(frame_uid=i, timestamp=float(i), render_status="rendered",
                            metrics_scored=True, background_fallback=False,
                            sam2_non_sky_psnr=22.1129, sam2_non_sky_ssim=0.742,
                            sam2_non_sky_lpips=0.293) for i in range(6)]
        for frame in self.frames:
            (self.images / f"{frame['timestamp']:.6f}.png").write_bytes(b"preview")
        self.done = "SLAM: Done.\n\n"

    def save(self):
        summary_path = self.batch / "summary.json"
        summary_path.write_text(json.dumps(self.summary))
        (self.directory / "keyframe_resources.csv").write_text(self.resources)
        (self.directory / "terminal_summary.txt").write_text(
            "PipelineWallStats: " + json.dumps(self.stats) + "\n\n" + self.trajectory
            + "Eval: Render eval:\n  mean psnr: 100.0\n\n" + self.done)
        (self.scores / "final_result.json").write_text(json.dumps(self.result))
        (self.scores / "frame_population.jsonl").write_text(
            "".join(json.dumps(frame) + "\n" for frame in self.frames))
        return summary_path

    def test_relocated_results_gt_subset_and_two_native_masks(self):
        summary = self.save()
        csv_path = self.batch / "table.csv"
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(io.StringIO()):
            self.assertEqual(evaluate.main([str(self.batch)]), 0)
            self.assertEqual(evaluate.main([str(summary), "--csv", str(csv_path)]), 0)
        self.assertIn("0.258123 / 0.431269 (3/4)", output.getvalue())
        self.assertIn("0.142843 / 0.325812 (4/6)", output.getvalue())
        with csv_path.open() as stream:
            row, = csv.DictReader(stream)
        self.assertEqual(row["status"], "PASS")
        self.assertEqual(row["kf_sim3_ate_max_m"], "0.431269")
        self.assertEqual(row["dense_sim3_ate_max_m"], "0.325812")
        self.assertEqual(row["kf_peak_gpu_memory_gb"], "7.123456")
        self.assertEqual(row["kf_peak_gpu_resident_gaussians_k"], "151.145")
        self.assertEqual(row["processing_fps"], "2.0")
        self.assertEqual(row["wall_s"], "8.7")
        self.assertEqual(row["full_masked_psnr_db"], "21.07452")
        self.assertEqual(row["sam2_non_sky_psnr_db"], "22.1129")
        self.assertEqual(row["sam2_non_sky_ssim"], "0.742")
        self.assertEqual(row["sam2_non_sky_lpips"], "0.293")

    def test_unreported_max_or_missing_resource_peak_is_unverified(self):
        self.trajectory = self.trajectory.replace("ate_max_m=0.431269", "")
        rows, code = evaluate.evaluate(self.save())
        self.assertEqual(code, 2)
        self.assertNotIn("kf_sim3_ate_max_m", rows[0])
        self.assertEqual(rows[0]["dense_sim3_ate_max_m"], 0.325812)
        self.trajectory = self.trajectory.replace("ate_mean_m=0.123456", "ate_max_m=0.431269")
        original = self.resources
        for resource in (original.split("peak,")[0], original.replace("peak,,,7.123456", "peak,,,"),
                         original.replace("6.900000", "")):
            with self.subTest(resource=resource):
                self.resources = resource
                rows, code = evaluate.evaluate(self.save())
                self.assertEqual(code, 2)
                self.assertNotIn("kf_peak_gpu_memory_gb", rows[0])
                self.assertIn("full_masked_psnr_db", rows[0])
        (self.directory / "keyframe_resources.csv").unlink()
        self.assertEqual(evaluate.evaluate(self.batch)[1], 2)

    def test_resource_peak_is_verified_against_all_samples(self):
        original = self.resources
        for peak in ("peak,,,6.800000,151.145", "peak,,,7.123456,141.060", "peak,,,NaN,151.145"):
            with self.subTest(peak=peak):
                self.resources = original.replace("peak,,,7.123456,151.145", peak)
                rows, code = evaluate.evaluate(self.save())
                self.assertEqual(code, 1)
                self.assertNotIn("kf_peak_gpu_memory_gb", rows[0])

    def test_merge_disjoint_batches_sorted_and_reject_mode_or_sequence_conflicts(self):
        first = self.save()
        second = self.batch.parent / "second"
        drive = "2011_09_30_drive_0016_sync"
        shutil.copytree(self.directory, second / "seq04/results" / (drive + "_image_02") / "run")
        summary = second / "summary.json"
        data = dict(self.summary, sequences=["04"], runs=[dict(self.run, sequence="04", drive=drive)])
        summary.write_text(json.dumps(data))
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(io.StringIO()):
            self.assertEqual(evaluate.main([str(first), str(second)]), 0)
        self.assertLess(output.getvalue().index("| 04 |"), output.getvalue().index("| 08 |"))
        with self.assertRaisesRegex(ValueError, "duplicate sequences"):
            evaluate.evaluate(first, self.batch)
        summary.write_text(json.dumps(dict(data, dynamic=False)))
        with self.assertRaisesRegex(ValueError, "static and dynamic"):
            evaluate.evaluate(first, second)
        data["runs"][0]["returncode"] = 1
        summary.write_text(json.dumps(data))
        self.summary.update(dry_run=True)
        self.assertEqual(evaluate.evaluate(self.save(), second)[1], 1)

    def test_missing_gt_or_other_alignment_does_not_invent_sim3_ate(self):
        for trajectory in ("", self.trajectory.replace("sim3", "se3"),
                           "Eval: Final trajectory accuracy\n  ate_rmse_m=N/A reason=no matching GT configured\n"):
            with self.subTest(trajectory=trajectory):
                self.trajectory = trajectory
                rows, code = evaluate.evaluate(self.save())
                self.assertEqual(code, 2)
                self.assertEqual(rows[0]["status"], "UNVERIFIED")
                self.assertNotIn("kf_sim3_ate_rmse_m", rows[0])
                self.assertEqual(rows[0]["full_masked_psnr_db"], self.result["mean_psnr"])

    def test_failed_exit_discards_stale_metrics_and_reports_unstarted_sequence(self):
        self.summary.update(status="failed", sequences=["08", "04"])
        self.run.update(returncode=1)
        rows, code = evaluate.evaluate(self.save())
        self.assertEqual(code, 1)
        self.assertEqual([r["status"] for r in rows], ["FAILED", "UNVERIFIED"])
        self.assertNotIn("full_masked_psnr_db", rows[0])

    def test_failures_and_population_mismatch_are_not_published(self):
        for target, field, value in (
                (self.run, "status", "failed"), (self.stats, "N_frames", 5),
                (self.stats, "fps", 3.0), (self.frames[2], "frame_uid", 1),
                (self.frames[2], "render_status", "empty_map"), (self.frames[3], "metrics_scored", False),
                (self.frames[0], "sam2_non_sky_psnr", 0.0),
                (self.result, "mean_ssim", float("nan")), (self.result, "render_failure_frame_count", 1),
                (self.result, "empty_render_frame_count", 1), (self.result, "selected_frame_count", 5),
                (self.result, "sam2_non_sky_frame_count", 5), (self.result, "eval_frame_count", 5)):
            with self.subTest(field=field):
                previous = target[field]
                target[field] = value
                rows, code = evaluate.evaluate(self.save())
                target[field] = previous
                self.assertEqual(code, 1)
                self.assertEqual(rows[0]["status"], "FAILED")
                self.assertNotIn("full_masked_psnr_db", rows[0])

    def test_legacy_completion_marker_must_still_be_the_final_line(self):
        self.done = "MonoGS: Done.\n\n"
        self.assertEqual(evaluate.evaluate(self.save())[1], 0)
        for marker in ("MonoGS: Done.", "SLAM: Done."):
            with self.subTest(marker=marker):
                self.done = marker + "\nSLAM: Failed: backend exited with code 1\n"
                self.assertEqual(evaluate.evaluate(self.save())[1], 2)

    def test_wrong_image_with_same_count_and_incomplete_runs(self):
        self.done = ""
        self.assertEqual(evaluate.evaluate(self.save())[1], 2)
        self.done = "SLAM: Done."
        (self.images / "1.000000.png").rename(self.images / "11.000000.png")
        self.assertEqual(evaluate.evaluate(self.save())[1], 1)
        self.summary.update(dry_run=True)
        self.assertEqual(evaluate.evaluate(self.save())[1], 2)

    def test_missing_evidence_does_not_hide_other_completed_sequences(self):
        self.summary["sequences"].append("04")
        self.summary["runs"].append(dict(self.run, sequence="04"))
        rows, code = evaluate.evaluate(self.save())
        self.assertEqual(code, 2)
        self.assertEqual([r["status"] for r in rows], ["PASS", "UNVERIFIED"])


if __name__ == "__main__":
    unittest.main()
