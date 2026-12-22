import copy
from utils.output_utils import atomic_copy_file, atomic_write_text
import json
import os
from pathlib import Path

import cv2
import evo
import lpips
import numpy as np
import torch
from evo.core import metrics, sync, trajectory
from evo.core.metrics import PoseRelation, Unit
from evo.core.trajectory import PosePath3D, PoseTrajectory3D
from evo.tools import plot
from evo.tools.plot import PlotMode
from evo.tools.settings import SETTINGS
from matplotlib import pyplot as plt

import wandb
from gaussian_splatting.gaussian_renderer import render
from gaussian_splatting.utils.loss_utils import create_window
from gaussian_splatting.utils.system_utils import mkdir_p
from utils.logging_utils import Log
from utils.multiprocessing_utils import clone_obj, move_obj_to_device
from utils.render_metrics import (
    load_lidar_eval_mask,
    masked_psnr,
    sam2_sky_mask_directory,
    select_render_eval_frame_ids,
)
from utils.terminal_summary import append_terminal_summary


def _init_spatial_lpips_model(device):
    # A CUDA failure does not mean that the shared Torch Hub cache is corrupt.
    return lpips.LPIPS(net="alex", spatial=True).to(device).eval()


def _rotation_matrix_to_quaternion_xyzw(rotation):
    rotation = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(rotation))
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        qw = 0.25 * s
        qx = (rotation[2, 1] - rotation[1, 2]) / s
        qy = (rotation[0, 2] - rotation[2, 0]) / s
        qz = (rotation[1, 0] - rotation[0, 1]) / s
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        s = 2.0 * np.sqrt(max(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2], 1e-12))
        qw = (rotation[2, 1] - rotation[1, 2]) / s
        qx = 0.25 * s
        qy = (rotation[0, 1] + rotation[1, 0]) / s
        qz = (rotation[0, 2] + rotation[2, 0]) / s
    elif rotation[1, 1] > rotation[2, 2]:
        s = 2.0 * np.sqrt(max(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2], 1e-12))
        qw = (rotation[0, 2] - rotation[2, 0]) / s
        qx = (rotation[0, 1] + rotation[1, 0]) / s
        qy = 0.25 * s
        qz = (rotation[1, 2] + rotation[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(max(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1], 1e-12))
        qw = (rotation[1, 0] - rotation[0, 1]) / s
        qx = (rotation[0, 2] + rotation[2, 0]) / s
        qy = (rotation[1, 2] + rotation[2, 1]) / s
        qz = 0.25 * s

    quat = np.array([qx, qy, qz, qw], dtype=np.float64)
    quat /= max(np.linalg.norm(quat), 1e-12)
    return quat


def _frame_timestamp_str(frame):
    timestamp = float(getattr(frame, "timestamp", float(frame.uid)))
    return f"{timestamp:.6f}"


def _save_chw_rgb_image(image, output_path):
    array = (
        image.detach()
        .clamp(0.0, 1.0)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
        * 255.0
    ).astype(np.uint8)
    cv2.imwrite(output_path, cv2.cvtColor(array, cv2.COLOR_RGB2BGR))


def _save_mask_image(mask, output_path):
    mask_uint8 = (
        mask.detach().squeeze(0).clamp(0.0, 1.0).cpu().numpy() * 255.0
    ).astype(np.uint8)
    cv2.imwrite(output_path, mask_uint8)


def _save_side_by_side_image(left_image, right_image, output_path):
    left = (
        left_image.detach()
        .clamp(0.0, 1.0)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
        * 255.0
    ).astype(np.uint8)
    right = (
        right_image.detach()
        .clamp(0.0, 1.0)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
        * 255.0
    ).astype(np.uint8)
    combined = np.concatenate([left, right], axis=1)
    cv2.imwrite(output_path, cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))


def _tum_trajectory_lines(frames, frame_ids):
    lines = []
    for frame_id in frame_ids:
        camera = frames.get(frame_id, None)
        if camera is None:
            continue
        pose_w2c = np.eye(4, dtype=np.float64)
        pose_w2c[:3, :3] = camera.R.detach().cpu().numpy()
        pose_w2c[:3, 3] = camera.T.detach().cpu().numpy()
        pose_est = np.linalg.inv(pose_w2c)
        timestamp = float(getattr(camera, "timestamp", float(camera.uid)))
        translation = pose_est[:3, 3]
        quat_xyzw = _rotation_matrix_to_quaternion_xyzw(pose_est[:3, :3])
        lines.append(
            f"{timestamp:.6f} "
            f"{translation[0]:.6f} {translation[1]:.6f} {translation[2]:.6f} "
            f"{quat_xyzw[0]:.6f} {quat_xyzw[1]:.6f} {quat_xyzw[2]:.6f} {quat_xyzw[3]:.6f}\n"
        )
    return lines


def _export_tum_trajectory_with_ids(frames, frame_ids, save_dir, label, basename):
    plot_dir = os.path.join(save_dir, "plot")
    mkdir_p(plot_dir)
    output_paths = [os.path.join(plot_dir, f"{basename}.txt")]
    if label:
        output_paths.append(os.path.join(plot_dir, f"{basename}_{label}.txt"))
    text = "".join(_tum_trajectory_lines(frames, frame_ids))
    for output_path in output_paths:
        atomic_write_text(output_path, text)
    return output_paths[0]


def export_tum_trajectory(frames, kf_ids, save_dir, label):
    return _export_tum_trajectory_with_ids(
        frames=frames,
        frame_ids=kf_ids,
        save_dir=save_dir,
        label=label,
        basename="traj_tum",
    )


def export_tum_trajectory_all(frames, save_dir, label):
    return _export_tum_trajectory_with_ids(
        frames=frames,
        frame_ids=sorted(frames.keys()),
        save_dir=save_dir,
        label=label,
        basename="traj_tum_all",
    )


def _trajectory_ape_fields(source, reference, correct_scale):
    rows = np.loadtxt(source, ndmin=2)
    if rows.shape[1] != 8 or not np.isfinite(rows).all():
        raise ValueError("expected finite TUM estimate rows")
    estimate = PoseTrajectory3D(positions_xyz=rows[:, 1:4],
                                orientations_quat_wxyz=rows[:, [7, 4, 5, 6]],
                                timestamps=rows[:, 0])
    truth = PoseTrajectory3D(poses_se3=list(reference.poses), timestamps=reference.timestamps)
    gt_matched, est_matched = sync.associate_trajectories(truth, estimate, max_diff=reference.max_time_diff)
    matched = est_matched.num_poses
    population = f"matched={matched}/{estimate.num_poses}"
    if matched < 3:
        return f"{population} ate_rmse_m=N/A reason=fewer than 3 matched poses"
    try:
        _, _, scale = est_matched.align(gt_matched, correct_scale=correct_scale)
    except (evo.EvoException, np.linalg.LinAlgError) as exc:
        return f"{population} ate_rmse_m=N/A reason={exc}"
    ape = metrics.APE(PoseRelation.translation_part)
    ape.process_data((gt_matched, est_matched))
    stats = ape.get_all_statistics()
    return (f"{population} ate_rmse_m={stats['rmse']:.6f} "
            f"ate_mean_m={stats['mean']:.6f} ate_max_m={stats['max']:.6f} scale={scale:.9f}")


def append_final_trajectory_accuracy(frames, keyframes, save_dir, config, dataset, trajectory_paths=(None, None)):
    """Write final translation APE using the same TUM pose precision and sync as evo_ape."""
    from main.evaluation.trajectory_reference import from_config

    results = config.get("Results", {})
    gt_path = results.get("trajectory_reference_path")
    gt_root = results.get("trajectory_reference_root")
    if not save_dir or not (gt_path or gt_root):
        return
    heading = "Eval: Final trajectory accuracy"
    try:
        reference = from_config(config, dataset)
    except (OSError, ValueError) as exc:
        append_terminal_summary(save_dir, heading, [f"gt_path={gt_path}", f"ate_rmse_m=N/A reason={exc}"])
        return
    if reference is None:
        append_terminal_summary(save_dir, heading, [f"gt_root={gt_root}", "ate_rmse_m=N/A reason=no matching GT configured"])
        return

    correct_scale = bool(results.get("trajectory_reference_correct_scale", False))
    fields = [f"gt_path={reference.path}", f"alignment={'sim3' if correct_scale else 'se3'}",
              f"max_time_diff_s={reference.max_time_diff:g}"]
    for scope, ids, path in zip(("keyframes", "all_frames"), (keyframes, sorted(frames)), trajectory_paths):
        try:
            source = path if path is not None else _tum_trajectory_lines(frames, ids)
            score = _trajectory_ape_fields(source, reference, correct_scale)
        except (OSError, ValueError, evo.EvoException, np.linalg.LinAlgError) as exc:
            score = f"ate_rmse_m=N/A reason={exc}"
        fields.append(f"{scope} {score}")
    append_terminal_summary(save_dir, heading, fields)


def evaluate_evo(poses_gt, poses_est, plot_dir, label, monocular=False):
    ## Plot
    traj_ref = PosePath3D(poses_se3=poses_gt)
    traj_est = PosePath3D(poses_se3=poses_est)
    traj_est_aligned = copy.deepcopy(traj_est)
    try:
        if hasattr(trajectory, "align_trajectory"):
            traj_est_aligned = trajectory.align_trajectory(
                traj_est, traj_ref, correct_scale=monocular
            )
        elif hasattr(traj_est_aligned, "align"):
            traj_est_aligned.align(traj_ref, correct_scale=monocular)
        else:
            Log(
                "EVO alignment API unavailable, using unaligned trajectory for ATE",
                tag="Eval",
            )
    except Exception as exc:
        Log(
            f"EVO trajectory alignment failed ({exc}), using unaligned trajectory",
            tag="Eval",
        )
        traj_est_aligned = copy.deepcopy(traj_est)

    ## RMSE
    pose_relation = metrics.PoseRelation.translation_part
    data = (traj_ref, traj_est_aligned)
    ape_metric = metrics.APE(pose_relation)
    ape_metric.process_data(data)
    ape_stat = ape_metric.get_statistic(metrics.StatisticsType.rmse)
    ape_stats = ape_metric.get_all_statistics()
    Log(r"RMSE ATE \[m]", ape_stat, tag="Eval")

    with open(
        os.path.join(plot_dir, "stats_{}.json".format(str(label))),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(ape_stats, f, indent=4)

    plot_mode = evo.tools.plot.PlotMode.xy
    fig = plt.figure()
    ax = evo.tools.plot.prepare_axis(fig, plot_mode)
    ax.set_title(f"ATE RMSE: {ape_stat}")
    evo.tools.plot.traj(ax, plot_mode, traj_ref, "--", "gray", "gt")
    evo.tools.plot.traj_colormap(
        ax,
        traj_est_aligned,
        ape_metric.error,
        plot_mode,
        min_map=ape_stats["min"],
        max_map=ape_stats["max"],
    )
    ax.legend()
    plt.savefig(os.path.join(plot_dir, "evo_2dplot_{}.png".format(str(label))), dpi=90)

    return ape_stat


def eval_ate(frames, kf_ids, save_dir, iterations, final=False, monocular=False, config=None, dataset=None):
    if config is not None and config.get("Results", {}).get("trajectory_reference_path"):
        return _eval_reference_ate(frames, kf_ids, save_dir, iterations, final, config, dataset)
    trj_data = dict()
    latest_frame_idx = kf_ids[-1] + 2 if final else kf_ids[-1] + 1
    trj_id, trj_est, trj_gt = [], [], []
    trj_est_np, trj_gt_np = [], []

    def gen_pose_matrix(R, T):
        pose = np.eye(4)
        pose[0:3, 0:3] = R.cpu().numpy()
        pose[0:3, 3] = T.cpu().numpy()
        return pose

    for kf_id in kf_ids:
        kf = frames[kf_id]
        pose_est = np.linalg.inv(gen_pose_matrix(kf.R, kf.T))
        pose_gt = np.linalg.inv(gen_pose_matrix(kf.R_gt, kf.T_gt))

        trj_id.append(frames[kf_id].uid)
        trj_est.append(pose_est.tolist())
        trj_gt.append(pose_gt.tolist())

        trj_est_np.append(pose_est)
        trj_gt_np.append(pose_gt)

    trj_data["trj_id"] = trj_id
    trj_data["trj_est"] = trj_est
    trj_data["trj_gt"] = trj_gt

    plot_dir = os.path.join(save_dir, "plot")
    mkdir_p(plot_dir)

    label_evo = "final" if final else "{:04}".format(iterations)
    with open(
        os.path.join(plot_dir, f"trj_{label_evo}.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(trj_data, f, indent=4)

    ate = evaluate_evo(
        poses_gt=trj_gt_np,
        poses_est=trj_est_np,
        plot_dir=plot_dir,
        label=label_evo,
        monocular=monocular,
    )
    wandb.log({"frame_idx": latest_frame_idx, "ate": ate})
    return ate


def _eval_reference_ate(frames, frame_ids, save_dir, iterations, final, config, dataset):
    """Explicit external GT takes precedence over placeholder Camera.R_gt/T_gt."""
    from main.evaluation.trajectory_reference import from_config, evaluate_trajectory
    label = "final" if final else f"{iterations:04}"
    plot_dir = Path(save_dir) / "plot"
    plot_dir.mkdir(parents=True, exist_ok=True)
    try:
        reference = from_config(config, dataset)
        ids = sorted(set(frame_ids))
        estimates, timestamps = [], []
        for uid in ids:
            view = frames[uid]
            pose = np.eye(4)
            pose[:3, :3] = view.R.detach().cpu().numpy()
            pose[:3, 3] = view.T.detach().cpu().numpy()
            estimates.append(np.linalg.inv(pose))
            timestamps.append(getattr(view, "timestamp", None))
        stats, ids, est, gt = evaluate_trajectory(reference, estimates, timestamps, ids)
        (plot_dir / f"trj_{label}.json").write_text(json.dumps(dict(
            trj_id=ids, trj_est=est, trj_gt=gt, reference=reference.metadata()), indent=2))
        if len(est):
            from scipy.spatial.transform import Rotation
            camera_gt = reference.poses
            rows = np.column_stack((reference.timestamps, camera_gt[:, :3, 3],
                                    Rotation.from_matrix(camera_gt[:, :3, :3].copy()).as_quat()))
            np.savetxt(plot_dir / "reference_camera_tum.txt", rows, fmt="%.9f")
    except (ValueError, OSError, AttributeError, KeyError, np.linalg.LinAlgError) as exc:
        stats = dict(error=str(exc), reference_path=config["Results"]["trajectory_reference_path"])
    primary = "sim3" if config["Results"].get("trajectory_reference_correct_scale", False) else "se3"
    stats["primary_alignment"] = primary
    (plot_dir / f"trajectory_reference_{label}.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    brief = {k: v for k, v in stats.items() if k not in ("frame_ids", "dropped_frame_ids")}
    brief.update(evaluation_frame=iterations, final=final, estimate_scope="current_keyframe_poses",
                 dropped_frames=len(stats.get("dropped_frame_ids", [])))
    print("Eval: TrajectoryReference " + json.dumps(brief, allow_nan=False, separators=(",", ":")), flush=True)
    ate = stats.get(primary, {}).get("ate_rmse_m")
    if ate is not None:
        Log(f"RMSE ATE [m] ({primary}, external camera reference)", ate, tag="Eval")
        wandb.log({"frame_idx": max(frame_ids)+1 if frame_ids else 0, "ate": ate})
    return ate


def _sam2_render_metrics(mask_directory, uid, image, reference, alpha):
    """Score non-sky RGB and count sky pixels with native alpha above 0.05."""
    path = mask_directory / f"{uid:010d}.png"
    sky = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if sky is None:
        raise FileNotFoundError(f"Missing SAM2 sky mask: {path}")
    if sky.shape != image.shape[-2:] or not np.all((sky == 0) | (sky == 255)):
        raise ValueError(f"Expected a binary SAM2 sky mask matching the render: {path}")
    sky = sky == 255
    sky_mask = torch.as_tensor(sky, device=image.device).unsqueeze(0)
    non_sky_mask = ~sky_mask
    score = masked_psnr(image, reference, non_sky_mask)
    if score is None or not np.isfinite(score):
        raise ValueError(f"No finite SAM2 non-sky PSNR for frame {uid}")
    sky_pixels = int(np.count_nonzero(sky))
    if sky_pixels == 0:
        return non_sky_mask, score, 0, 0
    if not torch.is_tensor(alpha) or alpha.shape not in (sky_mask.shape, sky.shape):
        return non_sky_mask, score, sky_pixels, None
    sky_alpha = alpha.to(device=image.device).reshape_as(sky_mask)[sky_mask]
    if not bool(torch.isfinite(sky_alpha).all()):
        return non_sky_mask, score, sky_pixels, None
    return non_sky_mask, score, sky_pixels, int((sky_alpha > 0.05).sum().item())


def eval_rendering(
    frames,
    gaussians,
    occ_aware_visibility,
    dataset,
    save_dir,
    pipe,
    background,
    kf_indices,
    iteration="final",
    config=None,
    online_tracking_poses=None,
):
    results_cfg = config.get("Results", {}) if config is not None else {}
    sam2_mask_directory = sam2_sky_mask_directory(config, save_dir)
    sam2_psnr_values = []
    sam2_ssim_values = []
    sam2_lpips_values = []
    sam2_sky_pixel_count = 0
    sam2_sky_alpha_gt_005_count = 0
    save_final_float_metrics = (
        bool(results_cfg.get("save_final_float_metrics", False))
        and str(iteration) in ("before_opt", "final")
    )
    float_metric_rows = [] if save_final_float_metrics else None
    frame_status_rows = []
    dynamic_metrics_enabled = bool(results_cfg.get("eval_rendering_dynamic_metrics", True)
                                   and (config or {}).get("Training", {}).get("use_dynamic_gaussians", False))
    from main.evaluation.render_eval_frame import evaluation_frame_state, render_evaluation_package
    from main.dynamic.dynamic_object_metrics import (DynamicMetricSummary, dynamic_object_metrics,
                                             observed_objects, render_object_contributions)
    dynamic_summary = DynamicMetricSummary()
    if save_final_float_metrics:
        from utils.float_render_evidence import measure_float_rgb
    use_eval_mask = bool(results_cfg.get("eval_rendering_mask", False))
    use_gt_pose = bool(results_cfg.get("eval_rendering_use_gt_pose", True))
    include_cpu_archive = bool(results_cfg.get("eval_rendering_include_cpu_archive", True))
    use_dynamic_pose = bool(results_cfg.get("eval_rendering_use_dynamic_pose", True))
    keyframes_only = bool(
        results_cfg.get("eval_rendering_keyframes_only", False)
    )
    use_current_view_visible_subset = bool(
        results_cfg.get(
            "eval_rendering_use_current_view_visible_subset", False
        )
    )
    use_frontend_visible_subset = bool(
        results_cfg.get("eval_rendering_use_frontend_visible_subset", False)
    )
    pose_source = str(
        results_cfg.get("eval_rendering_pose_source", "backend_final")
    ).strip().lower()
    if pose_source not in ("backend_final", "online_tracking"):
        Log(
            f"Unknown eval_rendering_pose_source={pose_source}, using backend_final",
            tag="Eval",
        )
        pose_source = "backend_final"
    if use_gt_pose:
        pose_source = "gt"
    Log(f"Eval rendering pose source: {pose_source}", tag="Eval")
    eval_frame_ids = select_render_eval_frame_ids(
        frames.keys(),
        kf_indices,
        use_eval_mask or sam2_mask_directory is not None,
        keyframes_only=keyframes_only,
    )

    psnr_array, ssim_array, lpips_array = [], [], []
    valid_ratio_array = []
    lpips_device = "cuda" if torch.cuda.is_available() else "cpu"
    cal_lpips = _init_spatial_lpips_model(lpips_device)
    render_save_dir = os.path.join(save_dir, "render")
    render_mask_dir = os.path.join(render_save_dir, "mask")
    render_res_dir = os.path.join(render_save_dir, "res")
    mkdir_p(render_mask_dir)
    mkdir_p(render_res_dir)
    dynamic_diagnostic_path = None
    if (results_cfg.get("export_dynamic_eval_diagnostics", False)
            and (config or {}).get("Training", {}).get("use_dynamic_gaussians", False)):
        dynamic_diagnostic_path = Path(render_save_dir) / ("dynamic_diagnostics_" + str(iteration) + ".jsonl")
        dynamic_diagnostic_path.write_text("")

    dynamic_metric_path = None
    if dynamic_metrics_enabled:
        dynamic_metric_path = Path(render_save_dir) / ("dynamic_metrics_" + str(iteration) + ".jsonl")
        dynamic_metric_path.write_text("")

    eval_gaussians = gaussians
    archived_points_materialized = 0
    render_device = (
        background.device
        if torch.is_tensor(background)
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    materialize_cpu_archive = include_cpu_archive and not use_frontend_visible_subset
    eval_chunk_cache = None
    if config.get("Training", {}).get("use_gaussian_chunk_cache", False):
        from main.mapping.gaussian_chunk_cache import GaussianChunkCache
        eval_gaussians = clone_obj(gaussians, device="cpu")
        eval_chunk_cache = GaussianChunkCache.for_inference(
            eval_gaussians, config, render_device, role="eval")
        use_frontend_visible_subset = False
    elif materialize_cpu_archive and hasattr(gaussians, "materialize_cpu_archive"):
        eval_gaussians = clone_obj(gaussians, device=render_device)
        archived_points_materialized = int(eval_gaussians.materialize_cpu_archive())
    else:
        eval_gaussians = clone_obj(gaussians, device=render_device)
        if not include_cpu_archive and hasattr(
            eval_gaussians, "clear_cpu_archive"
        ):
            eval_gaussians.clear_cpu_archive()
        if (
            include_cpu_archive
            and use_frontend_visible_subset
            and hasattr(gaussians, "cpu_archive_count")
            and int(gaussians.cpu_archive_count()) > 0
        ):
            Log(
                "Eval rendering keeps CPU archive off GPU because visible-subset "
                f"mode is enabled: archived={int(gaussians.cpu_archive_count())}",
                tag="Eval",
            )
    if eval_chunk_cache is None and getattr(eval_gaussians._xyz, "device", None) != render_device:
        eval_gaussians = move_obj_to_device(eval_gaussians, render_device)
    if archived_points_materialized > 0:
        Log(
            "Eval rendering materialized archived Gaussians: "
            f"count={archived_points_materialized}",
            tag="Eval",
        )

    def _ssim_map(pred, target):
        pred_batch = pred.unsqueeze(0)
        target_batch = target.unsqueeze(0)
        channel = pred_batch.size(-3)
        window = create_window(11, channel).to(device=pred.device, dtype=pred.dtype)

        mu1 = torch.nn.functional.conv2d(
            pred_batch, window, padding=11 // 2, groups=channel
        )
        mu2 = torch.nn.functional.conv2d(
            target_batch, window, padding=11 // 2, groups=channel
        )
        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        sigma1_sq = (
            torch.nn.functional.conv2d(
                pred_batch * pred_batch, window, padding=11 // 2, groups=channel
            )
            - mu1_sq
        )
        sigma2_sq = (
            torch.nn.functional.conv2d(
                target_batch * target_batch, window, padding=11 // 2, groups=channel
            )
            - mu2_sq
        )
        sigma12 = (
            torch.nn.functional.conv2d(
                pred_batch * target_batch, window, padding=11 // 2, groups=channel
            )
            - mu1_mu2
        )

        c1 = 0.01**2
        c2 = 0.03**2
        return ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
            (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        )

    def _lpips_map(pred, target):
        pred_batch = pred.unsqueeze(0).to(device=lpips_device, dtype=torch.float32)
        target_batch = target.unsqueeze(0).to(device=lpips_device, dtype=torch.float32)
        with torch.no_grad():
            return cal_lpips(pred_batch * 2.0 - 1.0, target_batch * 2.0 - 1.0)

    def _spatial_mean(score_map, mask):
        if mask is None:
            return float(score_map.mean().item())
        mask_batch = mask.unsqueeze(0).to(device=score_map.device, dtype=score_map.dtype)
        if score_map.shape[1] != 1:
            score_map = score_map.mean(dim=1, keepdim=True)
        if score_map.shape[-2:] != mask_batch.shape[-2:]:
            score_map = torch.nn.functional.interpolate(
                score_map,
                size=mask_batch.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        valid = mask_batch.sum()
        if valid.item() <= 0:
            return None
        return float((score_map * mask_batch).sum().div(valid).item())

    def _eval_reference_kf_idx(frame_idx):
        candidates = [int(kf_idx) for kf_idx in kf_indices if int(kf_idx) <= int(frame_idx)]
        if candidates:
            return int(candidates[-1])
        return int(kf_indices[0]) if kf_indices else None

    for evaluation_position, idx in enumerate(eval_frame_ids):
        frame = frames[idx]
        gt_image, _, _ = dataset[idx]
        timestamp_str = _frame_timestamp_str(frame)
        online_pose = (online_tracking_poses.get(int(idx), None)
                       if online_tracking_poses is not None else None)
        camera_pose = None
        if pose_source == "gt":
            camera_pose = frame.R_gt, frame.T_gt
        elif pose_source == "online_tracking" and online_pose is not None:
            camera_pose = online_pose["R"], online_pose["T"]
        with evaluation_frame_state(frame, eval_gaussians, config or {},
                camera_pose=camera_pose, pose_source=pose_source, dynamic_pose=use_dynamic_pose):
            render_gaussians = eval_gaussians
            if eval_chunk_cache is not None:
                render_gaussians = eval_chunk_cache.prepare([frame], motion_camera=frame)
                render_gaussians.active_dynamic_obj_poses = getattr(eval_gaussians, "active_dynamic_obj_poses", None)
                render_gaussians.active_dynamic_time = getattr(eval_gaussians, "active_dynamic_time", None)
                render_gaussians._recovery_render_only_obj_ids = getattr(
                    eval_gaussians, "_recovery_render_only_obj_ids", frozenset())
            elif use_frontend_visible_subset:
                ref_kf_idx = (
                    online_pose.get("ref_kf", None)
                    if pose_source == "online_tracking" and online_pose is not None
                    else _eval_reference_kf_idx(idx)
                )
                visible_mask = (
                    occ_aware_visibility.get(ref_kf_idx, None)
                    if occ_aware_visibility is not None and ref_kf_idx is not None
                    else None
                )
                if (
                    visible_mask is not None
                    and visible_mask.numel() == eval_gaussians.get_xyz.shape[0]
                    and torch.any(visible_mask > 0)
                ):
                    render_gaussians = clone_obj(eval_gaussians, device=render_device)
                    kept_count = render_gaussians.keep_only_points(
                        visible_mask.to(device=render_device).bool(),
                        clear_cpu_archive=True,
                    )
                    Log(
                        "Eval rendering frontend visible subset: "
                        f"frame={int(idx)}, ref_kf={int(ref_kf_idx)}, "
                        f"kept={int(kept_count)}, total={int(eval_gaussians.get_xyz.shape[0])}",
                        tag="Eval",
                    )

            render_package, render_status = render_evaluation_package(
                render, frame, render_gaussians, pipe, background,
                current_view_visible_subset=use_current_view_visible_subset)
            image = torch.clamp(render_package["render"], 0.0, 1.0)
            if dynamic_diagnostic_path is not None:
                from main.dynamic.dynamic_eval_diagnostics import dynamic_eval_diagnostics
                diagnostic = dynamic_eval_diagnostics(frame, render_gaussians, config)
                with dynamic_diagnostic_path.open("a") as stream:
                    stream.write(json.dumps(diagnostic, allow_nan=False) + "\n")
            if dynamic_metrics_enabled:
                contributions = {}
                if not render_status["background_fallback"]:
                    contributions = render_object_contributions(render, frame, render_gaussians,
                        pipe, background, observed_objects(frame))
                object_records = dynamic_object_metrics(frame, render_gaussians, config,
                    render_package, gt_image, contributions,
                    render_status=render_status["render_status"])
                dynamic_summary.add(object_records, evaluation_position)
                with dynamic_metric_path.open("a") as stream:
                    stream.write(json.dumps(dict(frame_uid=int(idx),
                        timestamp=float(getattr(frame, "timestamp", idx)),
                        render_status=render_status["render_status"], objects=object_records),
                        allow_nan=False) + "\n")
            eval_mask = load_lidar_eval_mask(config, dataset, idx, frame, image.device)
        frame_status = dict(frame_uid=int(idx), timestamp=float(getattr(frame, "timestamp", idx)),
                            metrics_scored=False, **render_status)
        frame_status_rows.append(frame_status)
        _save_side_by_side_image(
            image,
            gt_image,
            os.path.join(render_res_dir, f"{timestamp_str}.png"),
        )
        if eval_mask is not None:
            _save_mask_image(
                eval_mask,
                os.path.join(render_mask_dir, f"{timestamp_str}.png"),
            )

        non_sky_mask = None
        if sam2_mask_directory is not None:
            if render_status["render_status"] != "rendered":
                raise RuntimeError(f"SAM2 evaluation needs a valid native render at frame {idx}")
            alpha = (render_package.get("render_alpha")
                     if render_package.get("render_alpha_is_native", True) else None)
            non_sky_mask, score, sky_pixels, sky_alpha_gt_005 = _sam2_render_metrics(
                sam2_mask_directory, idx, image, gt_image, alpha)
            frame_status["sam2_non_sky_psnr"] = score
            sam2_psnr_values.append(score)
            sam2_sky_pixel_count += sky_pixels
            if sky_alpha_gt_005 is None:
                sam2_sky_alpha_gt_005_count = None
            elif sam2_sky_alpha_gt_005_count is not None:
                sam2_sky_alpha_gt_005_count += sky_alpha_gt_005
        if use_eval_mask and eval_mask is None:
            frame_status["metric_status"] = "missing_evaluation_mask"
        elif not bool(torch.isfinite(gt_image).all()):
            frame_status["metric_status"] = "nonfinite_reference_image"
        else:
            frame_status.update(metrics_scored=True, metric_status="scored")
        if non_sky_mask is None and not frame_status["metrics_scored"]:
            continue

        ssim_map = _ssim_map(image, gt_image)
        lpips_map = _lpips_map(image, gt_image)
        if non_sky_mask is not None:
            non_sky_ssim = _spatial_mean(ssim_map, non_sky_mask)
            non_sky_lpips = _spatial_mean(lpips_map, non_sky_mask)
            if not all(value is not None and np.isfinite(value)
                       for value in (non_sky_ssim, non_sky_lpips)):
                raise ValueError(f"No finite SAM2 non-sky SSIM/LPIPS for frame {idx}")
            frame_status.update(sam2_non_sky_ssim=non_sky_ssim, sam2_non_sky_lpips=non_sky_lpips)
            sam2_ssim_values.append(non_sky_ssim)
            sam2_lpips_values.append(non_sky_lpips)
        if not frame_status["metrics_scored"]:
            continue

        if eval_mask is not None:
            valid_ratio_array.append(float(eval_mask.mean().item()))

        psnr_score = masked_psnr(image, gt_image, eval_mask)
        if save_final_float_metrics and psnr_score is not None:
            float_metric_rows.append(measure_float_rgb(
                image.detach().cpu().numpy(),
                gt_image.detach().cpu().numpy(),
                None if eval_mask is None else eval_mask.detach().cpu().numpy(),
                uid=int(idx),
                timestamp=float(getattr(frame, "timestamp", float(idx))),
                psnr=psnr_score,
            ))
        ssim_score = _spatial_mean(ssim_map, eval_mask)
        lpips_score = _spatial_mean(lpips_map, eval_mask)

        if psnr_score is not None:
            psnr_array.append(psnr_score)
        if ssim_score is not None:
            ssim_array.append(ssim_score)
        if lpips_score is not None:
            lpips_array.append(lpips_score)

    output = dict()
    output["mean_psnr"] = float(np.mean(psnr_array)) if psnr_array else float("nan")
    if sam2_psnr_values:
        output["mean_sam2_non_sky_psnr"] = float(np.mean(sam2_psnr_values))
        output["mean_sam2_non_sky_ssim"] = float(np.mean(sam2_ssim_values))
        output["mean_sam2_non_sky_lpips"] = float(np.mean(sam2_lpips_values))
        output["sam2_non_sky_frame_count"] = len(sam2_psnr_values)
    if sam2_mask_directory is not None:
        output["sam2_sky_pixel_count"] = sam2_sky_pixel_count
        output["sam2_sky_alpha_gt_005_pixel_count"] = sam2_sky_alpha_gt_005_count
        output["sam2_sky_pixel_fraction_alpha_gt_005"] = (
            sam2_sky_alpha_gt_005_count / sam2_sky_pixel_count
            if sam2_sky_pixel_count and sam2_sky_alpha_gt_005_count is not None else None
        )
    output["mean_ssim"] = float(np.mean(ssim_array)) if ssim_array else float("nan")
    output["mean_lpips"] = float(np.mean(lpips_array)) if lpips_array else float("nan")
    output["eval_frame_count"] = int(len(psnr_array))
    output["selected_frame_count"] = int(len(eval_frame_ids))
    output["excluded_frame_count"] = int(sum(not row["metrics_scored"] for row in frame_status_rows))
    output["empty_render_frame_count"] = int(sum(row["render_status"] in (
        "empty_map", "no_visible_gaussians") for row in frame_status_rows))
    output["render_failure_frame_count"] = int(sum(row["render_status"] in (
        "renderer_returned_none", "invalid_render_shape", "nonfinite_render") for row in frame_status_rows))
    output["frame_population_complete"] = output["eval_frame_count"] == output["selected_frame_count"]
    if keyframes_only:
        output["eval_mode"] = (
            "keyframes_masked" if use_eval_mask else "keyframes_full"
        )
    else:
        output["eval_mode"] = (
            "full_masked" if use_eval_mask else "sampled_non_kf"
        )
    output["keyframes_only"] = bool(keyframes_only)
    output["current_view_visible_subset"] = bool(
        use_current_view_visible_subset
    )
    if use_eval_mask:
        output["mean_valid_ratio"] = (
            float(np.mean(valid_ratio_array)) if valid_ratio_array else 0.0
        )

    render_eval_fields = [
        f"mode={output['eval_mode']}",
        f"use_gt_pose={use_gt_pose}",
        f"include_cpu_archive={include_cpu_archive}",
        f"use_dynamic_pose={use_dynamic_pose}",
        f"current_view_visible_subset={use_current_view_visible_subset}",
        f"frames={output['eval_frame_count']}",
        f"selected_frames={output['selected_frame_count']}",
        f"excluded_frames={output['excluded_frame_count']}",
        f"empty_renders={output['empty_render_frame_count']}",
        f"render_failures={output['render_failure_frame_count']}",
    ]
    if use_eval_mask:
        render_eval_fields.append(
            f"mean_valid_ratio={output['mean_valid_ratio']}"
        )
    if sam2_psnr_values:
        render_eval_fields.extend((
            f"sam2_non_sky_psnr={output['mean_sam2_non_sky_psnr']}",
            f"sam2_non_sky_ssim={output['mean_sam2_non_sky_ssim']}",
            f"sam2_non_sky_lpips={output['mean_sam2_non_sky_lpips']}",
        ))
    if sam2_mask_directory is not None:
        fraction = output["sam2_sky_pixel_fraction_alpha_gt_005"]
        percentage = "N/A" if fraction is None else f"{fraction:.4%}"
        render_eval_fields.append(f"sam2_sky_pixel_fraction_alpha_gt_005={percentage}")
    render_eval_fields.extend(
        (
            f"mean psnr: {output['mean_psnr']}",
            f"ssim: {output['mean_ssim']}",
            f"lpips: {output['mean_lpips']}",
        )
    )
    Log("Render eval: " + ", ".join(render_eval_fields), tag="Eval")
    append_terminal_summary(
        save_dir,
        "Eval: Render eval:",
        render_eval_fields,
    )

    if eval_chunk_cache is not None:
        eval_chunk_cache.log(force=True, extra="eval_complete")
        eval_chunk_cache.close()
    psnr_save_dir = os.path.join(save_dir, "psnr", str(iteration))
    mkdir_p(psnr_save_dir)

    with open(os.path.join(psnr_save_dir, "final_result.json"), "w", encoding="utf-8") as stream:
        json.dump(output, stream, indent=4)
    with open(os.path.join(psnr_save_dir, "frame_population.jsonl"), "w", encoding="utf-8") as stream:
        for record in frame_status_rows:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    if dynamic_metrics_enabled:
        with open(os.path.join(psnr_save_dir, "dynamic_object_summary.json"), "w", encoding="utf-8") as stream:
            json.dump(dynamic_summary.result(), stream, indent=2, allow_nan=False)
    if save_final_float_metrics:
        with open(os.path.join(psnr_save_dir, "per_frame_metrics.jsonl"),
                  "w", encoding="utf-8") as stream:
            for record in float_metric_rows:
                stream.write(json.dumps(record, separators=(",", ":"),
                                        allow_nan=False) + "\n")
    return output


def save_gaussians(gaussians, name, iteration, final=False, *, cameras=None, backend=None,
                   snapshot_camera=None):
    if name is None:
        return
    if final:
        point_cloud_path = os.path.join(name, "point_cloud/final")
    else:
        point_cloud_path = os.path.join(
            name, "point_cloud/iteration_{}".format(str(iteration))
        )
    mkdir_p(point_cloud_path)
    config = getattr(gaussians, 'config', None) or {}
    dynamic_enabled = bool(config.get('Training', {}).get('use_dynamic_gaussians', False))
    if snapshot_camera is None and cameras:
        observed = [camera for camera in cameras.values()
                    if getattr(camera, '_dynamic_objects_resolved', False)]
        if observed:
            snapshot_camera = max(observed, key=lambda camera: int(camera.uid))
    kwargs = {}
    if dynamic_enabled:
        poses = (getattr(snapshot_camera, 'dynamic_obj_poses', None) if snapshot_camera is not None
                 else getattr(gaussians, 'active_dynamic_obj_poses', None))
        # Explicit empty poses means a static-only snapshot when no observation
        # was supplied. The checkpoint still retains all inactive objects.
        kwargs['object_poses'] = poses if poses is not None else {}
        kwargs['frame_time'] = (float(snapshot_camera.uid) / max(1., float(config.get(
            'Training', {}).get('dynamic_residual_time_scale', 100.))) if snapshot_camera is not None
            else getattr(gaussians, 'active_dynamic_time', None))
    ply = Path(point_cloud_path) / "point_cloud.ply"
    gaussians.save_ply(str(ply), **kwargs)
    if final:
        final_ply = Path(name) / "final_map.ply"
        if dynamic_enabled and config.get('Results', {}).get('reuse_final_ply_export', False):
            atomic_copy_file(ply, final_ply)
            atomic_copy_file(ply.with_suffix('.ply.json'), final_ply.with_suffix('.ply.json'))
        else:
            gaussians.save_ply(str(final_ply), **kwargs)
        if dynamic_enabled and config.get('Results', {}).get('save_dynamic_checkpoint', True):
            from main.dynamic.dynamic_checkpoint import save_dynamic_scene
            filename = 'dynamic_scene.pt' if backend is not None else 'dynamic_scene_inference.pt'
            save_dynamic_scene(gaussians, os.path.join(name, filename), backend=backend, cameras=cameras)
