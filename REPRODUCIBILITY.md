# LADG-SLAM reproduction protocol

The target is the **two dynamic runs in the [README](README.md)**, using `drive_0113_dynamic_fast_kitti08.yaml` for 00, 02, 08 and `drive_0113_dynamic_fast_kitti.yaml` for 01, 04, 05, 06, 07, 09, 10. Both specify `adaptive_surface_12` and `--dynamic`. The sequence ID selects the corresponding renderer and memory policy. Only the full main method is described here.

## What was checked

Both command groups were run in input-validation mode against the original implementation and this version. All ten drives passed sensor, calibration and per-scan label checks. After applying the original drive overrides and CLI switches, no shared algorithm value differed. This comparison excludes storage paths and the dataset identifier (the old KITTI list reader was named TUM). The new worker materializes the monocular camera flag earlier. Retired options are not counted as matching parameters.

The two-drive validation used one invocation with the historical 08 path. It selected the standard profile for 04 and the large profile for 08 by ID. After the command groups were confirmed, the saved worker snapshots for 04 and 08 were compared to fresh plans from their respective commands. Their key sets and values matched except for the run output, cache directory and location of the metric-depth source code. The Python sources at the two depth-model locations matched by SHA-256. No older result logs were relabeled.

When reading earlier worker snapshots and dynamic scene checkpoints, the [configuration loader](utils/config_utils.py) translates legacy names in memory. It rejects conflicting values rather than silently choosing one. The [evaluator](scripts/evaluate.py) accepts both the original and current completion markers only as the last nonempty line.

For each drive, the preparation script rebuilt the image and LiDAR manifests and the external trajectory in a separate linked input tree. The ten GT files matched the original reference timestamps and translations; the maximum absolute rotation discrepancy was below 0.000001 rad. This checks conversion and routing, **not** the accuracy of SLAM.

| Sequence | Synchronized raw drive | Input frames | Reference raw UIDs (inclusive) | Renderer |
| --- | --- | ---: | --- | --- |
| 00 | 2011_10_03_drive_0027_sync | 4,544 | 0–4540 | `large_map_far150` |
| 01 | 2011_10_03_drive_0042_sync | 1,170 | 0–1100 | standard |
| 02 | 2011_10_03_drive_0034_sync | 4,663 | 0–4660 | `large_map_far150` |
| 04 | 2011_09_30_drive_0016_sync | 279 | 0–270 | standard |
| 05 | 2011_09_30_drive_0018_sync | 2,762 | 0–2760 | standard |
| 06 | 2011_09_30_drive_0020_sync | 1,104 | 0–1100 | standard |
| 07 | 2011_09_30_drive_0027_sync | 1,106 | 0–1100 | standard |
| 08 | 2011_09_30_drive_0028_sync | 5,177 | 1100–5170 | `large_map_far150` |
| 09 | 2011_09_30_drive_0033_sync | 1,594 | 0–1590 | standard |
| 10 | 2011_09_30_drive_0034_sync | 1,224 | 0–1200 | standard |

## Build and configuration scope

The validation host used Python 3.8.20 in an isolated virtual environment with user-site packages disabled. The pinned direct dependencies passed `pip check`. Four external source revisions were fetched and compared against the relevant local source files. The local SAM 2, metric depth, and AlexNet weights passed SHA-256 validation; the SegFormer cache was checked at its pinned revision. These checks do not require redistributing the model files.

The `--paper` switch belongs only to the new build script. It reproduces the **target architecture list** observed in the v1.0 reference rasterizers. It does not claim identical CUDA binaries, prove the build options of the original manuscript experiments, or alter keyframe selection and training budgets. The original two run commands do not need this switch.

## Reading the results

Use [evaluate.py](scripts/evaluate.py) on one batch or the two non-overlapping groups. It requires the saved batch summary, terminal completion marker, sampling records, native metrics, per-frame evidence and exported images. It does not launch SLAM. Exit 0 means the requested records passed consistency checks, 1 means a failure or contradiction, and 2 indicates missing evidence or invalid input. Do not average incomplete batches or mix static and joint mapping scores.

- **Rendering:** use the full masked PSNR / SSIM / LPIPS columns for the LiDAR-valid evaluation. The SAM 2 non-sky columns score a different region. Both use backend-final estimated poses without post-run color refinement. Per-image PSNR is averaged in dB. A saved side-by-side RGB PNG is not the original floating-point render.
- **Resources:** the memory and map-size columns are independent maxima of the *post-mapping keyframe samples* in `keyframe_resources.csv`. GB means 10⁹ bytes of device-wide memory, including other processes; K means 10³ GPU-resident Gaussians. Neither value is an instantaneous per-process maximum.
- **Trajectory:** use the keyframe Sim(3) RMSE and MAX columns for a keyframe comparison, not the dense score. Both use unique matches within the configured 0.1 s tolerance and report matched/estimated counts. The world frame is the original rectified camera 0 world. For camera 2 the lever arm is subtracted after rotation, without moving the world origin. The reference uses image exposure timestamps, not the OXTS sample times written on estimated poses.
- **Runtime:** processing time starts before input loading and ends after final tracking/mapping synchronization. Batch elapsed time includes imports, final rendering, exports and process shutdown. Seed and CPU thread settings are recorded in the run configuration. CUDA atomic updates can vary between runs.

## Scope of evidence

The v1.0 reference runs were re-read with the v1.1 reporting tool. The two v1.1 rows are **new end-to-end measurements**, obtained in one clean-environment batch with the same GPU, both camera clipping variants built from source, and locally supplied predictions. Processing was sequential (04 then 08). The earlier build trial is not included. Each v1.1 worker returned zero and wrote its completion marker. All 5,456 input frames have a matching nonempty render and native evaluation record. No attempted render was skipped or failed.

| Version | Sequence | Processed / rendered | KF RMSE / MAX (m) | Dense RMSE (m) | Full PSNR / SSIM / LPIPS | Processing FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| v1.0 | 04 | 279 / 279 | 0.456826 / 1.101589 | 0.463921 | 24.587 / 0.7691 / 0.2535 | 0.252 |
| v1.0 | 08 | 5177 / 5177 | 2.813622 / 11.786923 | 2.796666 | 20.633 / 0.6226 / 0.4141 | 0.225 |
| v1.1 | 04 | 279 / 279 | 0.414266 / 1.011248 | 0.420825 | 24.418 / 0.7716 / 0.2526 | 0.190 |
| v1.1 | 08 | 5177 / 5177 | 3.324389 / 15.783855 | 3.251862 | 20.743 / 0.6266 / 0.4122 | 0.225 |

## v1.1 verification details

| Sequence | KF matches | Dense matches | Dense MAX (m) | SAM 2 non-sky PSNR / SSIM / LPIPS | Peak GPU GB | Resident K | Total seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 04 | 112/116 | 271/279 | 0.951349 | 22.432 / 0.7210 / 0.2888 | 11.652 | 1286.806 | 1527.54 |
| 08 | 749/945 | 4071/5177 | 16.599807 | 19.918 / 0.5897 / 0.4485 | 25.112 | 9849.989 | 23889.58 |

The [batch evaluator](scripts/evaluate.py) returned PASS for both drives. This is not a claim of metric parity. In these single runs, 04 processing FPS fell from 0.252 to 0.190 and 08 keyframe RMSE increased from 2.814 m to 3.324 m. There is no controlled estimate of run-to-run variance or a demonstrated cause. The other eight sequences were preflighted, not trained or scored under this release. These numbers are not substitutes for a ten-drive paper table.

Keep the per-drive input snapshot, worker configuration, software versions, prediction provenance and evaluation population together when comparing runs. A successful data check, a matching recipe, and reproduction of a reported numerical result are different claims. This candidate does not assert that a historical publication table was generated by this exact source revision.
