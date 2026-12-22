# LADG-SLAM

This research implementation estimates camera motion from synchronized KITTI RGB, Velodyne and OXTS measurements. It builds a static Gaussian map and tracks moving objects in their own coordinate frames. It does not use reference poses for tracking.

**v1.1 is a local paper-release candidate.** Redistribution of the combined source is not yet cleared. See [third-party terms](THIRD_PARTY.md) and the [inherited license](LICENSE.md). This tree excludes KITTI data, labels, model weights, binary extensions and external project checkouts.

## Run the paper configuration

Run from the project root. [Install dependencies](#install), [prepare data](#prepare-kitti) and set the paths in [config.yaml](config.yaml) first.

```bash
# Quick input check: no GPU training. Inspect the printed batch/summary.json.
python scripts/run_kitti_sequences.py --sequences 04 08 --dynamic --dry-run

# Shortest full drive first
python scripts/run_kitti_sequences.py --sequences 04 --dynamic

# Original paper commands: large-map group, then standard group.
python scripts/run_kitti_sequences.py --config configs/mono/kitti/drive_0113_dynamic_fast_kitti08.yaml --sequences 00 02 08 --correction_method adaptive_surface_12 --dynamic
python scripts/run_kitti_sequences.py --config configs/mono/kitti/drive_0113_dynamic_fast_kitti.yaml --sequences 01 04 05 06 07 09 10 --correction_method adaptive_surface_12 --dynamic
```

Both historical YAML paths are command-line aliases for the single root configuration; **do not copy the original YAML hierarchy**. Omitting `--config` and `--correction_method` gives the same recipe. The batch summary records the requested path and the reference template resolved for each sequence. The default run is 04 with object mapping enabled. Use `--static` for a background-only map; foreground filtering and the sky model are separate from object reconstruction.

| Raw drives by Odometry ID | Automatic settings |
| --- | --- |
| 00, 02, 08 | 150 m clipping variant (`large_map_far150`), size-dependent dynamic mapping budget, bounded large-map caches, and early backend release before final rendering when eligible. |
| 01, 04, 05, 06, 07, 09, 10 | Standard rasterizer and mapping budget. Only 01 delays top-gap pruning by 75 successful monocular seed keyframes. |

The name **adaptive_surface_12** is historical. The default `upper_tile` policy selects the inverse-depth correction rank from held-out upper LiDAR observations. Twelve is the fallback, not a fixed rank for every frame.

## Install

Reference platform: Linux x86-64, NVIDIA RTX 4090 D (24 GiB), Python 3.8.20, PyTorch 2.4.1 + CUDA 12.1, torchvision 0.19.1 and a CUDA 12.4 toolkit. Use an NVIDIA driver compatible with the toolkit, a supported C++17 compiler, Git, Bash and the Linux OpenGL libraries needed by Open3D. CUDA training is required. The toolkit must provide `nvcc`; Python CUDA wheels alone do not provide the full build toolchain.

```bash
conda env create -f environment.yml
conda activate gaussian-slam-paper
python -m pip check
python scripts/fetch_resources.py --sources
python scripts/fetch_resources.py --models
bash scripts/build_extensions.sh --paper
python scripts/fetch_resources.py --check
python -m unittest discover -s main/tests
```

Alternatively, in a fresh Python 3.8 environment install the matching CUDA wheels with `python -m pip install torch==2.4.1+cu121 torchvision==0.19.1+cu121 --extra-index-url https://download.pytorch.org/whl/cu121`, then `python -m pip install -r requirements.txt`. Continue from the dependency check above. Keep user-site packages out of the environment. Set `CUDA_HOME` to the toolkit if autodetection fails. For a low-memory build set `MAX_JOBS=1`. The optional `--paper` flag is a v1.1 build preset for the RTX 4090 D validation host (rasterizers: sm_86 and sm_89, optimizer and kNN: sm_86). It is not a SLAM argument or evidence of the exact binaries used for historical results. For a different GPU omit `--paper` and use the architecture list for that device. Check any pre-existing `TORCH_CUDA_ARCH_LIST` before compiling.

**What the scripts install.** [fetch_resources.py](scripts/fetch_resources.py) pins source revisions and verifies model hashes. It never downloads KITTI or MotionBEV labels. The default inputs are SAM 2.1 Hiera Base Plus, Depth Anything V2 Metric VKITTI Small, the SegFormer Cityscapes B0 snapshot, and AlexNet for LPIPS. The latter two use the Hugging Face and Torch caches; set `HF_HOME` and `TORCH_HOME` before downloading and use the same values when running. SegFormer runs in local-only mode.

If an upstream Git service is unavailable, supply the corresponding revision under the destination listed in [SOURCES](scripts/fetch_resources.py). A pinned Git checkout or an unpacked source tree matching the reference fingerprints is accepted. Use `--sources --check` and `--models --check` to diagnose them separately. These checks apply to the shipped paths, not arbitrary local path overrides. The SAM 2 adapter loads the model code directly; installing a separate SAM 2 wheel is not required.

[build_extensions.sh](scripts/build_extensions.sh) builds simple-knn, sparse Adam and **both** rasterizers in the checkout. They use separate object directories and are imported in separate Python processes. Rebuild after changing Torch, Python ABI, CUDA or target GPU. A generic rasterizer wheel cannot replace these extensions.

## Prepare KITTI

1. Obtain [synchronized, rectified KITTI raw drives](https://www.cvlibs.net/datasets/kitti/raw_data.php) and the calibration files for each date. For ATE, obtain the [Odometry training poses](https://www.cvlibs.net/datasets/kitti/eval_odometry.php). Sequence 03 is not part of this protocol.
2. Prepare camera/LiDAR indices and, optionally, camera-02 trajectory references. In the following example `KITTI_RAW` is the root of the raw drives and `KITTI_POSES` contains files such as `04.txt`. Set both variables to your local inputs. The linked output tree saves space and leaves raw inputs unchanged.

```bash
python scripts/prepare_kitti.py --dataset-root "$KITTI_RAW" --poses-root "$KITTI_POSES" --output-root data/kitti --sequences 04 08
```

Omit `--sequences 04 08` to prepare all ten drives. Omit `--poses-root` to run without reference evaluation. The script preserves existing manifests and references; use a fresh output directory when changing sources or clocks. Without `--output-root`, missing manifests are created in the input tree. Supported input layouts are `<date>/<drive>`, `<drive>/<date>/<drive>` and `<drive>`.

3. Provide [MotionBEV](https://github.com/xieKKKi/MotionBEV) predictions for the **complete raw scans**. Use one prediction per input point, in original scan order. Export SemanticKITTI-style little-endian uint32 labels; the lower 16 bits encode the semantic class and values greater than 250 indicate motion. These are model predictions, not the reference trajectory. The runner checks coverage and byte counts in dynamic mode; it cannot prove that the labels belong to the right drive. Do not reuse the same undated raw number across dates.

```text
data/
  kitti/
    2011_09_30_drive_0016_sync/
      image_02/{data,rgb.txt,timestamps.txt}
      velodyne_points/{data,lidar.txt,timestamps.txt}
      oxts/{data,timestamps.txt}
      calib_cam_to_cam.txt
      calib_velo_to_cam.txt
      calib_imu_to_velo.txt
    gt/2011_09_30_drive_0016_sync_Ours.txt
  motionbev/sequences/04/predictions/000000.label
```

To produce predictions from scratch, follow the [MotionBEV preparation and inference guide](https://github.com/xieKKKi/MotionBEV#usage) in a separate environment. Arrange **all** scans of each dated raw drive in the upstream sequence layout, with matching calibration and motion estimates for residual generation. Use their sequential polar residual generator, then the SemanticKITTI inference entry point with a matching checkpoint. Preserve scan UIDs and point ordering on export. This repository consumes the predictions; it does not regenerate the upstream networks’ training data or provide a verified distribution of the authors’ labels. Record the checkpoint, motion source and preprocessing used when reporting results.

The runner also accepts full dated drive names and ten-digit label filenames. Set `--motionbev-map` to a JSON file mapping sequence IDs to directory names when required. Raw 08 includes 1,100 frames before the first official reference pose; cropped labels from the Odometry benchmark are insufficient.

### Storage and run management

Paths in [config.yaml](config.yaml) resolve from the project root, except the SAM 2 checkpoint relative to its checkout. Paths passed on the CLI resolve from the current directory. Keep large assets outside the source tree. Redirect both output and cache to a volume with sufficient space, e.g.:

```bash
python scripts/run_kitti_sequences.py --sequences 04 08 --dynamic --fail-fast \
  --output-root "$RUN_VOLUME/results" --cache-root "$RUN_VOLUME/cache"
```

Set `RUN_VOLUME` first. A new subdirectory is used if the requested result directory already exists. The runner launches one process group per drive and continues after failures unless `--fail-fast` is given. A dry run checks sensor inputs and labels, **not** the weights or CUDA runtime. Completing input processing is not the same as completing rendering, checkpoint export and shutdown.

## Evaluation

```bash
python scripts/evaluate.py "$BATCH"
python scripts/evaluate.py "$BATCH" --csv scores.csv
# For the two non-overlapping groups of the main experiment:
python scripts/evaluate.py "$LARGE_BATCH" "$STANDARD_BATCH" --csv all_drives.csv
```

Set `BATCH` to the printed batch directory, or use `LARGE_BATCH` and `STANDARD_BATCH` for the two paper commands. The merger rejects duplicate sequences and mixed modes. CSV output must be a new file. Each batch records a summary and each sequence stores its input snapshot, console log, final configuration, trajectories, map, rendering and native scores. The dynamic run saves training and inference checkpoints separately. Use only trusted checkpoints.

- **Trajectory:** global Sim(3) translation RMSE and maximum error in metres, separately for keyframes and the dense trajectory. Reference poses preserve the original cam0 world frame and account for the rectified cam2 lever arm. Default reference timestamps use image exposure; the loader uses OXTS time labels when available. Only matched timestamps contribute to ATE.
- **Rendering:** report the original float per-frame scores and their arithmetic means. The LiDAR-valid mask and SAM 2 non-sky mask are different populations. PNG previews are coverage evidence, not the source of the reported scores.
- **Throughput:** processing FPS includes input loading, mapping acknowledgements and CUDA synchronization. Total wall time also includes final evaluation and exit. GPU memory and resident Gaussian counts are sampled after mapped keyframes, not continuous per-process maxima.
- **Coverage:** the protocol processes each complete raw drive. For 04, 271 of 279 frames have reference poses. For 08, 4,071 of 5,177 frames have reference poses (raw 1100–5170 inclusive). Do not report those runs as cropped Odometry inputs.

See [reproduction notes](REPRODUCIBILITY.md) for validation scope and measured results. A passing artifact check establishes completeness under this protocol, not bitwise equality with a publication table.

## Method and code map

| Stage | Code | Role |
| --- | --- | --- |
| Sequence and system | [Runner](scripts/run_kitti_sequences.py), [profile](utils/config_utils.py), [worker](slam.py) | Resolve one drive, select the renderer before imports and own process shutdown. |
| Pose tracking | [Frontend](utils/slam_frontend.py), [inertial](tracking/inertial.py), [registration](tracking/registration.py), [visual](tracking/visual.py) | Propagate IMU state, register scans, update the filter and refine camera poses. |
| Local support | [Local map](tracking/local_map.py), [fusion](main/lio/lio_gaussian_lidar_fusion.py) | Use recent static LiDAR planes where the Gaussian map lacks valid support. |
| Metric depth | [Model and anchors](main/depth/monocular_static_depth.py), [adaptive surface](main/depth/adaptive_surface_depth.py) | Fit a metric affine prediction, select supported residual modes and refine inverse depth. |
| Static Gaussian map | [Backend](main/mapping/backend.py), [local pose BA](main/mapping/local_pose_ba.py), [mapper](main/mapping/mapper.py), [LiDAR constraints](main/mapping/lidar_constraints.py), [indexed training](main/mapping/gaussian_indexed_training.py) | Insert measured and predicted geometry; supervise hits and pre-hit space along projected camera rays. |
| Dynamic objects | [Association](main/dynamic/dynamic_object_association.py), [object maps](main/dynamic/dynamic_object_backend.py), [joint training](main/dynamic/dynamic_training.py) | Track object-local Gaussians, transport rigid poses and learn bounded residuals. |
| Loop closure | [Runtime](main/loop/loop_runtime.py), [map correction](main/loop/gaussian_loop_correction.py) | Apply a single map coordinate version to camera history, background and object poses. |
| Evaluation | [Trajectory](main/evaluation/trajectory_reference.py), [rendering](utils/eval_utils.py), [batch report](scripts/evaluate.py) | Keep reference data out of the optimizer and check the saved evaluation population. |

## Acknowledgements and distribution

This work builds on [MonoGS](https://github.com/muskie82/MonoGS), [Gaussian-LIC](https://github.com/APRIL-ZJU/Gaussian-LIC) and [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting). See the [source and model inventory](THIRD_PARTY.md) for attribution, distribution restrictions and upstream terms. This candidate does not claim a blanket open-source license for those components.
