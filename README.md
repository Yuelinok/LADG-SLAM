<h1 align="center">LADG-SLAM</h1>

<p align="center">
  <strong>LiDAR-Assisted Gaussian SLAM With Observation-Adaptive Depth Refinement<br>
  and Dynamic Mapping for Large-Scale Outdoor Scenes</strong>
</p>

<p align="center">
  Yuelin Yuan · Zongnan Li · Xiaohui Liu<sup>*</sup> · Menghao Qian · Guirong Xu · Chenzhong Liao
</p>

<p align="center">
  National Key Laboratory for Positioning, Navigation and Timing Technology<br>
  College of Electronic Science and Engineering, National University of Defense Technology<br>
  Changsha 410073, China
</p>

<p align="center">
  <a href="#3-installation">Installation</a> ·
  <a href="#4-dataset-preparation">Dataset</a> ·
  <a href="#52-quick-start">Quick start</a> ·
  <a href="#6-evaluation">Evaluation</a> ·
  <a href="#7-citation">Citation</a> ·
  <a href="#10-contact">Contact</a>
</p>

<p align="center">
  <a href="docs/framework.png"><img src="docs/framework.png" width="100%" alt="LADG-SLAM combines monocular images, LiDAR scans, motion segmentation and inertial measurements for pose estimation, depth refinement, ray-space regularization and static and dynamic Gaussian mapping."></a>
  <br>
  <em>Figure 1. Overall framework of LADG-SLAM.</em>
</p>

## 1. Introduction

LADG-SLAM estimates camera motion and reconstructs outdoor scenes from synchronized monocular images, LiDAR scans and inertial measurements. It maintains a static map of the environment and a separate Gaussian model for each tracked moving object. At each frame, the renderer places the moving objects in the world and renders them together with the background.

- **[Observation-adaptive depth refinement](main/depth/adaptive_surface_depth.py).** Sparse LiDAR measurements calibrate the scale and offset of monocular depth. A surface graph then propagates local corrections into regions beyond the LiDAR field of view.
- **[Sparse ray-space regularization](main/mapping/lidar_constraints.py).** Projected LiDAR returns constrain both the observed surface and the free space in front of it along camera rays. This discourages floating Gaussians and spurious foreground surfaces.
- **[Object-centric dynamic mapping](main/dynamic/dynamic_object_backend.py).** Each object has a local Gaussian map. A rigid pose describes its overall motion, while a residual network predicts local displacements.

## 2. 📮 Updates

- **2026.12.22** — The KITTI runner now supports static and dynamic mapping from [one configuration](config.yaml). We verified the full dynamic pipeline on [sequences 04 and 08](REPRODUCIBILITY.md#scope-of-evidence).

## 3. Installation

### 3.1 Prerequisites

We tested on Linux x86-64 with an NVIDIA RTX 4090 D (24 GiB), Python 3.8.20, PyTorch 2.4.1 (CUDA 12.1), torchvision 0.19.1 and the CUDA 12.4 toolkit.

Install Git, Bash, Conda, a compatible NVIDIA driver, a C++17 compiler and the OpenGL libraries required by Open3D. Building the extensions requires `nvcc` from the CUDA toolkit in addition to the PyTorch wheels.

### 3.2 Environment Setup

Run the following commands from the root of the [LADG-SLAM repository](https://github.com/Yuelinok/LADG-SLAM):

```bash
conda env create -f environment.yml
conda activate gaussian-slam-paper
python -m pip check
```

### 3.3 CUDA Extensions

Fetch the pinned sources for simple-knn, GLM, SAM 2 and Depth Anything V2. Then build the sparse Adam optimizer, nearest-neighbor kernel and both rasterizer variants locally.

```bash
python scripts/fetch_resources.py --sources
bash scripts/build_extensions.sh
```

For the RTX 4090 D reference build, use `bash scripts/build_extensions.sh --paper` **instead of** the second command. For other GPUs, use the default build and check any existing `TORCH_CUDA_ARCH_LIST` setting. If the build cannot find `nvcc`, set `CUDA_HOME` to the toolkit root. Use `MAX_JOBS=1` to reduce peak build memory.

### 3.4 Pretrained Models

```bash
python scripts/fetch_resources.py --models
python scripts/fetch_resources.py --check
python -m unittest discover -s main/tests
```

The [resource script](scripts/fetch_resources.py) downloads SAM 2.1 Hiera Base Plus, Depth Anything V2 Metric VKITTI Small, SegFormer B0 (Cityscapes) and AlexNet weights for LPIPS. If you customize `HF_HOME` or `TORCH_HOME`, use the same settings during download and execution.

The offline `--check` verifies the default sources and model files. Prepare KITTI data and MotionBEV predictions separately.

## 4. Dataset Preparation

### 4.1 KITTI Dataset

Use the **synced and rectified** [KITTI Raw drives](https://www.cvlibs.net/datasets/kitti/raw_data.php) with their date-specific calibration files. For trajectory evaluation, also download the [KITTI Odometry training poses](https://www.cvlibs.net/datasets/kitti/eval_odometry.php). Reference poses are used for evaluation only.

Start with sequence **04**. Add **08** to test the large-map configuration.

| Odometry ID | Raw drive | Input frames | Raw frame IDs with reference poses |
| :---: | :--- | ---: | :--- |
| 04 | `2011_09_30_drive_0016_sync` | 279 | 0–270 |
| 08 | `2011_09_30_drive_0028_sync` | 5,177 | 1100–5170 |

Set the two paths below to the extracted datasets. The raw root can contain `<date>/<drive>`, `<drive>/<date>/<drive>` or `<drive>`. Place the calibration files in the drive directory or its parent.

```bash
export KITTI_RAW=/path/to/kitti/raw
export KITTI_POSES=/path/to/kitti/odometry/poses

python scripts/prepare_kitti.py \
  --dataset-root "$KITTI_RAW" --poses-root "$KITTI_POSES" \
  --output-root data/kitti --sequences 04
```

Use `--sequences 04 08` for both examples, or omit `--sequences` to prepare [all ten supported drives](REPRODUCIBILITY.md#what-was-checked). Omit `--poses-root` if you do not need trajectory evaluation.

With `--output-root`, the [preparation script](scripts/prepare_kitti.py) links the sensor files, writes timestamp manifests and converts reference poses to camera 02. It preserves existing manifests and references. Use a new output directory if you change the input data or reference clock.

### 4.2 Motion Segmentation

Dynamic mapping requires **one MotionBEV prediction file per raw LiDAR scan**. To generate predictions, follow the [MotionBEV instructions](https://github.com/xieKKKi/MotionBEV#usage) in a separate environment. Generate sequential polar residuals for the full drive, then run SemanticKITTI inference with the matching checkpoint.

- Keep the original scan IDs and point order. Each `.label` file contains one little-endian `uint32` per LiDAR point. A semantic ID greater than 250 in the lower 16 bits indicates motion.
- Use the two-digit sequence ID or full dated drive name for the prediction directory. Both six- and ten-digit filenames are accepted.
- **Do not crop sequence 08 to the Odometry reference interval.** Predictions must start at raw frame 0 and cover all 5,177 scans, including the first 1,100 frames without reference poses.

### 4.3 Directory Structure

With the default paths, the prepared inputs for sequence 04 look like this:

```text
data/
├── kitti/
│   ├── 2011_09_30_drive_0016_sync/
│   │   ├── image_02/          # data/, timestamps.txt, rgb.txt
│   │   ├── velodyne_points/   # data/, timestamps.txt, lidar.txt
│   │   ├── oxts/              # data/, timestamps.txt
│   │   ├── calib_cam_to_cam.txt
│   │   ├── calib_velo_to_cam.txt
│   │   └── calib_imu_to_velo.txt
│   └── gt/
│       └── 2011_09_30_drive_0016_sync_Ours.txt
└── motionbev/
    └── sequences/04/predictions/
        ├── 000000.label
        ├── 000001.label
        └── ...
```

## 5. Run

### 5.1 Configuration

Edit [config.yaml](config.yaml) once for your data and storage locations. The runner selects the mapping settings by sequence ID. You do not need a separate YAML file for each drive.

| Setting | Default | Purpose |
| :--- | :--- | :--- |
| `paths.dataset_root` | `data/kitti` | Prepared raw drives |
| `paths.gt_root` | `data/kitti/gt` | Optional camera-02 reference trajectories |
| `paths.motionbev_root` | `data/motionbev` | Per-scan motion predictions |
| `paths.output_root` | `results` | Logs, trajectories, maps, renders and scores |
| `paths.cache_root` | `cache` | Temporary mapping data |

Relative paths in the YAML start at the project root, except `paths.sam2_checkpoint`, which is relative to the SAM 2 checkout. For long drives, place outputs and caches on a volume with enough free space. You can override these paths with `--output-root` and `--cache-root`.

### 5.2 Quick Start

Check the inputs for sequence 04, then run the full sequence:

```bash
python scripts/run_kitti_sequences.py --sequences 04 --dynamic --dry-run
python scripts/run_kitti_sequences.py --sequences 04 --dynamic
```

The dry run checks the sensor files and calibration, then verifies that each scan has a prediction file of the expected size. It does not load models or test CUDA. Each command prints a separate **Batch directory**. Use the second directory for evaluation. Its `summary.json` records the run status; `seq04/config.yaml` and `seq04/console.log` contain the resolved settings and worker output.

### 5.3 Dynamic SLAM

Run both groups below to reconstruct the background and moving objects on all ten drives. The runner enables observation-adaptive depth refinement by default.

```bash
# Standard drives
python scripts/run_kitti_sequences.py --sequences 01 04 05 06 07 09 10 --dynamic

# Large maps: 150 m camera clipping distance and a map-size-dependent training budget
python scripts/run_kitti_sequences.py --sequences 00 02 08 --dynamic
```

Sequence 03 is outside this protocol. The [reproduction notes](REPRODUCIBILITY.md) document the original command aliases, sequence mapping and validation scope.

### 5.4 Static SLAM

```bash
python scripts/run_kitti_sequences.py --sequences 04 --static
```

Static mode reconstructs only the background. It skips the MotionBEV label check but can still use foreground masks when available. It does not disable sky segmentation.

## 6. Evaluation

Set `BATCH` to the **completed run's batch directory**, not its `seq04` subdirectory. The [evaluator](scripts/evaluate.py) reads saved results without rerunning SLAM.

```bash
BATCH=/path/to/completed/batch
python scripts/evaluate.py "$BATCH"
python scripts/evaluate.py "$BATCH" --csv scores.csv
```

To combine the two dynamic runs, set `STANDARD_BATCH` and `LARGE_BATCH` to their respective batch directories:

```bash
python scripts/evaluate.py "$STANDARD_BATCH" "$LARGE_BATCH" --csv all_drives.csv
```

The two batches must use the same mode and have no overlapping sequences. Choose a new CSV filename each time. A `PASS` means the saved records are complete and consistent. Missing evidence, such as a reference trajectory, produces `UNVERIFIED`; a failed run or contradictory records produce `FAILED`.

### 6.1 Trajectory Accuracy

The evaluator reports absolute trajectory error (ATE) as translation RMSE and maximum error in meters, separately for keyframes and all estimated frames. Each trajectory is aligned to its reference with a global Sim(3) transform. Only poses matched within 0.1 s contribute to the score. Check the matched and estimated pose counts when comparing runs.

### 6.2 Rendering Quality

The evaluator reports **PSNR** (dB, higher is better), **SSIM** (higher is better) and **LPIPS** (lower is better) for two pixel sets: the LiDAR-valid region and the SAM 2 non-sky region. Compare results under the same mask. Scores come from the original floating-point renders at the final estimated poses, not the exported PNG previews.

## 7. Citation

If you use LADG-SLAM in your research, please cite the manuscript:

```bibtex
@unpublished{yuan_ladg_slam,
  title  = {{LADG-SLAM}: {LiDAR}-Assisted Gaussian {SLAM} With Observation-Adaptive Depth Refinement and Dynamic Mapping for Large-Scale Outdoor Scenes},
  author = {Yuan, Yuelin and Li, Zongnan and Liu, Xiaohui and Qian, Menghao and Xu, Guirong and Liao, Chenzhong},
  note   = {Manuscript},
  url    = {https://github.com/Yuelinok/LADG-SLAM}
}
```

## 8. Acknowledgements

LADG-SLAM builds on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [MonoGS](https://github.com/muskie82/MonoGS) and [Gaussian-LIC](https://github.com/APRIL-ZJU/Gaussian-LIC). Parts of the SLAM framework and viewer are adapted from MonoGS, made available under licence from Imperial College London.

We thank the authors of [SAM 2](https://github.com/facebookresearch/sam2), [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) and [MotionBEV](https://github.com/xieKKKi/MotionBEV) for sharing their code and models.

## 9. License

The [inherited MonoGS license](LICENSE.md) applies to the components it covers. Other components retain their respective licenses. The combined source tree has not been cleared for public redistribution. See [third-party notices](THIRD_PARTY.md) for component-specific terms and attribution.

## 10. Contact

- **Yuelin Yuan** (first author) — [Y1966026059@163.com](mailto:Y1966026059@163.com)
- **Xiaohui Liu**<sup>*</sup> (corresponding author) — [liuxh@nudt.edu.cn](mailto:liuxh@nudt.edu.cn)

For implementation questions, please [open an issue](https://github.com/Yuelinok/LADG-SLAM/issues) with the sequence ID, command, environment and relevant log excerpt.
