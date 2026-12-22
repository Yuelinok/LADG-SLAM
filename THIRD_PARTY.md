# Third-party code, models and data

**Release status: the combined v1.1 source tree is not cleared for public redistribution.**
This inventory identifies the components and their terms. It does not grant a new
license, change the upstream terms, or establish that the project authors have
additional permission. A public repository, source archive and prebuilt wheel
are all forms of distribution; reporting research results is a separate question.

## For researchers

Use a source copy you are authorized to access. The [MonoGS agreement](LICENSE.md)
limits use of its non-BSD elements to non-commercial internal or academic research
and restricts access, copying, modification and transfer (§§1–3). Read the
single-computer/server and personal-access conditions before sharing an installation.
For publications, §2(f) calls for identifying the software, including the relevant
copyright notices, acknowledging the license from Imperial College London and
providing Imperial a copy of the publication. Schedule 1 identifies Matsuki et al.,
*Gaussian Splatting SLAM* (CVPR 2024). Cite the methods and datasets actually used.
Permission to publish results is not permission to publish the implementation or
redistribute input data.

## For maintainers: source in this tree

| Component | Evidence and release decision |
| --- | --- |
| MonoGS-derived runtime, tracking, utilities and GUI integration | **Hold.** The [upstream agreement](https://github.com/muskie82/MonoGS/blob/main/LICENSE.md) does not give a general public redistribution right for this modified framework. Document applicable written permission or replace the affected implementation before distributing it. The BSD section covers identified BSD elements, not every file in this repository. |
| Gaussian-LIC Python mapping backend | **Hold the combined distribution.** [APRIL-ZJU/Gaussian-LIC](https://github.com/APRIL-ZJU/Gaussian-LIC#license) declares GPLv3. The originating project’s backend documentation explicitly adopts the same terms for the Python port, including the [mapper](main/mapping/mapper.py), [depth processing](main/mapping/depth_processing.py), [loss](main/mapping/mapping_loss.py), [configuration](main/mapping/mapping_config.py) and [worker](main/mapping/backend.py). Removing the upstream C++ checkout does not remove this provenance. |
| Gaussian models, renderer and utilities | **Conditional for the covered portions.** [GraphDeco 3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/LICENSE.md) is for non-commercial research/evaluation. Keep the [complete license](licenses/Gaussian-Splatting.md), original notices and use restrictions (§§3–5). Check changes from other sources separately. |
| [Multi-view pruning](main/mapping/multiview_pruning.py) | The optional high-error scoring rule was described in the source as FastGS-style pruning. The [default policy](main/mapping/validated_vcp.py) instead measures contribution over valid pixels and validates candidate removals against RGB and depth. Neither path imports an external FastGS package. |
| [Modified rasterizer](submodules/rasterizer/) | **Review mixed origins before release.** The [pose-gradient fork](https://github.com/rmurai0610/diff-gaussian-rasterization-w-pose) builds on [GraphDeco](https://github.com/graphdeco-inria/diff-gaussian-rasterization). Keep the [rasterizer license](submodules/rasterizer/LICENSE.md) and all notices below. This is a modified implementation, not a stock upstream release. |
| [Exact sparse Adam](submodules/exact-sparse-adam/) and [Python adapter](main/mapping/exact_sparse_adam.py) | **Hold pending authorship review.** No standalone license or upstream provenance was found for the CUDA kernel, binding, build script or adapter. Confirm ownership, rights to any adapted code and a distribution license. Matching PyTorch arithmetic does not establish provenance or confer a PyTorch license. |
| [OpenGL viewer](gui/gl_render/) | **Notice required.** [Li Ma’s viewer](https://github.com/limacv/GaussianSplattingViewer/blob/main/LICENSE) uses MIT. Retain the [copyright and permission notice](gui/gl_render/LICENSE). This does not cover the surrounding MonoGS GUI. |

The [GPLv3 text](licenses/GPL-3.0.txt) explains the distinction between private use
and conveying copies. For a covered combined work, §§4–6 and 10 require, as
applicable, preserving notices, marking changes and dates, licensing the whole
under GPLv3, providing corresponding source for binaries and not adding further
restrictions. A research-only clause cannot simply be added to that grant.
Resolve the scope and compatibility of the integrated code, including any
necessary additional permissions, before release (§12). Separate directories
or a single top-level license do not resolve this issue.

### Notices inside the renderer

- The rasterizer’s four `sample_forward` and `sample_backward` CUDA source/header
  files match the inspected [Geometry-Grounded Gaussian Splatting](https://github.com/HKUST-SAIL/Geometry-Grounded-Gaussian-Splatting)
  checkout. The forward files also credit [Gaussian Opacity Fields](https://github.com/autonomousvision/gaussian-opacity-fields).
  Both projects publish the Gaussian-Splatting terms
  ([geometry](https://github.com/HKUST-SAIL/Geometry-Grounded-Gaussian-Splatting/blob/main/LICENSE.md),
  [opacity](https://github.com/autonomousvision/gaussian-opacity-fields/blob/main/LICENSE.md)).
- The two backward CUDA implementations reference
  [gsplat warp reductions](https://github.com/nerfstudio-project/gsplat/blob/65042cc501d1cdbefaf1d6f61a9a47575eec8c71/gsplat/cuda/include/Utils.cuh#L94).
  Retain [Apache 2.0](licenses/Apache-2.0.txt), applicable attributions and any
  applicable NOTICE text; mark modifications to covered files.
- [auxiliary.h](submodules/rasterizer/cuda_rasterizer/auxiliary.h) incorporates
  modified [GLM routines](https://github.com/g-truc/glm/blob/33b4a621a697a305bc3a7610d290677b96beb181/glm/gtx/pca.inl).
  Keep the [GLM terms](licenses/GLM.txt) even though users obtain the full
  [GLM headers](https://github.com/g-truc/glm) separately. The source references
  identify snippets, not a verified pin for the complete build.
- Preserve NVIDIA’s three-clause BSD notice in
  [helper_math.h](submodules/rasterizer/cuda_rasterizer/helper_math.h) and the
  PlenOctree authors’ two-clause BSD notice in [sh_utils.py](gaussian_splatting/utils/sh_utils.py),
  including their binary-distribution conditions. The [SSIM notice](licenses/pytorch-ssim-MIT.txt)
  reproduces standard MIT terms with the credit from §6 of the Gaussian-Splatting
  license; [pytorch-ssim](https://github.com/Po-Hsun-Su/pytorch-ssim/blob/master/LICENSE.txt)
  identifies MIT.

## Obtain separately

The following are not included as third-party packages, model weights or datasets.
Use the exact model card and license for each download; code licenses do not
automatically cover checkpoints, labels, predictions or derived assets.

| Resource | Source and scope |
| --- | --- |
| simple-knn | The Gaussian model imports `simple_knn._C`. Use the [Inria repository](https://gitlab.inria.fr/bkerbl/simple-knn) referenced by [MonoGS](https://github.com/muskie82/MonoGS/blob/main/.gitmodules). The inspected headers restrict use to non-commercial research/evaluation and refer to a license file absent from that checkout. Verify the exact revision’s terms before redistributing source or binaries. |
| SAM 2.1 | [Meta’s license notes](https://github.com/facebookresearch/sam2#license) identify Apache 2.0 for the official checkpoints, including Hiera Base Plus. The optional connected-component code has [separate terms](https://github.com/facebookresearch/sam2/blob/main/LICENSE_cctorch). |
| SegFormer | The [NVIDIA Cityscapes B0 card](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024) labels its license “other”. [NVIDIA’s source terms](https://github.com/NVlabs/SegFormer/blob/master/LICENSE) restrict use to non-commercial research/evaluation. Verify weight rights separately; loading through Transformers does not change them. |
| MotionBEV | The [upstream code](https://github.com/xieKKKi/MotionBEV) is MIT (Jiapeng Xie, 2023). This pipeline consumes per-scan predictions. Obtain or generate them separately and verify dataset, checkpoint and label rights. |
| Depth Anything V2 | The [metric VKITTI Small model](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Small) lists Apache 2.0. Do not transfer this designation to other sizes: the [project](https://github.com/DepthAnything/Depth-Anything-V2#license) distinguishes Base, Large and Giant as CC BY-NC 4.0. |
| KITTI and trajectory references | [KITTI](https://www.cvlibs.net/datasets/kitti/) specifies [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) for its datasets and benchmarks. Attribute the authors and observe non-commercial and share-alike conditions for covered adaptations. Establish rights to any independently supplied reference trajectories separately. |
| Evaluation and runtime dependencies | Review the actual installed versions, including [evo (GPLv3)](https://github.com/MichaelGrupp/evo/blob/master/LICENSE), [LPIPS](https://github.com/richzhang/PerceptualSimilarity/blob/master/LICENSE), its pretrained assets, PyTorch and CUDA. A dependency list is not permission to repackage an environment. |

For an independently distributable subset, identify the files and their owners,
preserve all applicable notices, and exclude unresolved code and external assets.
Record the actual source revisions and changes used for that subset. This inventory
does not claim a verified upstream revision for every local modification.
