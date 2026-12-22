/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#include <torch/extension.h>
#include <pybind11/stl.h>
#include "rasterize_points.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  // Keep the legacy positional call equivalent to the full-frame path.
  using pybind11::arg;
  m.def("rasterize_gaussians", &RasterizeGaussiansCUDA,
        arg("background"), arg("means3D"), arg("colors"), arg("opacity"),
        arg("scales"), arg("rotations"), arg("cov3D_precomp"), arg("sh"),
        arg("sg_axis"), arg("sg_sharpness"), arg("sg_color"), arg("sh_degree"),
        arg("sg_degree"), arg("scale_modifier"), arg("viewmatrix"), arg("projmatrix"),
        arg("tanfovx"), arg("tanfovy"), arg("kernel_size"), arg("image_height"),
        arg("image_width"), arg("campos"), arg("prefiltered"), arg("require_depth"),
        arg("debug"), arg("calibrated_pixel_centers"),
        arg("roi") = std::array<int, 4>{});
  m.def("rasterize_gaussian_radii", &RasterizeGaussianRadiiCUDA);
  m.def("replay_gaussian_colors", &ReplayGaussianColorsCUDA);
  m.def("rasterize_gaussians_backward", &RasterizeGaussiansBackwardCUDA);
  m.def("evaluate_transmittance_from_signle_view", &evaluateTransmittancefromSingleView);
  m.def("evaluate_sdf_from_signle_view", &evaluateSDFfromSingleView);
  m.def("evaluate_color_from_signle_view", &evaluateColorfromSingleView);
  m.def("mark_visible", &markVisible);
  m.def("sample_rasterized_depth", &SampleRasterizedDepthCUDA);
  m.def("sample_rasterized_depth_backward", &SampleRasterizedDepthBackwardCUDA);
}
