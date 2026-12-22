import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


def _median_cache_compile_flags(environ):
    value = environ.get("MONOGS_MEDIAN_CONTRIBUTOR_CACHE_CAPACITY")
    if value is None:
        return []
    if not value.isascii() or not value.isdigit() or int(value) > 2147483647:
        raise ValueError("MONOGS_MEDIAN_CONTRIBUTOR_CACHE_CAPACITY must be a nonnegative int")
    return ["-DMEDIAN_CONTRIBUTOR_CACHE_CAPACITY=" + str(int(value))]


def _reverse_warp_cache_compile_flags(environ):
    value = environ.get("MONOGS_REVERSE_WARP_CONTRIBUTOR_CACHE")
    if value is None:
        return []
    if not isinstance(value, str) or value not in ("0", "1"):
        raise ValueError("MONOGS_REVERSE_WARP_CONTRIBUTOR_CACHE must be ASCII 0 or 1")
    return ["-DREVERSE_WARP_CONTRIBUTOR_CACHE=" + value]


median_cache_flags = _median_cache_compile_flags(os.environ)
reverse_warp_cache_flags = _reverse_warp_cache_compile_flags(os.environ)
tile_cull_value = os.environ.get("MONOGS_CONSERVATIVE_CONIC_TILE_CULL")
if tile_cull_value is not None and tile_cull_value not in ("0", "1"):
    raise ValueError("MONOGS_CONSERVATIVE_CONIC_TILE_CULL must be ASCII 0 or 1")
tile_cull_flags = [] if tile_cull_value is None else ["-DCONSERVATIVE_CONIC_TILE_CULL=" + tile_cull_value]
tile_mask_value = os.environ.get("MONOGS_CONIC_TILE_MASK_CACHE")
if tile_mask_value is not None and tile_mask_value not in ("0", "1"):
    raise ValueError("MONOGS_CONIC_TILE_MASK_CACHE must be ASCII 0 or 1")
tile_mask_flags = [] if tile_mask_value is None else ["-DCONIC_TILE_MASK_CACHE=" + tile_mask_value]
schur_value = os.environ.get("MONOGS_CONIC_INTEGER_GLOBAL_SCHUR")
if schur_value is not None and schur_value not in ("0", "1"):
    raise ValueError("MONOGS_CONIC_INTEGER_GLOBAL_SCHUR must be ASCII 0 or 1")
schur_flags = [] if schur_value is None else ["-DCONIC_INTEGER_GLOBAL_SCHUR=" + schur_value]
wide_value = os.environ.get("MONOGS_CONIC_WIDE_TILE_MASK_CACHE")
if wide_value is not None and wide_value not in ("0", "1"):
    raise ValueError("MONOGS_CONIC_WIDE_TILE_MASK_CACHE must be ASCII 0 or 1")
wide_flags = [] if wide_value is None else ["-DCONIC_WIDE_TILE_MASK_CACHE=" + wide_value]
coop_value = os.environ.get("MONOGS_CONIC_COOPERATIVE_WIDE_CULL")
if coop_value is not None and coop_value not in ("0", "1"):
    raise ValueError("MONOGS_CONIC_COOPERATIVE_WIDE_CULL must be ASCII 0 or 1")
coop_flags = [] if coop_value is None else ["-DCONIC_COOPERATIVE_WIDE_CULL=" + coop_value]
rasterizer_cache_flags = median_cache_flags + reverse_warp_cache_flags + tile_cull_flags + tile_mask_flags + schur_flags + wide_flags + coop_flags
far_clip_value = os.environ.get("MONOGS_CAMERA_FAR_CLIP_150")
if far_clip_value not in (None, "0", "1"):
    raise ValueError("MONOGS_CAMERA_FAR_CLIP_150 must be ASCII 0 or 1")
camera_clip_flags = ["-DMONOGS_CAMERA_FAR_CLIP_150"] if far_clip_value == "1" else []


setup(
    name="diff_gaussian_rasterization",
    packages=["diff_gaussian_rasterization"],
    ext_modules=[
        CUDAExtension(
            name="diff_gaussian_rasterization._C",
            sources=[
                "cuda_rasterizer/rasterizer_impl.cu",
                "cuda_rasterizer/render_forward.cu",
                "cuda_rasterizer/render_backward.cu",
                "cuda_rasterizer/sample_forward.cu",
                "cuda_rasterizer/sample_backward.cu",
                "rasterize_points.cu",
                "ext.cpp",
            ],
            extra_compile_args={
                "cxx": rasterizer_cache_flags,
                "nvcc": [
                    "-O3",
                    "--use_fast_math",
                    "-std=c++17",
                    "--extended-lambda",
                    # "--Werror=all-warnings",
                    "--expt-relaxed-constexpr",
                    "-I" + os.path.join(
                        os.path.dirname(os.path.abspath(__file__)),
                        "third_party/glm/",
                    ),
                ] + rasterizer_cache_flags + camera_clip_flags,
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
