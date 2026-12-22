#!/usr/bin/env bash
# Build locally, never replace a system or environment-wide renderer.
set -euo pipefail
cd "$(dirname "$0")/.."
project_dir="$PWD"
python_bin="${PYTHON:-python}"
export MAX_JOBS="${MAX_JOBS:-2}"
case "${1:-}" in
    --paper)
        # Match the reference machine's fat binaries even if the shell sets
        # TORCH_CUDA_ARCH_LIST to a narrower value.
        export TORCH_CUDA_ARCH_LIST="8.6;8.9"
        ;;
    "") ;;
    *) echo "Usage: bash scripts/build_extensions.sh [--paper]" >&2; exit 2 ;;
esac

for source in submodules/rasterizer/third_party/glm/glm/glm.hpp submodules/simple-knn/setup.py; do
    if [[ ! -f "$source" ]]; then
        echo "Missing $source. Run python scripts/fetch_resources.py --sources first." >&2
        exit 1
    fi
done
"$python_bin" -c 'from torch.utils.cpp_extension import CUDA_HOME; assert CUDA_HOME, "Set CUDA_HOME to the CUDA toolkit containing nvcc"'

# Keep object directories separate: a reused 100 m object breaks the 150 m variant.
cd "$project_dir/submodules/rasterizer"
MONOGS_CAMERA_FAR_CLIP_150=0 "$python_bin" setup.py build_ext --force --inplace --build-temp build/standard/temp
MONOGS_CAMERA_FAR_CLIP_150=1 "$python_bin" setup.py build_py --build-lib build/large_map_far150 \
    build_ext --force --build-lib build/large_map_far150 --build-temp build/large_map_far150/temp
if [[ "${1:-}" == "--paper" ]]; then
    export TORCH_CUDA_ARCH_LIST=8.6
fi
cd "$project_dir/submodules/exact-sparse-adam"
"$python_bin" setup.py build_ext --force --inplace
cd "$project_dir/submodules/simple-knn"
mkdir -p simple_knn
"$python_bin" setup.py build_ext --force --inplace

# Import both variants in separate interpreters, as the sequence runner does.
cd "$project_dir"
for variant in submodules/rasterizer submodules/rasterizer/build/large_map_far150; do
    "$python_bin" - "$variant" <<'PY'
import sys
from pathlib import Path
import torch

root = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(root), "submodules/exact-sparse-adam", "submodules/simple-knn"]
from diff_gaussian_rasterization import _C
import _exact_sparse_adam_cuda
from simple_knn import _C as knn

if Path(_C.__file__).resolve().parent.parent != root:
    raise RuntimeError(f"Wrong renderer: {_C.__file__}")
for mod, key in ((_C, 'rasterize_gaussian_radii'), (_C, 'replay_gaussian_colors'),
                 (_exact_sparse_adam_cuda, 'update'), (knn, 'distCUDA2')):
    if not callable(getattr(mod, key, None)):
        raise RuntimeError(f"{mod.__file__}: missing {key}")
print(f"Verified: {_C.__file__}, {_exact_sparse_adam_cuda.__file__}, {knn.__file__}")
PY
done
