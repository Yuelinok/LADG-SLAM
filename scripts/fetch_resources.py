#!/usr/bin/env python3
"""Fetch external dependencies into ignored paths, or verify them offline."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "submodules/simple-knn": ("https://gitlab.inria.fr/bkerbl/simple-knn.git",
                              "44f764299fa305faf6ec5ebd99939e0508331503"),
    "submodules/rasterizer/third_party/glm": ("https://github.com/g-truc/glm.git",
                                              "5c46b9c07008ae65cb81ab79cd677ecc1934b903"),
    "submodules/sam2": ("https://github.com/facebookresearch/sam2.git",
                        "2b90b9f5ceec907a1c18123530e92e794ad901a4"),
    "submodules/Depth-Anything-V2": ("https://github.com/DepthAnything/Depth-Anything-V2.git",
                                     "a561b849ebae10a6f5ef49e26c83cbbcd36c71bf"),
}
WEIGHTS = {
    "submodules/sam2/checkpoints/sam2.1_hiera_base_plus.pt": (
        "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt",
        "a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5"),
    "checkpoints/depth_anything_v2_metric_vkitti_vits.pth": (
        "https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Small/"
        "resolve/main/depth_anything_v2_metric_vkitti_vits.pth",
        "9203e538d35255c90dda4b7fedb47ff33fe725497bcca3b1e53b3a65ee63f0cb"),
}
SKY_MODEL = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
SKY_REVISION = "21b3847fae21ddee674abd31129307b6a1235bd9"


# For source archives without Git metadata, compare the code and model config
# against the files used for local validation, not downloaded checkpoints.
ARCHIVES = {
    "simple-knn": (("*.h", "*.cu", "*.cpp", "setup.py"),
                   "fa8d475cc6103af5a68e6638fb98ba54e679b1cfb684762906bd6432cac7d7fc"),
    "glm": (("glm/**/*.hpp", "glm/**/*.inl", "glm/**/*.h"),
            "de34d7e87fb1fdc4575cf2517572ea21032124d9ce2dca217fb10bb6a5897554"),
    "sam2": (("sam2/**/*.py", "sam2/configs/sam2.1/sam2.1_hiera_b+.yaml"),
             "71718bedb16a8da50e5c854efd89f16835028d6ce58616abba345be2cbef6dff"),
    "Depth-Anything-V2": (("metric_depth/depth_anything_v2/**/*.py",),
                          "fee4800f615fba7faab7fce4c7af42b062909fa0a2f784554f8d3f89e4a54362"),
}


def check_source(path, revision):
    if not path.is_dir():
        raise FileNotFoundError(f"Missing source: {path}")
    if (path / ".git").exists():
        head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True)
        if head.strip() != revision:
            raise ValueError(f"{path} is not at {revision}; no files were overwritten")
        subprocess.run(["git", "-C", str(path), "diff", "--quiet", "HEAD", "--"], check=True)
        print(f"Verified {path.name} at {revision}")
        return
    patterns, expected = ARCHIVES[path.name]
    files = {p for pattern in patterns for p in path.glob(pattern) if p.is_file()}
    digest = hashlib.sha256()
    for item in sorted(files):
        digest.update(item.relative_to(path).as_posix().encode() + bytes(1))
        digest.update(hashlib.sha256(item.read_bytes()).digest())
    if digest.hexdigest() != expected:
        raise ValueError(f"Unrecognized unpacked source in {path}; expected upstream {revision}")
    print(f"Verified local source archive: {path.name}")


def source(path, url, revision, offline):
    if not path.exists() and not offline:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            checkout = Path(tmp) / "source"
            subprocess.run(["git", "init", "-q", str(checkout)], check=True)
            subprocess.run(["git", "fetch", "--depth=1", url, revision], cwd=checkout, check=True)
            subprocess.run(["git", "checkout", "--detach", revision], cwd=checkout, check=True)
            checkout.rename(path)
    check_source(path, revision)


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}; check the model variant and download")
    print(f"Verified SHA-256: {path.name}")


def weight(path, url, expected, offline):
    if path.exists() or offline:
        verify(path, expected)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / path.name
        with urlopen(url, timeout=90) as response, pending.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        verify(pending, expected)
        pending.rename(path)


def models(offline):
    import torch
    from huggingface_hub import snapshot_download

    if not (ROOT / "submodules/sam2/sam2/__init__.py").is_file():
        raise ValueError("Fetch sources before installing weights")
    for name, (url, digest) in WEIGHTS.items():
        weight(ROOT / name, url, digest, offline)
    alexnet = "alexnet-owt-7be5be79.pth"
    weight(Path(torch.hub.get_dir()) / "checkpoints" / alexnet,
           "https://download.pytorch.org/models/" + alexnet,
           "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02", offline)
    files = ["config.json", "preprocessor_config.json", "pytorch_model.bin"]
    cache = snapshot_download(SKY_MODEL, revision=SKY_REVISION, allow_patterns=files,
                              local_files_only=offline)
    for filename in files:
        if not (Path(cache) / filename).is_file():
            raise FileNotFoundError(f"Missing SegFormer asset: {filename}")
    print(f"Verified SegFormer snapshot {SKY_REVISION}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", action="store_true", help="Fetch external source checkouts")
    parser.add_argument("--models", action="store_true", help="Fetch weights for the default configuration")
    parser.add_argument("--check", action="store_true", help="Offline check only, no downloads")
    args = parser.parse_args()
    if args.sources or not args.models:
        for name, (url, revision) in SOURCES.items():
            try:
                source(ROOT / name, url, revision, args.check)
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                parser.error(f"{name}: {error}. Provide the pinned source at {name} and retry.")
    if args.models or not args.sources:
        models(args.check)


if __name__ == "__main__":
    main()
