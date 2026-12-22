"""Build the original local SAM2 models inside their isolated worker only.

No package installation, source rewriting, or environment changes are performed.
The self-contained model YAML is instantiated without optional Hydra/IOPath.
Importing this module does not import Torch, SAM2, Hydra, or IOPath.
"""
import builtins
import hashlib
import importlib
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import re
import sys
import types


ROOT = Path(__file__).resolve().parents[2]
_FLOAT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)[eE][+-]?[0-9]+")
_REPORT = {}


def _path(value, default):
    path = Path(value or default).expanduser()
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def _repo_path(value, default, repo):
    path = Path(value or default).expanduser()
    return (repo / path).resolve() if not path.is_absolute() else path.resolve()


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class _LocalPathManager:
    @staticmethod
    def open(path, *args, **kwargs):
        path = os.fspath(path)
        if not isinstance(path, str) or "://" in path:
            raise ValueError("SAM2 worker supports local files only")
        return builtins.open(path, *args, **kwargs)


def _imports(repo):
    package_path = str(repo / "sam2")
    if "sam2" in sys.modules:
        if package_path not in list(getattr(sys.modules["sam2"], "__path__", [])):
            raise RuntimeError("A different SAM2 checkout is already imported")
    else:
        # Original __init__ only registers Hydra's config catalog. Model code is
        # still imported directly from the user's unchanged source files.
        package = types.ModuleType("sam2")
        package.__path__ = [package_path]
        package.__file__ = str(repo / "sam2" / "__init__.py")
        package.__package__ = "sam2"
        package.__spec__ = importlib.machinery.ModuleSpec("sam2", None, is_package=True)
        package.__spec__.submodule_search_locations = package.__path__
        sys.modules["sam2"] = package
    available = "iopath" in sys.modules or importlib.util.find_spec("iopath") is not None
    if not available:
        package = types.ModuleType("iopath")
        package.__path__ = []
        package._local_file_adapter = True
        common = types.ModuleType("iopath.common")
        common.__path__ = []
        file_io = types.ModuleType("iopath.common.file_io")
        file_io.g_pathmgr = _LocalPathManager()
        common.file_io, package.common = file_io, common
        sys.modules.update({"iopath": package, "iopath.common": common,
                            "iopath.common.file_io": file_io})
    _REPORT["iopath_adapter"] = bool(getattr(sys.modules.get("iopath"),
                                            "_local_file_adapter", False))


def _instantiate(spec):
    # PyYAML's YAML 1.1 resolver otherwise leaves 1e-6 as a string.
    if isinstance(spec, str) and _FLOAT.fullmatch(spec):
        return float(spec)
    if isinstance(spec, list):
        return [_instantiate(value) for value in spec]
    if not isinstance(spec, dict):
        return spec
    directives = [key for key in spec if key.startswith("_") and key != "_target_"]
    if directives:
        raise ValueError("Unsupported SAM2 YAML directives: %r" % directives)
    if "_target_" not in spec:
        return {key: _instantiate(value) for key, value in spec.items()}
    target = spec["_target_"]
    if not target.startswith("sam2."):
        raise ValueError("Only original SAM2 model classes are supported")
    module, name = target.rsplit(".", 1)
    return getattr(importlib.import_module(module), name)(**{
        key: _instantiate(value) for key, value in spec.items() if key != "_target_"
    })


def _validate_checkpoint(model, payload, checkpoint, config_path):
    """Reject a mismatched architecture before loading any parameter values."""
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), dict):
        raise ValueError("SAM2 checkpoint must contain a model state dictionary: " +
                         str(checkpoint))
    state = payload["model"]
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected), key=str)
    mismatches = []
    for key in sorted(set(expected) & set(state)):
        wanted = tuple(expected[key].shape)
        shape = getattr(state[key], "shape", None)
        found = tuple(shape) if shape is not None else None
        if found != wanted:
            mismatches.append("%s: checkpoint=%s, YAML=%s" % (key, found, wanted))
    if missing or unexpected or mismatches:
        details = []
        if mismatches:
            details.append("tensor shapes: " + "; ".join(mismatches[:3]))
        if missing:
            details.append("missing keys (%d): %s" % (len(missing), missing[:3]))
        if unexpected:
            details.append("unexpected keys (%d): %s" % (len(unexpected), unexpected[:3]))
        raise ValueError(
            "SAM2 checkpoint/model YAML mismatch: checkpoint=%s; model_config=%s. "
            "Use the matching official pair: sam2.1_hiera_small.pt with "
            "sam2.1_hiera_s.yaml, or sam2.1_hiera_base_plus.pt with "
            "sam2.1_hiera_b+.yaml. %s" % (checkpoint, config_path, ". ".join(details)))
    return {"state_dict_keys": len(expected), "tensor_shapes_match": True}


def _architecture_report(model):
    trunk = model.image_encoder.trunk
    return {
        "backbone_class": type(trunk).__name__,
        "embed_dim": int(trunk.patch_embed.proj.out_channels),
        "num_blocks": len(trunk.blocks),
        "stage_ends": list(trunk.stage_ends),
        "stage_attention_heads": [int(trunk.blocks[index].attn.num_heads)
                                  for index in trunk.stage_ends],
    }


def build_predictor(config=None, kind="video", device=None):
    """Strictly load the real checkpoint; call only in the spawned SAM2 worker."""
    import yaml
    import torch

    training = (config or {}).get("Training", config or {})
    repo = _path(training.get("sam2_repo_path"), "submodules/sam2")
    checkpoint = _repo_path(training.get("sam2_checkpoint"),
                            "checkpoints/sam2.1_hiera_small.pt", repo)
    config_path = _repo_path(training.get("sam2_model_config"),
                             "sam2/configs/sam2.1/sam2.1_hiera_s.yaml", repo)
    if not (repo / "sam2" / "__init__.py").is_file():
        raise FileNotFoundError("SAM2 checkout missing: " + str(repo))
    if not checkpoint.is_file():
        raise FileNotFoundError("SAM2 checkpoint missing: " + str(checkpoint))
    if not config_path.is_file():
        raise FileNotFoundError("SAM2 model YAML missing: " + str(config_path))
    if kind not in ("image", "video"):
        raise ValueError("kind must be image or video")
    _imports(repo)
    with open(config_path, "r", encoding="utf-8") as handle:
        full_config = yaml.safe_load(handle)
    if not isinstance(full_config, dict) or set(full_config) != {"model"}:
        raise ValueError("SAM2 worker requires a self-contained model YAML")
    model_config = full_config["model"]
    if model_config["image_encoder"]["trunk"].get("weights_path") is not None:
        raise ValueError("Unexpected optional backbone checkpoint")
    model_config["compile_image_encoder"] = False
    model_config["sam_mask_decoder_extra_args"] = {
        "dynamic_multimask_via_stability": True,
        "dynamic_multimask_stability_delta": 0.05,
        "dynamic_multimask_stability_thresh": 0.98,
    }
    if kind == "video":
        model_config["_target_"] = "sam2.sam2_video_predictor.SAM2VideoPredictor"
        model_config["binarize_mask_from_pts_for_mem_enc"] = True
        # Optional compiled connected-components extension is unnecessary.
        model_config["fill_hole_area"] = 0
    model = _instantiate(model_config)
    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    compatibility = _validate_checkpoint(model, payload, checkpoint, config_path)
    incompatible = model.load_state_dict(payload["model"], strict=True)
    del payload
    device = device or training.get("sam2_device", "cuda")
    model = model.to(device=device).eval()
    _REPORT.update({
        "repo": str(repo), "model_config": str(config_path),
        "config_sha256": _sha256(config_path), "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "strict_checkpoint_load": str(incompatible),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "architecture": _architecture_report(model),
        "checkpoint_compatibility": compatibility,
        "model_class": type(model).__name__, "kind": kind, "device": str(device),
        "python": sys.version, "interpreter": sys.executable,
        "torch": torch.__version__, "torch_source": torch.__file__,
        "compile_image_encoder": False, "connected_components_cuda_extension_used": False,
        "environment_or_original_source_files_written": False,
    })
    if kind == "video":
        return model
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    return SAM2ImagePredictor(model, max_hole_area=0, max_sprinkle_area=0)


def runtime_report():
    return dict(_REPORT)
