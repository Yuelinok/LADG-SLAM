"""Record device memory and GPU-resident map size after each mapped keyframe."""

import csv
import io
from pathlib import Path

import torch

from utils.logging_utils import Log
from utils.output_utils import atomic_write_text
from utils.terminal_summary import append_terminal_summary


BYTES_PER_GB = 1_000_000_000
POINTS_PER_K = 1_000
CSV_FILENAME = "keyframe_resources.csv"


def gpu_resident_gaussian_count(gaussians):
    """Count only the Gaussians currently resident on the GPU."""
    if gaussians is None:
        return 0
    return int(gaussians._xyz.shape[0])


def cuda_device_index(device):
    """Resolve an unspecified ``cuda`` device to its active numeric index."""
    if isinstance(device, int):
        return device
    resolved = torch.device("cuda" if device is None else device)
    if resolved.type != "cuda":
        raise ValueError("GPU memory sampling requires a CUDA device")
    return resolved.index if resolved.index is not None else torch.cuda.current_device()


class KeyframeResourceStats:
    """Keep one post-mapping sample per keyframe and export it at shutdown.

    GPU memory is device-wide ``total - free``, including other processes. The
    peaks are maxima of keyframe samples, not instantaneous runtime peaks.
    Units in the CSV are decimal GB (10^9 bytes) and K (10^3 Gaussians).
    """

    def __init__(self, save_dir):
        self.save_dir = save_dir
        self.samples = []
        self._finalized = False
        self._warned_memory = False

    def record(self, frame_idx, gaussians, device="cuda", timestamp=None):
        if self._finalized:
            return
        gpu_memory_gb = None
        if torch.cuda.is_available():
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(
                    cuda_device_index(device)
                )
                gpu_memory_gb = (
                    max(0, int(total_bytes) - int(free_bytes)) / BYTES_PER_GB
                )
            except (RuntimeError, ValueError) as exc:
                if not self._warned_memory:
                    Log(f"GPU memory sampling failed: {exc}", tag="ResourceStats")
                    self._warned_memory = True
        self.samples.append(
            (
                int(frame_idx), timestamp, gpu_memory_gb,
                gpu_resident_gaussian_count(gaussians),
            )
        )

    def finalize(self):
        if self._finalized:
            return
        self._finalized = True
        memory_values = [
            memory for _, _, memory, _ in self.samples if memory is not None
        ]
        peak_memory_gb = max(memory_values) if memory_values else None
        peak_points = max((points for _, _, _, points in self.samples), default=None)

        summary_lines = []
        if self.save_dir:
            output = io.StringIO(newline="")
            writer = csv.writer(output)
            writer.writerow(
                (
                    "row_type",
                    "frame_idx",
                    "timestamp",
                    "gpu_memory_used_gb",
                    "gpu_resident_gaussian_count_k",
                )
            )
            for frame_idx, timestamp, memory_gb, points in self.samples:
                writer.writerow(
                    (
                        "keyframe",
                        frame_idx,
                        "" if timestamp is None else str(timestamp),
                        "" if memory_gb is None else f"{memory_gb:.6f}",
                        f"{points / POINTS_PER_K:.3f}",
                    )
                )
            writer.writerow(
                (
                    "peak",
                    "",
                    "",
                    "" if peak_memory_gb is None else f"{peak_memory_gb:.6f}",
                    "" if peak_points is None else f"{peak_points / POINTS_PER_K:.3f}",
                )
            )
            path = Path(self.save_dir) / CSV_FILENAME
            try:
                atomic_write_text(path, output.getvalue())
                Log(f"Keyframe resource samples saved to {path}", tag="ResourceStats")
                summary_lines.extend(
                    (
                        "Keyframe resource samples saved to:",
                        f"  {path}",
                    )
                )
            except OSError as exc:
                Log(
                    f"Failed to save keyframe resource samples to {path}: {exc}",
                    tag="ResourceStats",
                )
                summary_lines.append(
                    f"Failed to save keyframe resource samples to {path}: {exc}"
                )

        memory_text = "N/A" if peak_memory_gb is None else f"{peak_memory_gb:.6f} GB"
        points_text = (
            "N/A" if peak_points is None else f"{peak_points / POINTS_PER_K:.3f} K"
        )
        Log(
            f"Peak GPU memory (keyframe samples, device-wide): {memory_text}; "
            f"peak Gaussian count: {points_text}",
            tag="ResourceStats",
        )
        summary_lines.extend(
            (
                "Peak GPU memory (keyframe samples, device-wide): "
                f"{memory_text}",
                f"Peak Gaussian count: {points_text}",
            )
        )
        append_terminal_summary(
            self.save_dir,
            "ResourceStats:",
            summary_lines,
        )
