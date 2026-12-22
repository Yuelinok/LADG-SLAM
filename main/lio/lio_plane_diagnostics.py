"""Small CPU-only support diagnostics for the direct scan-to-map ESKF."""

import json
import math


def minimum_fitness(config, state):
    """Preserve high-confidence initialization observations when configured."""
    threshold = float(config.get("lio_direct_eskf_min_fitness",
                                 config.get("lio_icp_min_fitness", 0.12)))
    if not state.get("bias_initialized", False):
        threshold = max(threshold, float(config.get(
            "lio_direct_eskf_min_fitness_before_init", threshold)))
    return threshold


def downstream_fitness_threshold(owner, frame, icp_threshold):
    """Do not apply an ICP overlap threshold to an accepted strict-plane ratio.

    Use only this frame's accepted direct result. ICP fallbacks, failed direct
    candidates, and subsequent frames retain their configured ICP threshold.
    Rescale policy thresholds relative to the configured pre-calibration gate.
    Raw fitness is never rescaled, so logs and other quality checks stay honest.
    A mapping threshold above the acceptance gate remains above it, preserving
    extra mapping for marginally supported but accepted observations.
    """
    record = getattr(owner, "_last_lio_direct_eskf_diagnostics", None)
    if (record is not None and record["frame"] == int(frame)
            and record["accepted"]):
        reference = record["fitness_reference"]
        if math.isfinite(reference) and reference > 0:
            scale = min(1.0, record["min_fitness"] / reference)
            return float(icp_threshold) * scale
    return float(icp_threshold)


class DirectPlaneDiagnostics:
    def __init__(self, owner, frame, source_count, target_count):
        self.owner = owner
        cfg = owner.config["Training"]
        self.record = dict(
            frame=int(frame), source_count=int(source_count),
            map_source=getattr(owner, '_last_lio_local_map_source', 'unknown'),
            target_count=int(target_count), accepted=False, reason="not_finished",
            fitness_denominator="sampled_source", measurement_stage="last_linearization",
            min_fitness=minimum_fitness(cfg, owner.lio_state),
            min_inliers=int(cfg.get("lio_direct_eskf_min_inliers",
                                    cfg.get("lio_icp_min_inliers", 80))),
            max_rmse=float(cfg.get("lio_direct_eskf_max_rmse",
                                   cfg.get("lio_icp_max_rmse", 1.0))),
            iterations=[],
        )
        self.record["fitness_reference"] = float(cfg.get(
            "lio_direct_eskf_fitness_reference", self.record["min_fitness"]))
        owner._last_lio_direct_eskf_diagnostics = self.record
        # Avoid reporting a previous frame's successful ICP after an early exit.
        owner._last_lio_icp_fitness = 0.0
        owner._last_lio_icp_inliers = 0
        owner._last_lio_icp_rmse = float("inf")

    def iteration(self, counts, rmse):
        count = int(counts["residual"])
        fitness = count / max(self.record["source_count"], 1)
        self.owner._last_lio_icp_inliers = count
        self.owner._last_lio_icp_fitness = fitness
        self.owner._last_lio_icp_rmse = float(rmse)
        self.record["iterations"].append(dict(
            counts=dict(counts), fitness=fitness,
            plane_inlier_ratio=count / max(counts["plane_fit"], 1),
            rmse=float(rmse) if math.isfinite(rmse) else None,
        ))

    def finish(self, accepted, reason, failed_gates=()):
        record = self.record
        rmse = float(self.owner._last_lio_icp_rmse)
        record.update(accepted=bool(accepted), reason=reason,
                      failed_gates=list(failed_gates),
                      fitness=float(self.owner._last_lio_icp_fitness),
                      inliers=int(self.owner._last_lio_icp_inliers),
                      rmse=rmse if math.isfinite(rmse) else None)
        cfg = self.owner.config["Training"]
        interval = max(1, int(cfg.get("lio_direct_eskf_diagnostics_interval", 10)))
        if cfg.get("lio_debug", True) and (not accepted or record["frame"] % interval == 0):
            from utils.logging_utils import Log
            from rich.text import Text
            Log(Text("LIOPlaneDiag " + json.dumps(record, allow_nan=False)), tag="Frontend")
