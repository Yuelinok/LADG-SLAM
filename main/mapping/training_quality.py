"""CPU-only quality retirement and bounded online training candidate policy.

The controller keeps small scalar records, never images or device tensors.
Payload residency and camera/pose lifetime remain the backend's responsibility.
"""

from dataclasses import dataclass, field
from collections.abc import Mapping
from copy import deepcopy
from math import isclose, isfinite
from typing import Optional


@dataclass
class TrainingQualityState:
    is_keyframe: bool = True
    active: bool = True
    observations: int = 0
    good_streak: int = 0
    rgb_mse_ema: Optional[float] = None
    depth_l1_ema: Optional[float] = None
    depth_invalid_fraction_ema: Optional[float] = None
    coverage_ema: Optional[float] = None
    last_selected_round: int = -1
    last_reviewed_round: int = 0
    sleeping_since: int = 0
    invalid_observations: int = 0
    lifetime_trained_attempts: int = 0
    lifetime_review_attempts: int = 0
    lifetime_credited_training: int = 0
    last_raw: dict = field(default_factory=dict)
    last_invalid_reasons: tuple = ()
    last_raw_failures: tuple = ()
    last_reset_reason: Optional[str] = None


class TrainingQualityController:
    def __init__(self, params):
        self.params = params
        self.states = {}
        self.round = 0
        self.protected_ids = set()
        self._selected_ids = set()
        self._deferred_count = 0
        self.retirements = 0
        self.reactivations = 0
        self.reviews = 0
        self._diagnostic_interval = self._empty_counters()
        self._diagnostic_lifetime = self._empty_counters()
        self._diagnostic_start_round = 0

    @property
    def enabled(self):
        return self.params.use_training_quality_filter

    @property
    def check_depth(self):
        return self.params.optimize_depth and self.params.quality_depth_l1_threshold > 0

    def begin_round(self, candidate_ids, viewpoints, protected_ids=()):
        """Return chronological active candidates and bounded sleeping KF probes.

        ``candidate_ids`` must already respect the online history window. The
        protected window is exempt from both retirement and the active cap.
        Overflow candidates rotate fairly and remain eligible for later rounds.
        Disabled operation preserves input order, duplicates, and all state.
        """
        if not self.enabled:
            return list(candidate_ids), []
        self.round += 1
        candidates = sorted({int(uid) for uid in candidate_ids
                             if uid in viewpoints and not getattr(
                                 viewpoints[uid], "mapping_payload_retired", False)})
        self.protected_ids = set(protected_ids)
        for uid in list(self.states):
            if uid not in viewpoints or getattr(viewpoints[uid], "mapping_payload_retired", False):
                self.forget(uid)
        for uid in candidates:
            state = self.states.setdefault(uid, TrainingQualityState())
            state.is_keyframe = not getattr(viewpoints[uid], "is_mapping_nonkeyframe", False)
            if uid in self.protected_ids:
                if not state.active:
                    self._wake(state, "protected_reentry")
            elif state.active and self._ready(state):
                self._sleep(state)

        active = [uid for uid in candidates if self.states[uid].active]
        historical = [uid for uid in active if uid not in self.protected_ids]
        historical.sort(key=lambda uid: (self.states[uid].last_selected_round, uid))
        cap = max(1, int(self.params.quality_max_active_views))
        selected = set(historical[:cap]) | (set(active) & self.protected_ids)
        self._selected_ids = selected
        self._deferred_count = len(active) - len(selected)
        for uid in selected:
            self.states[uid].last_selected_round = self.round

        interval = max(1, int(self.params.quality_review_interval))
        reviews = [uid for uid in candidates
                   if not self.states[uid].active and self.states[uid].is_keyframe
                   and self.round - self.states[uid].last_reviewed_round >= interval]
        reviews.sort(key=lambda uid: (self.states[uid].last_reviewed_round, uid))
        reviews = reviews[:max(0, int(self.params.quality_review_count))]
        for uid in reviews:
            self.states[uid].last_reviewed_round = self.round
        self.reviews += len(reviews)
        return [uid for uid in candidates if uid in selected], reviews

    @staticmethod
    def _scalar(stats, name):
        try:
            result = float(stats[name])
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        return result if isfinite(result) else None

    def _metrics(self, stats):
        if not isinstance(stats, Mapping):
            return None
        rgb = self._scalar(stats, "quality_rgb_mse")
        coverage = self._scalar(stats, "quality_coverage")
        pixels = self._scalar(stats, "quality_valid_pixels")
        if (rgb is None or rgb < 0 or coverage is None or not 0 <= coverage <= 1
                or pixels is None or pixels < self.params.quality_min_valid_pixels):
            return None
        # Optional size guards support callers that expose a complete image size.
        if "quality_image_pixels" in stats:
            total = self._scalar(stats, "quality_image_pixels")
            if total is None or total < pixels or total <= 0:
                return None
        depth, depth_invalid_fraction = None, None
        if self.check_depth:
            depth, depth_invalid_fraction, reasons = self._depth_evidence(stats, pixels)
            if reasons:
                return None
        return rgb, coverage, depth, depth_invalid_fraction

    def _depth_evidence(self, stats, pixels):
        """Validate depth support separately from the two depth quality gates.

        Finite MAE on a subset is usable evidence, even when too many predicted
        depths are missing to retire. Counts, not a caller-supplied percentage,
        determine that missing fraction. Legacy reports without any support
        metadata had finite MAE only when every measured depth was predicted.
        """
        reasons = []

        def scalar(name):
            key = "quality_" + name
            if key not in stats:
                reasons.append("missing_" + name)
                return None
            value = self._scalar(stats, key)
            if value is None:
                reasons.append("nonfinite_or_invalid_" + name)
            return value

        depth = scalar("depth_l1")
        measured = scalar("depth_valid_pixels")
        if depth is not None and depth < 0:
            reasons.append("negative_depth_l1")
        if measured is not None:
            if measured < 1:
                reasons.append("no_gt_depth")
            if measured < 0 or not measured.is_integer():
                reasons.append("inconsistent_depth_counts")
            elif pixels is not None and measured > pixels:
                reasons.append("depth_pixels_exceed_gt_pixels")

        support_names = ("depth_invalid_pixels", "depth_evaluated_pixels", "depth_invalid_fraction")
        explicit = any("quality_" + name in stats for name in support_names)
        if explicit:
            invalid, evaluated, reported_fraction = (scalar(name) for name in support_names)
            counts_valid = (measured is not None and measured >= 0 and measured.is_integer()
                            and invalid is not None and invalid >= 0 and invalid.is_integer()
                            and evaluated is not None and evaluated >= 0 and evaluated.is_integer()
                            and invalid + evaluated == measured)
            if not counts_valid:
                reasons.append("inconsistent_depth_counts")
            fraction = invalid / measured if counts_valid and measured > 0 else None
            if (reported_fraction is not None
                    and (not 0 <= reported_fraction <= 1
                         or fraction is not None and not isclose(
                             reported_fraction, fraction, rel_tol=1e-6, abs_tol=1e-6))):
                reasons.append("inconsistent_depth_counts")
        else:
            invalid, evaluated, fraction = 0.0, measured, 0.0

        if evaluated is not None:
            if evaluated == 0:
                reasons.append("no_evaluated_depth")
            elif 0 < evaluated < self.params.quality_min_depth_pixels:
                reasons.append("insufficient_depth_support")
        if reasons and invalid is not None and invalid > 0:
            reasons.append("invalid_rendered_depth")
        return depth, fraction, tuple(dict.fromkeys(reasons))

    def _good(self, rgb, coverage, depth, depth_invalid_fraction):
        return (rgb <= self.params.quality_rgb_mse_threshold
                and coverage >= self.params.quality_min_coverage
                and (not self.check_depth
                     or depth <= self.params.quality_depth_l1_threshold
                     and depth_invalid_fraction <= self.params.quality_max_depth_invalid_fraction))

    def _ready(self, state):
        return (state.observations >= self.params.quality_min_observations
                and state.good_streak >= self.params.quality_patience)

    def _sleep(self, state):
        state.active = False
        state.sleeping_since = self.round
        state.last_reviewed_round = self.round
        self.retirements += 1
        self._count("retirements")

    def _wake(self, state, reason):
        self._count("resets", reason)
        if state.observations or state.rgb_mse_ema is not None:
            self._count("resets_with_evidence", reason)
        state.last_reset_reason = reason
        if not state.active:
            self.reactivations += 1
            self._count("reactivations")
        state.active = True
        state.observations = 0
        state.good_streak = 0
        state.rgb_mse_ema = None
        state.coverage_ema = None
        state.depth_l1_ema = None
        state.depth_invalid_fraction_ema = None
        state.sleeping_since = 0

    def observe(self, uid, stats, trained=True):
        """Record fixed-mask metrics; read-only probes never earn training credit.

        Retirement requires both raw and smoothed metrics to pass. A sleeping
        frame wakes on invalid metrics or raw error beyond the hysteresis band.
        Coverage hysteresis scales the *uncovered* fraction, so a 90% target
        with ratio 1.5 wakes below 85%, rather than allowing coverage down to 60%.
        """
        if not self.enabled:
            return self.states.get(uid)
        state = self.states.setdefault(int(uid), TrainingQualityState())
        metrics = self._metrics(stats)
        source = "trained" if trained else "review"
        if trained:
            state.lifetime_trained_attempts += 1
        else:
            state.lifetime_review_attempts += 1
        self._record_observation(state, stats, metrics, source)
        if metrics is None:
            state.invalid_observations += 1
            self._wake(state, "invalid_metric")
            return state
        rgb, coverage, depth, depth_invalid_fraction = metrics
        if not state.active:
            state.last_reviewed_round = self.round
            ratio = max(1.0, self.params.quality_reactivate_ratio)
            degraded = (rgb > self.params.quality_rgb_mse_threshold * ratio
                        or coverage < 1.0 - (1.0 - self.params.quality_min_coverage) * ratio
                        or (self.check_depth
                            and (depth > self.params.quality_depth_l1_threshold * ratio
                                 or depth_invalid_fraction > (
                                     self.params.quality_max_depth_invalid_fraction * ratio))))
            if not degraded:
                return state
            self._wake(state, "degraded_observation")
        if not trained:
            return state
        state.observations += 1
        state.lifetime_credited_training += 1
        self._count(source, "credited")
        decay = min(0.999, max(0.0, self.params.quality_ema_decay))
        def ema(previous, current):
            return current if previous is None else decay * previous + (1.0 - decay) * current
        state.rgb_mse_ema = ema(state.rgb_mse_ema, rgb)
        state.coverage_ema = ema(state.coverage_ema, coverage)
        if self.check_depth:
            state.depth_l1_ema = ema(state.depth_l1_ema, depth)
            state.depth_invalid_fraction_ema = ema(state.depth_invalid_fraction_ema, depth_invalid_fraction)
        self._count("ema_evaluations")
        for name in self._gate_failures(state.rgb_mse_ema, state.coverage_ema, state.depth_l1_ema,
                                       state.depth_invalid_fraction_ema):
            self._count("ema_failures", name)
        good = (self._good(rgb, coverage, depth, depth_invalid_fraction)
                and self._good(state.rgb_mse_ema, state.coverage_ema, state.depth_l1_ema,
                               state.depth_invalid_fraction_ema))
        if good:
            self._count("raw_and_ema_good")
        state.good_streak = state.good_streak + 1 if good else 0
        if uid not in self.protected_ids and self._ready(state):
            self._sleep(state)
        return state

    def invalidate(self, ids=None):
        """Discard quality evidence after a pose/map correction."""
        if not self.enabled:
            return
        for uid in list(self.states) if ids is None else ids:
            if uid in self.states:
                self._wake(self.states[uid], "correction")

    def is_active(self, uid):
        return not self.enabled or uid in self.protected_ids or uid not in self.states or self.states[uid].active

    def forget(self, uid):
        if self.states.pop(uid, None) is not None and self.enabled:
            self._count("forgotten")
        self._selected_ids.discard(uid)
        self.protected_ids.discard(uid)

    @staticmethod
    def _empty_counters():
        def source():
            return {"attempts": 0, "valid": 0, "invalid": 0, "credited": 0,
                    "raw_all_good": 0, "raw_failures": {}, "invalid_reasons": {},
                    "depth_reports": 0, "depth_measured_pixels": 0, "depth_invalid_pixels": 0}
        return {"trained": source(), "review": source(), "ema_evaluations": 0,
                "ema_failures": {}, "raw_and_ema_good": 0, "resets": {},
                "resets_with_evidence": {}, "retirements": 0, "reactivations": 0,
                "forgotten": 0}

    def _count(self, *path, amount=1):
        for counters in (self._diagnostic_interval, self._diagnostic_lifetime):
            target = counters
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = target.get(path[-1], 0) + amount

    def _gate_failures(self, rgb, coverage, depth, depth_invalid_fraction):
        # Evaluate each finite metric independently, including partially invalid
        # observations. Missing/nonfinite metrics belong to invalid_reasons.
        failures = []
        if rgb is not None and rgb > self.params.quality_rgb_mse_threshold:
            failures.append("rgb_mse")
        if coverage is not None and coverage < self.params.quality_min_coverage:
            failures.append("coverage")
        if self.check_depth and depth is not None and depth > self.params.quality_depth_l1_threshold:
            failures.append("depth_l1")
        if (self.check_depth and depth_invalid_fraction is not None
                and depth_invalid_fraction > self.params.quality_max_depth_invalid_fraction):
            failures.append("depth_invalid_fraction")
        return tuple(failures)

    def _invalid_reasons(self, stats):
        if not isinstance(stats, Mapping):
            return ("missing_stats",)
        reasons = []
        failure = stats.get("quality_failure_reason")
        if failure in ("render_failed", "nonfinite_loss"):
            reasons.append(failure)
        if not any(name in stats for name in ("quality_rgb_mse", "quality_coverage",
                                               "quality_valid_pixels")):
            reasons.append("missing_stats")

        def scalar(name, label):
            if name not in stats:
                reasons.append("missing_" + label)
                return None
            value = self._scalar(stats, name)
            if value is None:
                reasons.append("nonfinite_or_invalid_" + label)
            return value

        rgb = scalar("quality_rgb_mse", "rgb_mse")
        coverage = scalar("quality_coverage", "coverage")
        pixels = scalar("quality_valid_pixels", "valid_pixels")
        if rgb is not None and rgb < 0:
            reasons.append("negative_rgb_mse")
        if coverage is not None and not 0 <= coverage <= 1:
            reasons.append("coverage_out_of_range")
        if pixels is not None and pixels < self.params.quality_min_valid_pixels:
            reasons.append("too_few_gt_pixels")
        if "quality_image_pixels" in stats:
            total = scalar("quality_image_pixels", "image_pixels")
            if total is not None and (total <= 0 or pixels is not None and total < pixels):
                reasons.append("invalid_image_size")
        if self.check_depth:
            reasons.extend(self._depth_evidence(stats, pixels)[2])
        return tuple(reasons)

    def _record_observation(self, state, stats, metrics, source):
        self._count(source, "attempts")
        self._count(source, "valid" if metrics is not None else "invalid")
        names = ("rgb_mse", "coverage", "valid_pixels", "image_pixels", "depth_l1",
                 "depth_valid_pixels", "depth_invalid_pixels", "depth_invalid_fraction",
                 "depth_evaluated_pixels")
        state.last_raw = {name: self._scalar(stats, "quality_" + name)
                          if isinstance(stats, Mapping) else None for name in names}
        measured, invalid = (state.last_raw["depth_valid_pixels"],
                             state.last_raw["depth_invalid_pixels"])
        if (self.check_depth and measured is not None and invalid is not None
                and 0 <= invalid <= measured and measured.is_integer() and invalid.is_integer()):
            self._count(source, "depth_reports")
            self._count(source, "depth_measured_pixels", amount=int(measured))
            self._count(source, "depth_invalid_pixels", amount=int(invalid))
        state.last_invalid_reasons = self._invalid_reasons(stats) if metrics is None else ()
        for reason in state.last_invalid_reasons:
            self._count(source, "invalid_reasons", reason)
        # Validated, count-derived fractions match the actual retirement gate.
        if metrics is not None and self.check_depth:
            state.last_raw["depth_invalid_fraction"] = metrics[3]
        state.last_raw_failures = self._gate_failures(
            state.last_raw["rgb_mse"], state.last_raw["coverage"], state.last_raw["depth_l1"],
            state.last_raw["depth_invalid_fraction"])
        for reason in state.last_raw_failures:
            self._count(source, "raw_failures", reason)
        if metrics is not None and not state.last_raw_failures:
            self._count(source, "raw_all_good")

    @staticmethod
    def _distribution(values):
        if not values:
            return {"min": None, "p50": None, "p90": None, "max": None, "mean": None}
        values = sorted(values)
        # Nearest-rank percentiles keep integer observation counts interpretable.
        return {"min": values[0], "p50": values[(len(values) - 1) // 2],
                "p90": values[max(0, (9 * len(values) + 9) // 10 - 1)],
                "max": values[-1], "mean": round(sum(values) / len(values), 3)}

    def _active_summary(self, frames):
        return {
            "count": len(frames),
            "protected": sum(uid in self.protected_ids for uid, _ in frames),
            "never_trained": sum(state.lifetime_trained_attempts == 0 for _, state in frames),
            "insufficient_observations": sum(state.observations < self.params.quality_min_observations
                                             for _, state in frames),
            "insufficient_streak": sum(state.good_streak < self.params.quality_patience
                                      for _, state in frames),
            "last_observation_invalid": sum(bool(state.last_invalid_reasons) for _, state in frames),
            "last_raw_failed": sum(bool(state.last_raw_failures) for _, state in frames),
            "protected_ready": sum(uid in self.protected_ids and self._ready(state)
                                   for uid, state in frames),
            "observations": self._distribution([state.observations for _, state in frames]),
            "good_streak": self._distribution([state.good_streak for _, state in frames]),
        }

    def _state_reasons(self, uid, state):
        reasons = ["invalid:" + reason for reason in state.last_invalid_reasons]
        reasons.extend("raw:" + reason for reason in state.last_raw_failures)
        reasons.extend("ema:" + reason for reason in self._gate_failures(
            state.rgb_mse_ema, state.coverage_ema, state.depth_l1_ema,
            state.depth_invalid_fraction_ema))
        if not state.lifetime_trained_attempts:
            reasons.append("never_trained")
        if state.observations < self.params.quality_min_observations:
            reasons.append("insufficient_observations")
        if state.good_streak < self.params.quality_patience:
            reasons.append("insufficient_streak")
        if uid in self.protected_ids and self._ready(state):
            reasons.append("protected_ready")
        return reasons

    def _diagnostic_samples(self, frames, sample_count):
        # Prefer unprotected histories, then different blocker/type combinations;
        # newest protected frames must not crowd out long-running failures.
        remaining = {uid: (state, self._state_reasons(uid, state)) for uid, state in frames}
        frequencies = {}
        for _, reasons in remaining.values():
            for reason in reasons:
                frequencies[reason] = frequencies.get(reason, 0) + 1
        seen_reasons, seen_types, samples = set(), set(), []
        for _ in range(min(max(0, int(sample_count)), 20, len(remaining))):
            def score(uid):
                state, reasons = remaining[uid]
                fresh = set(reasons) - seen_reasons
                return (bool(fresh), uid not in self.protected_ids,
                        sum(frequencies[reason] for reason in fresh),
                        state.is_keyframe not in seen_types, state.lifetime_trained_attempts, -uid)
            uid = max(remaining, key=score)
            state, reasons = remaining.pop(uid)
            seen_reasons.update(reasons)
            seen_types.add(state.is_keyframe)
            samples.append({
                "uid": uid, "kind": "keyframe" if state.is_keyframe else "nonkeyframe",
                "protected": uid in self.protected_ids,
                "selected": uid in self._selected_ids,
                "observations": state.observations, "good_streak": state.good_streak,
                "lifetime_trained_attempts": state.lifetime_trained_attempts,
                "lifetime_review_attempts": state.lifetime_review_attempts,
                "lifetime_credited_training": state.lifetime_credited_training,
                "invalid_observations": state.invalid_observations,
                "last_reset_reason": state.last_reset_reason,
                "raw": dict(state.last_raw),
                "ema": {"rgb_mse": state.rgb_mse_ema, "coverage": state.coverage_ema,
                        "depth_l1": state.depth_l1_ema,
                        "depth_invalid_fraction": state.depth_invalid_fraction_ema},
                "reasons": reasons,
            })
        return samples

    def diagnostics(self, reset_interval=True, sample_count=3):
        """Return bounded JSON-safe diagnostics without changing policy decisions.

        ``trained`` and ``review`` count observe() calls, not selected candidates.
        Raw failures count finite metrics on all attempts, even invalid attempts;
        invalid reasons overlap. EMA counters cover credited training only.
        Depth pixel totals include reports with both nonnegative integral counts
        present and invalid <= measured; their ratio is weighted by measured GT
        pixels across attempts, not by unique pixels or frames.
        Resets count reset calls; resets_with_evidence counts actual evidence loss.
        Active blockers overlap, and distributions cover current active states.
        Lifetime counters survive forget(); intervals reset only on this method.
        """
        frames = sorted((uid, state) for uid, state in self.states.items() if state.active)
        result = {
            "enabled": bool(self.enabled), "round": self.round,
            "interval_start_round": self._diagnostic_start_round,
            "thresholds": {
                "rgb_mse": self.params.quality_rgb_mse_threshold,
                "min_coverage": self.params.quality_min_coverage,
                "depth_l1": self.params.quality_depth_l1_threshold,
                "max_depth_invalid_fraction": self.params.quality_max_depth_invalid_fraction,
                "min_depth_pixels": self.params.quality_min_depth_pixels,
                "check_depth": bool(self.check_depth),
                "min_valid_pixels": self.params.quality_min_valid_pixels,
                "min_observations": self.params.quality_min_observations,
                "patience": self.params.quality_patience,
                "ema_decay": min(0.999, max(0.0, self.params.quality_ema_decay)),
                "reactivate_ratio": max(1.0, self.params.quality_reactivate_ratio),
                "coverage_alpha": 0.8,  # Fixed metric cutoff in mapping_loss.
            },
            "interval": deepcopy(self._diagnostic_interval),
            "lifetime": deepcopy(self._diagnostic_lifetime),
            "active": {
                "all": self._active_summary(frames),
                "keyframes": self._active_summary([(uid, state) for uid, state in frames
                                                   if state.is_keyframe]),
                "nonkeyframes": self._active_summary([(uid, state) for uid, state in frames
                                                      if not state.is_keyframe]),
            },
            "samples": self._diagnostic_samples(frames, sample_count),
        }
        for scope in ("interval", "lifetime"):
            for source in ("trained", "review"):
                counts = result[scope][source]
                measured = counts["depth_measured_pixels"]
                counts["depth_invalid_fraction"] = (counts["depth_invalid_pixels"] / measured
                                                    if measured else None)
        if reset_interval:
            self._diagnostic_interval = self._empty_counters()
            self._diagnostic_start_round = self.round
        return result

    def summary(self):
        sleeping = [state for state in self.states.values() if not state.active]
        return {
            "round": self.round,
            "tracked": len(self.states),
            "active": sum(state.active for state in self.states.values()),
            "selected": len(self._selected_ids),
            "deferred": self._deferred_count,
            "sleeping_keyframes": sum(state.is_keyframe for state in sleeping),
            "sleeping_nonkeyframes": sum(not state.is_keyframe for state in sleeping),
            "retirements": self.retirements,
            "reactivations": self.reactivations,
            "reviews": self.reviews,
        }
