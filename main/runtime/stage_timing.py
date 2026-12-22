"""Optional, exclusive wall-clock stage timings (one accumulator per process).

CUDA synchronization is diagnostic: it gives completed-work timings at the cost
of overlap. Host-only timings retain overlap but cannot attribute GPU execution.
This module deliberately imports neither torch nor the renderer at import time.
"""

from contextlib import contextmanager, nullcontext
from functools import wraps
import time
from main.mapping.mapping_diagnostics import current
from main.runtime.process_resource_diagnostics import ProcessResourceDiagnostics


def stage(owner, name, *, synchronize=True):
    timer = getattr(owner, "_stage_timer", None)
    measured = timer.measure(name, synchronize=synchronize) if timer is not None else nullcontext()
    sample = current()
    return _sampled_stage(sample, name, measured) if sample is not None else measured


@contextmanager
def _sampled_stage(sample, name, measured):
    with sample.measure(name), measured:
        yield


def timed_stage(name):
    def decorate(function):
        @wraps(function)
        def wrapped(self, *args, **kwargs):
            with stage(self, name):
                return function(self, *args, **kwargs)
        return wrapped
    return decorate


class StageTimer:
    def __init__(self, config, role):
        cfg = config.get("Training", {})
        self.enabled = bool(cfg.get("use_pipeline_timing", False))
        self.interval = max(1, int(cfg.get("pipeline_timing_interval", 100)))
        self.cuda_sync = bool(cfg.get("pipeline_timing_cuda_sync", True))
        self.role = role
        self._stack = []
        self._totals = {}
        self._start = None
        self._last_frame = 0
        self._resources = ProcessResourceDiagnostics(cfg)

    def start(self):
        if self.enabled and self._start is None:
            self._start = time.perf_counter()
            self._resources.start()

    def _sync(self):
        if self.cuda_sync:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()

    def measure(self, name, *, synchronize=True):
        if not self.enabled:
            return nullcontext()
        return self._measure(name, synchronize)

    @contextmanager
    def _measure(self, name, synchronize):
        self.start()
        # A nested entry drains the parent stage's queued GPU work before the
        # child clock starts. Its exit drains the child's work before returning.
        if synchronize:
            self._sync()
        entry = [time.perf_counter(), 0.0]
        self._stack.append(entry)
        try:
            yield
        finally:
            try:
                if synchronize:
                    self._sync()
            finally:
                elapsed = time.perf_counter() - entry[0]
                self._stack.pop()
                total = self._totals.setdefault(name, [0.0, 0])
                total[0] += max(0.0, elapsed - entry[1])
                total[1] += 1
                if self._stack:
                    self._stack[-1][1] += elapsed

    def due(self, frame):
        return self.enabled and int(frame) // self.interval > self._last_frame // self.interval

    def report(self, frame, *, final=False, metadata=""):
        """Return a report, resetting only at a frame boundary or final flush.

        Percentages use instrumented work, not wall time. Processes overlap;
        frontend and backend totals must not be added to get runtime.
        """
        if not self.enabled or (not final and not self.due(frame)):
            return None
        if self._stack:
            raise RuntimeError("StageTimer.report must run outside measured stages")
        if final and not self._totals and int(frame) == self._last_frame:
            return None
        self.start()
        now = time.perf_counter()
        wall = now - self._start
        work = sum(value[0] for value in self._totals.values())
        fields = " ".join(
            f"{name}={seconds:.3f}s/{100 * seconds / max(work, 1e-12):.1f}%/{calls}calls"
            for name, (seconds, calls) in sorted(
                self._totals.items(), key=lambda item: -item[1][0]
            )
        )
        result = (
            f"role={self.role} frames={self._last_frame}:{int(frame)} "
            f"final={int(final)} mode={'cuda_sync' if self.cuda_sync else 'host_only'} "
            f"wall_s={wall:.3f} measured_s={work:.3f} "
            f"unmeasured_s={max(0.0, wall - work):.3f} "
            f"{metadata} {self._resources.report()} stages_s/pct/calls: {fields}"
        )
        self._totals.clear()
        self._last_frame = int(frame)
        self._start = now
        return result
