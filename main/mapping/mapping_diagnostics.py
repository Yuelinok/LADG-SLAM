"""Sampled inclusive host/stream timings, without CUDA synchronization.

Stream event intervals include launch gaps and waits, not just kernel execution.
Only completed samples are collected; pending event storage is bounded. No model,
image, gradient or optimizer tensors are retained by the profiler.
"""
from collections import Counter, deque
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import time

_ACTIVE = ContextVar('mapping_diagnostic_sample', default=None)


def current():
    return _ACTIVE.get()


def span(name):
    sample = current()
    return sample.measure(name) if sample is not None else nullcontext()


def count(**values):
    sample = current()
    if sample is not None:
        sample.counts.update(values)


class Sample:
    def __init__(self, device, points, frame):
        self.device = device
        self.points, self.frame = int(points), int(frame)
        self.mode, self.reason = 'unclassified', 'incomplete'
        self.image_shape = (0, 0)
        self.counts = Counter()
        self.records = []
        self.last_event = None

    @contextmanager
    def measure(self, name):
        start = end = None
        if self.device.type == 'cuda':
            import torch
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            stream = torch.cuda.current_stream(self.device)
            start.record(stream)
        clock = time.perf_counter()
        try:
            yield
        finally:
            host_ms = (time.perf_counter() - clock) * 1000
            if end is not None:
                end.record(stream)
                self.last_event = end
            self.records.append((name, host_ms, start, end))

    def ready(self):
        return self.last_event is None or self.last_event.query()


class MappingDiagnostics:
    def __init__(self, training):
        self.enabled = bool(training.get('mapping_diagnostic_enabled', False))
        self.every = max(1, int(training.get('mapping_diagnostic_sample_every', 64)))
        self.limit = max(1, int(training.get('mapping_diagnostic_pending_limit', 8)))
        self.seen = Counter()
        self.coverage = {}
        self.pending = deque()
        self.groups = {}
        self.sampled = self.completed = self.dropped = 0
        self.decision_groups = {}

    def decision(self, *, points, render_points, candidate_points, local, reason,
                 origin, nonkeyframe, local_cost, full_cost,
                 ratio_threshold, speedup_threshold):
        """All decisions, not just timing samples; reads host metadata only."""
        if not self.enabled:
            return None
        key = (points//250000, bool(local), reason, origin or 'unknown')
        group = self.decision_groups.get(key)
        if group is None:
            group = self.decision_groups[key] = dict(
                map_bucket=key[0], mode='local' if local else 'full', reason=reason,
                origin=key[3], attempts=0, keyframe_steps=0, nonkeyframe_steps=0,
                resident_points_sum=0, render_points_sum=0, visible_points_sum=0,
                visible_observed_steps=0, candidate_observed_steps=0,
                candidate_ratio_sum=0., candidate_ratio_min=None, candidate_ratio_max=None,
                candidate_ratio_hist=[0]*6, ratio_edges=[0.,.1,.2,.35,.5,.75,1.],
                calibrated_policy_steps=0, local_full_cost_ratio_sum=0.,
                ratio_threshold=ratio_threshold, speedup_threshold=speedup_threshold,
                outcomes=Counter())
        group['attempts'] += 1
        group['nonkeyframe_steps' if nonkeyframe else 'keyframe_steps'] += 1
        group['resident_points_sum'] += points
        group['render_points_sum'] += render_points
        if candidate_points is not None:
            ratio = candidate_points/max(1,points)
            group['candidate_observed_steps'] += 1
            group['candidate_ratio_sum'] += ratio
            group['candidate_ratio_min'] = ratio if group['candidate_ratio_min'] is None else min(ratio,group['candidate_ratio_min'])
            group['candidate_ratio_max'] = ratio if group['candidate_ratio_max'] is None else max(ratio,group['candidate_ratio_max'])
            bucket = sum(ratio >= edge for edge in group['ratio_edges'][1:-1])
            group['candidate_ratio_hist'][bucket] += 1
        if local_cost and full_cost and min(local_cost[1],full_cost[1]) >= 2 and full_cost[0] > 0:
            group['calibrated_policy_steps'] += 1
            group['local_full_cost_ratio_sum'] += local_cost[0]/full_cost[0]
        return group

    @staticmethod
    def outcome(group, outcome):
        if group is not None:
            group['outcomes'][outcome] += 1

    def step(self, device, points, frame, *, lidar_schedule=(0, 0)):
        if not self.enabled:
            return nullcontext()
        # Count actual scheduled work, not a global tick that can alias with
        # periodic LiDAR steps. Each of the four strata gets its own 1/N sample.
        schedule = tuple(int(bool(value)) for value in lidar_schedule)
        self.seen[schedule] += 1
        coverage = self.coverage.setdefault(schedule, Counter())
        coverage['seen'] += 1
        if (self.seen[schedule] - 1) % self.every:
            return nullcontext()
        coverage['eligible'] += 1
        self.drain()
        if len(self.pending) >= self.limit:
            self.dropped += 1
            coverage['dropped'] += 1
            return nullcontext()
        return self._step(device, points, frame, schedule)

    @contextmanager
    def _step(self, device, points, frame, schedule):
        sample = Sample(device, points, frame)
        sample.counts.update(lidar_free_scheduled=schedule[0],
                             lidar_stochastic_scheduled=schedule[1])
        self.coverage[schedule]['sampled'] += 1
        self.sampled += 1
        token = _ACTIVE.set(sample)
        try:
            with sample.measure('step_total'):
                yield sample
        except BaseException:
            sample.reason = 'exception'
            raise
        finally:
            _ACTIVE.reset(token)
            self.pending.append(sample)

    def drain(self):
        while self.pending and self.pending[0].ready():
            sample = self.pending.popleft()
            schedule = (sample.counts['lidar_free_scheduled'], sample.counts['lidar_stochastic_scheduled'])
            self.coverage.setdefault(schedule, Counter())['completed'] += 1
            key = (sample.mode, sample.reason, sample.points // 250000, sample.device.type,
                   sample.image_shape, schedule)
            group = self.groups.setdefault(key, dict(mode=sample.mode, reason=sample.reason,
                map_bucket=sample.points // 250000, device=sample.device.type, samples=0,
                image_shape=sample.image_shape, lidar_schedule=schedule,
                frame_min=sample.frame, frame_max=sample.frame, points_sum=0,
                counts=Counter(), stages={}))
            group['samples'] += 1
            group['frame_min'] = min(group['frame_min'], sample.frame)
            group['frame_max'] = max(group['frame_max'], sample.frame)
            group['points_sum'] += sample.points
            group['counts'].update(sample.counts)
            for name, host, start, end in sample.records:
                stage = group['stages'].setdefault(name, dict(calls=0, host_ms=0., stream_ms=0.))
                stage['calls'] += 1
                stage['host_ms'] += host
                if end is not None:
                    stage['stream_ms'] += start.elapsed_time(end)
            self.completed += 1

    def report(self):
        if not self.enabled:
            return None
        self.drain()
        groups = list(self.groups.values())
        for group in groups:
            for stage in group['stages'].values():
                stage['host_ms'] = round(stage['host_ms'], 3)
                stage['stream_ms'] = round(stage['stream_ms'], 3) if group['device'] == 'cuda' else None
        coverage = [dict(lidar_schedule=schedule,
                         **{name: values[name] for name in
                            ('seen', 'eligible', 'sampled', 'completed', 'dropped')})
                    for schedule, values in sorted(self.coverage.items())]
        result = dict(sample_every=self.every, sampling='lidar_stratified',
            coverage=coverage, inclusive=1, adds_cuda_sync=0,
            sampled_total=self.sampled, completed_total=self.completed,
            pending=len(self.pending), dropped_total=self.dropped, groups=groups,
            decision_scope='all_indexed_decisions_since_last_report',
            candidate_ratio_scope='observed_queries_only_cooldown_is_missing',
            decision_groups=list(self.decision_groups.values()))
        self.groups = {}
        self.coverage = {}
        self.decision_groups = {}
        return result
