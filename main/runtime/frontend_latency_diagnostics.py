"""Host-only frontend phase timings and bounded /proc sampling.

No CUDA synchronization, tensor reads, or retained model/camera references.
Resource deltas are process-wide; system swap counters include other processes.
"""
from collections import Counter
from contextlib import contextmanager, nullcontext
from functools import wraps
import json
import time

from main.runtime.process_resource_diagnostics import ProcessResourceDiagnostics
from main.runtime.stage_timing import stage


def _state(owner):
    if not owner.config.get('Training', {}).get('frontend_latency_diagnostic_enabled', False):
        return None
    state = getattr(owner, '_frontend_latency_diagnostics', None)
    if state is None:
        state = dict(counts=Counter(), phases={}, active=None, last_sample={}, report_frame=0)
        owner._frontend_latency_diagnostics = state
    return state


def latency_count(owner, name, amount=1):
    state = _state(owner)
    if state is not None:
        state['counts'][name] += amount


def latency_metadata(owner, **fields):
    state = _state(owner)
    if state is not None and state['active'] is not None:
        state['active']['metadata'].update(fields)


def _add_phase(phases, name, seconds):
    entry = phases.setdefault(name, dict(calls=0, host_s=0., max_host_s=0.))
    entry['calls'] += 1
    entry['host_s'] += seconds
    entry['max_host_s'] = max(entry['max_host_s'], seconds)


def _emit(owner, name, payload):
    from utils.logging_utils import Log
    with stage(owner, 'frontend_latency_diagnostics', synchronize=False):
        Log(name + ' ' + json.dumps(payload, separators=(',', ':')), tag='Frontend')


def latency_operation(name):
    def decorate(function):
        @wraps(function)
        def wrapped(owner, value, *args, **kwargs):
            state = _state(owner)
            if state is None:
                return function(owner, value, *args, **kwargs)
            cfg = owner.config
            frame = (int(value.uid) if name == 'subset' else
                     max(owner.cameras, default=0) if name == 'sync' else int(value))
            if name == 'eval':
                every = int(cfg.get('Results', {}).get('eval_rendering_periodic_interval', 0))
                if not (getattr(owner, 'save_results', False) and getattr(owner, 'save_dir', None)
                        and every > 0 and (frame + 1) % every == 0):
                    return function(owner, value, *args, **kwargs)
                sample = True
            else:
                every = max(1, int(cfg['Training'].get('frontend_latency_sample_every_frames', 50)))
                previous = state['last_sample'].get(name)
                sample = previous is None or frame < previous or frame - previous >= every
                if sample:
                    state['last_sample'][name] = frame
            previous_active = state['active']
            active = dict(stage=name, frame=frame, mode='host_only', phases={}, resources={},
                          metadata={}, diagnostic_read_ms=0.) if sample else None
            state['active'] = active
            latency_count(owner, name + '_calls')
            started = time.perf_counter()
            completed = False
            try:
                result = function(owner, value, *args, **kwargs)
                completed = True
                return result
            finally:
                elapsed = time.perf_counter() - started
                state['active'] = previous_active
                if active is not None:
                    active['wall_s_including_probe'] = elapsed
                    active['completed'] = completed
                    _emit(owner, 'FrontendLatencySample', active)
        return wrapped
    return decorate


def latency_phase(owner, name):
    state = _state(owner)
    return _phase(owner, state, name) if state is not None else nullcontext()


@contextmanager
def _phase(owner, state, name):
    active = state['active']
    previous_calls = active['phases'].get(name, {}).get('calls', 0) if active else 0
    every = max(1, int(owner.config['Training'].get('frontend_latency_resource_every_calls', 64)))
    monitor = None
    if active is not None and previous_calls % every == 0:
        with stage(owner, 'frontend_latency_diagnostics', synchronize=False):
            started = time.perf_counter()
            monitor = ProcessResourceDiagnostics({'pipeline_resource_enabled': True})
            monitor.start()  # No smaps/PSS scans at phase boundaries.
            active['diagnostic_read_ms'] += (time.perf_counter() - started) * 1000
    started = time.perf_counter()
    try:
        with stage(owner, 'frontend_' + name, synchronize=False):
            yield
    finally:
        elapsed = time.perf_counter() - started
        _add_phase(state['phases'], name, elapsed)
        if active is not None:
            _add_phase(active['phases'], name, elapsed)
        if monitor is not None:
            with stage(owner, 'frontend_latency_diagnostics', synchronize=False):
                started = time.perf_counter()
                fields = dict(part.split('=', 1) for part in monitor.report().split())
                entry = active['resources'].setdefault(name, dict(samples=0, delta_sum={}, last={}))
                entry['samples'] += 1
                for key, value in fields.items():
                    if key.endswith('_delta') and value != 'na':
                        entry['delta_sum'][key] = entry['delta_sum'].get(key, 0.) + float(value)
                entry['last'] = fields
                active['diagnostic_read_ms'] += (time.perf_counter() - started) * 1000


def report_frontend_latency(owner, frame, final=False):
    state = _state(owner)
    if state is None or not (state['counts'] or state['phases']):
        return
    _emit(owner, 'FrontendLatencySummary', dict(frame=int(frame), from_frame=state['report_frame'], final=bool(final),
          mode='host_only', counts=dict(state['counts']), phases=state['phases']))
    state['counts'].clear()
    state['phases'].clear()
    state['report_frame'] = int(frame)
