"""Low-frequency frontend pressure checks and bounded-rate GC/glibc trimming."""
import ctypes
import gc
import json
import os
from pathlib import Path
import time

from main.runtime.allocator_diagnostics import allocator_snapshot
from main.runtime.process_resource_diagnostics import ProcessResourceDiagnostics
from main.runtime.stage_timing import stage


def pressure_gauges(proc_root='/proc'):
    # No smaps, heap walk, allocator XML or system-wide page scan on this path.
    started = time.monotonic()
    gauges, unavailable = {}, []
    for path, fields in (
        ('self/status', {'RssAnon': 'proc_rss_anon_mib', 'VmSwap': 'proc_swap_mib'}),
        ('meminfo', {'MemAvailable': 'sys_mem_available_mib'}),
    ):
        try:
            lines = (Path(proc_root) / path).read_text().splitlines()
        except (OSError, UnicodeError):
            lines = []
        for line in lines:
            parts = line.split()
            if parts and parts[0].rstrip(':') in fields:
                try:
                    value = int(parts[1])
                    if value >= 0:
                        gauges[fields[parts[0].rstrip(':')]] = value / 1024
                except (ValueError, IndexError):
                    pass
        unavailable.extend(key for key in fields.values() if key not in gauges)
    return dict(gauges=gauges, unavailable=unavailable,
                read_ms=(time.monotonic()-started)*1000)


def anonymous_footprint(gauges):
    # RSS + swapped anonymous data: trim must not claim swapping as reclamation.
    if 'proc_rss_anon_mib' not in gauges or 'proc_swap_mib' not in gauges:
        return None
    return gauges['proc_rss_anon_mib'] + gauges['proc_swap_mib']


def trim_allocator():
    try:
        fn = ctypes.CDLL(None).malloc_trim
    except (AttributeError, OSError) as error:
        return dict(status='unavailable', error=str(error)[:200])
    fn.argtypes, fn.restype = [ctypes.c_size_t], ctypes.c_int
    return dict(status='ok', released_some=bool(fn(0)))


def snapshot_delta(before, after):
    """Signed after-minus-before values; reset counters are unavailable."""
    if before['resources']['pid'] != after['resources']['pid']:
        return dict(unavailable='pid_changed')
    result = {}
    for field in ('gauges', 'counters'):
        old, new = before['resources'][field], after['resources'][field]
        result[field] = {k: v-old[k] for k, v in new.items() if k in old
                         and (field != 'counters' or v >= old[k])}
    old = before['allocator'].get('glibc', {})
    new = after['allocator'].get('glibc', {})
    result['allocator_bytes'] = {k: v-old[k] for k, v in new.items()
                                 if k.endswith('_bytes') and k in old}
    return result


def reclaim_safe(owner):
    return not any(getattr(owner, name, False) for name in (
        'reset', 'pause', 'requested_init', 'requested_keyframe',
        'requested_extra_mapping', 'requested_nonkeyframe_mapping'))


def collect_and_trim(snapshot, emit):
    """Shared sequence; emit each result before starting the next operation."""
    before = snapshot()
    emit(phase='before', snapshot=before)
    started = time.monotonic()
    collected = gc.collect(2)
    gc_ms = (time.monotonic()-started)*1000
    after_gc = snapshot()
    emit(phase='after_gc', collected_objects=collected, operation_host_ms=gc_ms,
         snapshot=after_gc, delta=snapshot_delta(before, after_gc))
    started = time.monotonic()
    trim = trim_allocator()
    trim_ms = (time.monotonic()-started)*1000
    after_trim = snapshot()
    emit(phase='after_trim', trim=trim, operation_host_ms=trim_ms, snapshot=after_trim,
         delta=snapshot_delta(after_gc, after_trim), total_delta=snapshot_delta(before, after_trim))
    return before, after_trim


class PressureMemoryReclaimer:
    def __init__(self, training):
        prefix = 'frontend_memory_pressure_'
        self.enabled = bool(training.get(prefix+'reclaim_enabled', False))
        self.check_interval = max(1., float(training.get(prefix+'check_interval_s', 5.)))
        self.base_cooldown = max(1., float(training.get(prefix+'cooldown_s', 120.)))
        self.max_cooldown = max(self.base_cooldown, float(training.get(prefix+'max_cooldown_s', 900.)))
        self.cooldown = self.base_cooldown
        self.anon_high = max(1., float(training.get(prefix+'anon_high_gb', 32.))) * 1024
        self.available_low = max(0., float(training.get(prefix+'available_low_gb', 24.))) * 1024
        self.anon_min = max(0., float(training.get(prefix+'min_anon_gb', 8.))) * 1024
        self.min_release = max(0., float(training.get(prefix+'min_release_mb', 256.)))
        self.log_interval = max(self.check_interval, float(training.get(prefix+'log_interval_s', 60.)))
        self.resources = ProcessResourceDiagnostics(dict(pipeline_resource_enabled=True,
            pipeline_resource_pss=training.get('pipeline_resource_pss', False)))
        self.next_check = 0.
        self.next_allowed = 0.
        self.next_log = 0.
        self.checks = self.cooldown_skips = self.attempts = 0

    @staticmethod
    def _log(log, **fields):
        log('FrontendMemoryPressure '+json.dumps(dict(pid=os.getpid(), **fields),
                                                separators=(',', ':')), tag='Frontend')

    def announce(self, log):
        if self.enabled:
            self._log(log, phase='armed', check_interval_s=self.check_interval,
                      cooldown_s=self.base_cooldown, max_cooldown_s=self.max_cooldown,
                      anon_high_mib=self.anon_high, available_low_mib=self.available_low,
                      min_anon_mib=self.anon_min, min_release_mib=self.min_release)

    def _snapshot(self):
        return dict(allocator=allocator_snapshot(), resources=self.resources._snapshot())

    def maybe_run(self, owner, frame, log):
        if not self.enabled or not reclaim_safe(owner):
            return
        now = time.monotonic()
        if now < self.next_check:
            return
        self.next_check = now + self.check_interval
        with stage(owner, 'frontend_memory_pressure_check', synchronize=False):
            probe = pressure_gauges()
            self.checks += 1
            footprint = anonymous_footprint(probe['gauges'])
            available = probe['gauges'].get('sys_mem_available_mib')
            reasons = []
            if footprint is not None:
                if footprint >= self.anon_high:
                    reasons.append('anonymous_high')
                if (available is not None and available <= self.available_low
                        and footprint >= self.anon_min):
                    reasons.append('system_available_low')
            remaining = max(0., self.next_allowed-now)
            decision = ('unavailable' if footprint is None else 'below_threshold' if not reasons
                        else 'cooldown' if remaining else 'trigger')
            if decision == 'cooldown':
                self.cooldown_skips += 1
            if now >= self.next_log or decision == 'trigger':
                self.next_log = now+self.log_interval
                self._log(log, phase='check', frame=int(frame), checks=self.checks,
                          attempts=self.attempts, cooldown_skips=self.cooldown_skips,
                          decision=decision, reasons=reasons, footprint_mib=footprint,
                          cooldown_remaining_s=remaining, probe=probe)
        if decision != 'trigger':
            return
        self.attempts += 1
        with stage(owner, 'frontend_memory_pressure_reclaim', synchronize=False):
            started = time.monotonic()
            released = None
            status = 'error'
            try:
                before, after = collect_and_trim(self._snapshot,
                    lambda **fields: self._log(log, frame=int(frame), attempt=self.attempts,
                                               reasons=reasons, **fields))
                old = anonymous_footprint(before['resources']['gauges'])
                new = anonymous_footprint(after['resources']['gauges'])
                released = old-new if old is not None and new is not None else None
                status = 'ok'
            except Exception as error:
                self._log(log, phase='error', frame=int(frame), attempt=self.attempts,
                          error=type(error).__name__+': '+str(error)[:200])
            finally:
                # Insufficient benefit or errors back off even under pressure.
                # Never retry each frame or use low system memory to bypass cooldown.
                useful = status == 'ok' and released is not None and released >= self.min_release
                self.cooldown = (self.base_cooldown if useful else
                                 min(self.max_cooldown, self.cooldown*2))
                completed = time.monotonic()
                self.next_allowed = completed+self.cooldown
                self.next_check = completed+self.check_interval
                self._log(log, phase='finished', frame=int(frame), attempt=self.attempts,
                          status=status, footprint_released_mib=released, useful=useful,
                          next_cooldown_s=self.cooldown, total_host_ms=(completed-started)*1000)
