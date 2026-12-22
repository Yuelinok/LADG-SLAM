"""Bounded, opt-in RAM copies of immutable input file bytes.

Only the TUM dataset construction imports this module when explicitly enabled.
Decoded RGB arrays, camera tensors and LiDAR numeric caches retain their normal
lifetimes. Files which cannot be copied keep their original read path.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from numbers import Integral
import os
import time


DEFAULT_MAX_BYTES = 4 * 1024 ** 3
DEFAULT_MAX_FILE_BYTES = 32 * 1024 ** 2


def _integer(value, name, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, Integral) or not minimum <= value <= maximum:
        raise ValueError('Dataset.' + name + ' must be an integer in [%d, %d]' % (minimum, maximum))
    return int(value)


def _read_file(path, maximum, remaining_budget=None):
    """Bound each read, including a file that grows between stat and read."""
    started = time.perf_counter()
    try:
        with open(path, 'rb') as stream:
            before = os.fstat(stream.fileno())
            if before.st_size > maximum:
                return None, 'oversized', time.perf_counter() - started
            if remaining_budget is not None and before.st_size > remaining_budget:
                return None, 'budget_skipped', time.perf_counter() - started
            payload = stream.read(before.st_size + 1)
            after = os.fstat(stream.fileno())
        if (len(payload) != before.st_size or after.st_size != before.st_size
                or after.st_mtime_ns != before.st_mtime_ns):
            return None, 'changed', time.perf_counter() - started
        return payload, 'read', time.perf_counter() - started
    except Exception:
        return None, 'error', time.perf_counter() - started


class InputByteCache:
    """At most max_bytes retained, plus workers bounded in-flight reads.

    FIFO result admission makes budget selection independent of worker finish
    order. No future survives construction, and only immutable bytes are stored.
    The dataset files are assumed static for the life of this explicit cache.
    """
    def __init__(self, paths, *, max_bytes=DEFAULT_MAX_BYTES, workers=4,
                 max_file_bytes=DEFAULT_MAX_FILE_BYTES):
        self.max_bytes = _integer(max_bytes, 'input_byte_cache_max_bytes', 0, 2 ** 63 - 1)
        self.workers = _integer(workers, 'input_byte_cache_workers', 1, 64)
        self.max_file_bytes = _integer(max_file_bytes, 'input_byte_cache_max_file_bytes', 1, 2 ** 63 - 1)
        self._payloads = {}
        self._stats = dict(unique_files=0, cached_files=0, cached_bytes=0,
            skipped_none=0, duplicates=0, oversized=0, changed=0, errors=0,
            budget_skipped=0, max_pending=0, read_wall_sum_s=0.0,
            hits=0, lookup_misses=0)
        started = time.perf_counter()
        seen = set()
        pending = deque()
        try:
            pool = ThreadPoolExecutor(max_workers=self.workers) if self.max_bytes else None
        except Exception:
            pool = None
        try:
            for path in paths:
                if path is None:
                    self._stats['skipped_none'] += 1
                    continue
                path = os.fspath(path)
                if path in seen:
                    self._stats['duplicates'] += 1
                    continue
                seen.add(path)
                self._stats['unique_files'] += 1
                if self._stats['cached_bytes'] >= self.max_bytes:
                    self._stats['budget_skipped'] += 1
                    continue
                if pool is None:
                    self._stats['errors'] += 1
                    continue
                try:
                    future = pool.submit(_read_file, path, self.max_file_bytes,
                                         self.max_bytes - self._stats['cached_bytes'])
                except Exception:
                    self._stats['errors'] += 1
                    continue
                pending.append((path, future))
                self._stats['max_pending'] = max(self._stats['max_pending'], len(pending))
                if len(pending) >= self.workers:
                    self._admit(*pending.popleft())
            while pending:
                self._admit(*pending.popleft())
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
        self._stats['build_wall_s'] = time.perf_counter() - started

    def _admit(self, path, future):
        try:
            payload, reason, elapsed = future.result()
        except Exception:
            self._stats['errors'] += 1
            return
        self._stats['read_wall_sum_s'] += float(elapsed)
        if payload is None:
            counter = reason if reason in ('oversized', 'changed', 'budget_skipped') else 'errors'
            self._stats[counter] += 1
            return
        if len(payload) > self.max_file_bytes:
            self._stats['oversized'] += 1
            return
        if self._stats['cached_bytes'] + len(payload) > self.max_bytes:
            self._stats['budget_skipped'] += 1
            return
        self._payloads[path] = payload
        self._stats['cached_bytes'] += len(payload)
        self._stats['cached_files'] += 1

    def get(self, path):
        payload = self._payloads.get(os.fspath(path)) if path is not None else None
        self._stats['hits' if payload is not None else 'lookup_misses'] += 1
        return payload

    def summary(self):
        return dict(self._stats, max_bytes=self.max_bytes, workers=self.workers,
            max_file_bytes=self.max_file_bytes,
            inflight_byte_bound=self.workers * (self.max_file_bytes + 1),
            misses=self._stats['unique_files'] - self._stats['cached_files'])


def build(paths, dataset_config):
    """Construct inside the measured dataset startup and print one summary."""
    cache = InputByteCache(paths,
        max_bytes=dataset_config.get('input_byte_cache_max_bytes', DEFAULT_MAX_BYTES),
        workers=dataset_config.get('input_byte_cache_workers', 4),
        max_file_bytes=dataset_config.get('input_byte_cache_max_file_bytes', DEFAULT_MAX_FILE_BYTES))
    print('InputByteCache ' + json.dumps(cache.summary(), separators=(',', ':'), allow_nan=False), flush=True)
    return cache
