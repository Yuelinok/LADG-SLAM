"""Opt-in exact-content cache for the finite, deterministic CPU ground domain.

The production classifier is pure in its point values, pose, and Training
configuration. Cache only its full unsampled mask. Byte comparison deliberately
distinguishes signed zero and every NaN payload; nonfinite misses are not stored.
No tensor version, model epoch, pointer, or caller-owned storage certifies a hit.
"""
import json
import math
import struct
from types import MethodType

import numpy as np
import torch


OPTION = 'use_lio_ground_map_mask_cache'
MAX_CACHE_BYTES = 64 * 1024 * 1024
_ATTRIBUTE = '_lio_ground_map_mask_cache_entry'
STATS_ATTRIBUTE = '_lio_ground_map_mask_cache_stats'
_DEFAULTS = (
    ('lio_ground_min_range', 1.0),
    ('lio_ground_max_range', 80.0),
    ('lio_ground_num_rings', 20),
    ('lio_ground_num_sectors', 60),
    ('lio_ground_min_points_per_bin', 8),
    ('lio_ground_seed_height_thresh', 0.35),
    ('lio_ground_fit_residual_thresh', 0.2),
    ('lio_ground_max_slope', 0.25),
    ('lio_ground_flat_height_thresh', 0.18),
    ('lio_ground_refine_iters', 2),
    ('use_lio_batched_ground_partition', False),
    ('lio_local_map_radius', 35.0),
)


def _scalar_key(value):
    if value is None:
        return ('none',)
    if type(value) is bool:
        return ('bool', value)
    if type(value) is int:
        return ('int', value)
    if type(value) is float and math.isfinite(value):
        return ('float64', struct.pack('=d', value))
    raise ValueError('unsupported or nonfinite cache configuration')


def _cpu_runtime_key():
    # A configuration request alone does not certify the current BLAS setting.
    if torch.get_num_threads() != 1:
        return None
    try:
        from threadpoolctl import threadpool_info
        libraries = threadpool_info()
    except (ImportError, RuntimeError):
        return None
    blas = [item for item in libraries if item.get('user_api') == 'blas']
    if not blas or any(item.get('num_threads') != 1 for item in blas):
        return None
    return tuple(sorted((str(item.get('filepath')), str(item.get('version')),
                         str(item.get('internal_api')), item['num_threads'])
                        for item in blas))


def _key(owner, pose, max_range):
    config = getattr(owner, 'config', None)
    training = config.get('Training') if type(config) is dict else None
    if type(training) is not dict or training.get(OPTION, False) is not True:
        return None
    if type(training.get('runtime_cpu_threads')) is not int or training['runtime_cpu_threads'] != 1:
        return None
    classifier = getattr(owner, '_polar_ground_mask_np', None)
    if (not isinstance(classifier, MethodType) or classifier.__self__ is not owner
            or classifier.__func__ is not getattr(type(owner), '_polar_ground_mask_np', None)):
        return None
    function = classifier.__func__
    if (not hasattr(function, '__code__')
            or function.__globals__.get('np') is not np):
        return None
    runtime = _cpu_runtime_key()
    if runtime is None:
        return None
    if (type(pose) is not np.ndarray or pose.dtype != np.float64
            or pose.shape != (4, 4) or not pose.flags.c_contiguous):
        return None
    try:
        settings = tuple((name, _scalar_key(training.get(name, default)))
                         for name, default in _DEFAULTS)
        range_key = _scalar_key(max_range)
    except (ValueError, OverflowError):
        return None
    # Replaced classifier/code/solver or NumPy floating-error policy must miss.
    return (function, function.__code__, np.linalg.lstsq, np.linalg.inv,
            tuple(sorted(np.geterr().items())), runtime, settings, range_key,
            pose.tobytes(order='C'))


def _eligible_points(points):
    return (type(points) is torch.Tensor and points.device.type == 'cpu'
            and points.dtype == torch.float32 and points.layout == torch.strided
            and points.ndim == 2 and points.shape[1] == 3 and points.shape[0] > 0
            and points.is_contiguous()
            and points.numel() * points.element_size() + points.shape[0] <= MAX_CACHE_BYTES)


def _bits_equal(left, right):
    return left.shape == right.shape and torch.equal(left.view(torch.uint8), right.view(torch.uint8))


def _entry_bytes(owner):
    entry = getattr(owner, _ATTRIBUTE, None)
    if not isinstance(entry, _Entry):
        return 0
    return (entry.xyz.numel() * entry.xyz.element_size()
            + entry.mask.numel() * entry.mask.element_size())


def _record(owner, event, reason, points):
    """Bounded host counters; metadata only, with no tensor value readbacks."""
    config = getattr(owner, 'config', None)
    cfg = config.get('Training') if type(config) is dict else None
    if type(cfg) is not dict or cfg.get(OPTION, False) is not True:
        return
    stats = getattr(owner, STATS_ATTRIBUTE, None)
    if type(stats) is not dict:
        stats = dict(calls=0, hit=0, miss=0, bypass=0, entry_bytes=0, peak_entry_bytes=0)
        setattr(owner, STATS_ATTRIBUTE, stats)
    stats['calls'] += 1
    stats[event] += 1
    stats['entry_bytes'] = _entry_bytes(owner)
    stats['peak_entry_bytes'] = max(stats['peak_entry_bytes'], stats['entry_bytes'])
    stats['last_reason'] = reason
    frame = getattr(owner, '_lio_local_map_query_frame_uid', -1)
    stats['frame'] = int(frame) if type(frame) is int else -1
    stats['points'] = int(points.shape[0]) if isinstance(points, torch.Tensor) and points.ndim else 0
    interval = cfg.get('lio_ground_map_mask_cache_log_interval', 100)
    interval = max(1, min(interval, 1000000)) if type(interval) is int else 100
    if cfg.get('lio_ground_map_mask_cache_debug', True) and (
            stats['calls'] == 1 or stats['calls'] % interval == 0):
        print('LIOGroundMapMaskCache ' + json.dumps(stats, separators=(',', ':')), flush=True)


class _Entry:
    def __init__(self, key, xyz, mask):
        self.key, self.xyz, self.mask = key, xyz, mask


class CacheTicket:
    def __init__(self, owner, key, source=None, snapshot=None, cached_result=None,
                 pose=None, max_range=None):
        self.cached_result = cached_result
        self._owner, self._key = owner, key
        self._source, self._snapshot = source, snapshot
        self._pose, self._max_range = pose, max_range

    def store(self, result):
        """Store successful ordinary CPU bool (N,) results in owned storage."""
        if self._snapshot is None:
            return
        if (type(result) is not torch.Tensor or result.device.type != 'cpu'
                or result.dtype != torch.bool or result.layout != torch.strided
                or result.shape != (self._snapshot.shape[0],)
                or _key(self._owner, self._pose, self._max_range) != self._key
                or not _bits_equal(self._source.detach(), self._snapshot)):
            return
        entry = _Entry(self._key, self._snapshot, result.detach().clone())
        setattr(self._owner, _ATTRIBUTE, entry)
        stats = getattr(self._owner, STATS_ATTRIBUTE, None)
        if type(stats) is dict:
            stats['entry_bytes'] = _entry_bytes(self._owner)
            stats['peak_entry_bytes'] = max(stats['peak_entry_bytes'], stats['entry_bytes'])
        self._snapshot = None


def prepare_ground_mask_cache(owner, points, pose, max_range=None):
    """Return a hit clone or a miss ticket; None means run the old path only.

    Requires the existing pure production method and the process's configured
    single-thread CPU numeric domain. Exceptions from the uncached method still
    propagate; the caller stores only after it returns successfully.
    """
    if not _eligible_points(points):
        _record(owner, 'bypass', 'unsupported_points_or_size', points)
        return None
    key = _key(owner, pose, max_range)
    if key is None:
        _record(owner, 'bypass', 'provenance_or_config', points)
        return None
    entry = getattr(owner, _ATTRIBUTE, None)
    if isinstance(entry, _Entry) and entry.key == key and _bits_equal(points.detach(), entry.xyz):
        _record(owner, 'hit', 'exact_content', points)
        return CacheTicket(owner, key, cached_result=entry.mask.clone())
    # Do not repeatedly scan finiteness on a hit: its owned snapshot passed here.
    if not bool(torch.isfinite(points).all()) or not bool(np.isfinite(pose).all()):
        _record(owner, 'bypass', 'nonfinite_input', points)
        return None
    # Evict before allocating the new owned snapshot; only one entry is retained.
    setattr(owner, _ATTRIBUTE, None)
    entry = None
    _record(owner, 'miss', 'new_content_or_key', points)
    return CacheTicket(owner, key, source=points,
                       snapshot=points.detach().clone(memory_format=torch.contiguous_format),
                       pose=pose, max_range=max_range)
