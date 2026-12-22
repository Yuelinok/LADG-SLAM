"""Independent exact-content cache for unsampled raw-scan ground labels.

Only the polar ground classification is reused. Every caller still performs
its complete original ground-retention draws, counters and row selection.
The existing world-map ground cache uses different attributes and is untouched.
"""
import json
from types import MethodType

import numpy as np

from main.lio.lio_ground_mask_cache import _cpu_runtime_key, _scalar_key


OPTION = 'use_lio_raw_ground_mask_cache'
MAX_CACHE_BYTES = 16 * 1024 * 1024
ATTRIBUTE = '_lio_raw_ground_mask_cache_entry'
STATS_ATTRIBUTE = '_lio_raw_ground_mask_cache_stats'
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
)


def _key(owner, max_range):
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
    if (not hasattr(function, '__code__') or function.__globals__.get('np') is not np):
        return None
    runtime = _cpu_runtime_key()
    if runtime is None:
        return None
    try:
        settings = tuple((name, _scalar_key(training.get(name, default)))
                         for name, default in _DEFAULTS)
        range_key = _scalar_key(max_range)
    except (ValueError, OverflowError):
        return None
    from main.lio.lio_ground_partition import patch_positions
    return (function, function.__code__, np.linalg.lstsq, np.argsort,
            patch_positions, tuple(sorted(np.geterr().items())), runtime,
            settings, range_key)


def _eligible(points):
    return (type(points) is np.ndarray and points.dtype == np.float32
            and points.ndim == 2 and points.shape[1] == 3
            and points.shape[0] > 0 and points.flags.c_contiguous
            and points.nbytes + points.shape[0] <= MAX_CACHE_BYTES)


def _bits_equal(first, second):
    return (first.dtype == second.dtype and first.shape == second.shape
            and np.array_equal(first.view(np.uint8), second.view(np.uint8)))


def _record(owner, event, frame_uid, reason):
    stats = getattr(owner, STATS_ATTRIBUTE, None)
    if type(stats) is not dict:
        stats = dict(calls=0, hit=0, miss=0, bypass=0, entry_bytes=0, peak_entry_bytes=0)
        setattr(owner, STATS_ATTRIBUTE, stats)
    stats['calls'] += 1
    stats[event] += 1
    stats['frame'] = int(frame_uid) if isinstance(frame_uid, (int, np.integer)) else -1
    stats['last_event'] = event
    stats['last_reason'] = reason
    entry = getattr(owner, ATTRIBUTE, None)
    stats['entry_bytes'] = 0 if entry is None else entry[1].nbytes + entry[2].nbytes
    stats['peak_entry_bytes'] = max(stats['peak_entry_bytes'], stats['entry_bytes'])


def _emit(owner):
    training = getattr(owner, 'config', {}).get('Training', {})
    stats = getattr(owner, STATS_ATTRIBUTE, None)
    if (training.get(OPTION, False) is True and type(stats) is dict
            and (stats['calls'] == 1 or stats['calls'] % 100 == 0)):
        # Read-only scalar evidence for actual online support/hits. No scan,
        # tensor values, registration, numerical setting or RNG is touched.
        print('LIORawGroundMaskCache ' + json.dumps(stats, separators=(',', ':')), flush=True)


def raw_ground_mask(owner, points, max_range=None, frame_uid=None):
    """Return the production classifier's labels, reusing only exact matches.

    One owned pre-ground XYZ/mask entry is retained, bounded to 16 MiB. Input
    contents, dtype, shape, classification configuration/implementation and
    the single-thread numerical runtime certify a hit; IDs/pointers/versions
    never do. Unsupported/nonfinite inputs follow the ordinary classifier.
    A returned hit is a copy, so callers cannot poison the cached mask.
    """
    classifier = owner._polar_ground_mask_np
    key = _key(owner, max_range)
    if key is None or not _eligible(points):
        _record(owner, 'bypass', frame_uid, 'unsupported_input_or_numeric_domain')
        result = classifier(points, max_range=max_range)
        _emit(owner)
        return result
    entry = getattr(owner, ATTRIBUTE, None)
    if entry is not None and entry[0] == key and _bits_equal(points, entry[1]):
        _record(owner, 'hit', frame_uid, 'exact_content')
        _emit(owner)
        return entry[2].copy()
    if not np.isfinite(points).all():
        _record(owner, 'bypass', frame_uid, 'nonfinite_input')
        result = classifier(points, max_range=max_range)
        _emit(owner)
        return result
    # Evict the old raw entry before copying. The world-map entry is separate.
    setattr(owner, ATTRIBUTE, None)
    snapshot = np.array(points, dtype=np.float32, order='C', copy=True)
    _record(owner, 'miss', frame_uid, 'new_content_or_key')
    result = classifier(points, max_range=max_range)
    if (type(result) is np.ndarray and result.dtype == np.bool_
            and result.shape == (len(snapshot),)
            and _key(owner, max_range) == key and _bits_equal(points, snapshot)):
        entry = (key, snapshot, result.copy())
        setattr(owner, ATTRIBUTE, entry)
        stats = getattr(owner, STATS_ATTRIBUTE)
        stats['entry_bytes'] = snapshot.nbytes + result.nbytes
        stats['peak_entry_bytes'] = max(stats['peak_entry_bytes'], stats['entry_bytes'])
    _emit(owner)
    return result
