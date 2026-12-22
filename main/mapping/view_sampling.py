"""Viewpoint sampling policies for Gaussian mapping."""

import random
from typing import Iterable, List


def _sample_cycle(
    pool: List[int], count: int, rng: random.Random
) -> List[int]:
    selected: List[int] = []
    while pool and len(selected) < int(count):
        batch = list(pool)
        rng.shuffle(batch)
        selected.extend(batch[: int(count) - len(selected)])
    return selected


def choose_mapping_viewpoint_ids(
    candidate_ids: Iterable[int],
    steps: int,
    max_train_keyframes: int,
    force_recent_mapping: bool,
    mapping_recent_keyframes: int,
    mapping_recent_iterations: int,
    rng: random.Random,
    use_history_window: bool = False,
    history_window_keyframes: int = 200,
    nonkeyframe_ids: Iterable[int] = (),
    nonkeyframe_sample_count: int = 3,
) -> List[int]:
    """Mix recent-keyframe optimization with global historical replay.

    Without a window, preserve the original chronological candidate order and
    RNG behavior. With a window, frame IDs define chronology: keep the newest N
    distinct keyframes (not the last N input-frame indices) before either pool
    is sampled. This only filters training candidates, never map data.
    Non-keyframes use a separate random sample and one step each, leaving the
    remaining budget to the keyframe policy. The window limits both pools by
    the oldest retained keyframe; offline refinement may bypass that window.
    """

    valid_ids = list(dict.fromkeys(int(value) for value in candidate_ids))
    nonkeyframe_set = set(int(value) for value in nonkeyframe_ids)
    if nonkeyframe_set:
        keyframes = [uid for uid in valid_ids if uid not in nonkeyframe_set]
        nonkeyframes = [uid for uid in valid_ids if uid in nonkeyframe_set]
        if use_history_window and keyframes:
            keyframes = sorted(keyframes)[-max(1, int(history_window_keyframes)):]
            nonkeyframes = [uid for uid in nonkeyframes if uid >= keyframes[0]]
        # Reserve one step per sampled non-keyframe within the existing budget.
        # Keep at least one keyframe step when keyframes are available.
        count = min(len(nonkeyframes), max(0, int(nonkeyframe_sample_count)),
                    max(0, int(steps) - bool(keyframes)))
        sampled = rng.sample(nonkeyframes, count) if count else []
        selected = choose_mapping_viewpoint_ids(
            keyframes, int(steps) - len(sampled), max_train_keyframes,
            force_recent_mapping, mapping_recent_keyframes,
            mapping_recent_iterations, rng,
        )
        if not keyframes:
            return _sample_cycle(sampled, max(0, int(steps)), rng)
        selected.extend(sampled)
        rng.shuffle(selected)
        return selected
    if use_history_window:
        valid_ids = sorted(valid_ids)[-max(1, int(history_window_keyframes)):]
    steps = max(0, int(steps))
    if not valid_ids or steps == 0:
        return []

    recent_steps = 0
    if force_recent_mapping:
        recent_steps = min(steps, max(0, int(mapping_recent_iterations)))
    global_steps = steps - recent_steps

    selected: List[int] = []
    if recent_steps > 0:
        recent_count = min(
            len(valid_ids), max(1, int(mapping_recent_keyframes))
        )
        recent_pool = valid_ids[-recent_count:]
        newest = recent_pool[-1]
        # Complete one balanced cycle while guaranteeing the newest view.
        selected.append(newest)
        first_cycle = recent_pool[:-1]
        rng.shuffle(first_cycle)
        first_take = min(len(first_cycle), recent_steps - 1)
        selected.extend(first_cycle[:first_take])
        selected.extend(
            _sample_cycle(recent_pool, recent_steps - len(selected), rng)
        )

    if global_steps > 0:
        global_pool = list(valid_ids)
        cap = min(len(global_pool), max(1, int(max_train_keyframes)))
        if len(global_pool) > cap:
            global_pool = rng.sample(global_pool, cap)
        selected.extend(_sample_cycle(global_pool, global_steps, rng))

    # Avoid assigning the final optimizer steps consistently to one pool.
    rng.shuffle(selected)
    return selected
