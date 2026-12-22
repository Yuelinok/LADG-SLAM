"""Budgeted non-keyframe replay, credited only after a valid RGB update.

Half the unobserved quota spans the latest keyframe interval; the other half
drains the oldest unobserved backlog. Remaining slots first drain any unseen
views, then replay the least observed views. A failed render/loss/update never
earns credit. Selection does not change poses, insertion budgets or image masks.
"""
import json
import math

from main.mapping.view_sampling import choose_mapping_viewpoint_ids


def _spread(values, count):
    """Select distinct, evenly spaced temporal bin centers without RNG draws."""
    values = sorted(values)
    count = min(len(values), max(0, int(count)))
    return [values[((2 * i + 1) * len(values)) // (2 * count)]
            for i in range(count)] if count else []


class NonkeyframeTrainingCoverage:
    def __init__(self):
        self.successes = {}
        self.successful_steps = 0
        self.keyframe_rounds = 0
        self.last_keyframe = None
        self.log_due = False
        self.eligible = ()
        self.selected = ()
        self.budget = 0

    def plan(self, nonkeyframes, keyframes, count, budget):
        pool = sorted(set(int(uid) for uid in nonkeyframes))
        anchors = sorted(set(int(uid) for uid in keyframes))
        newest = anchors[-1] if anchors else None
        if newest != self.last_keyframe:
            self.keyframe_rounds += 1
            self.last_keyframe = newest
            self.log_due = self.keyframe_rounds == 1 or self.keyframe_rounds % 10 == 0
        count = min(len(pool), max(0, int(count)))
        unseen = [uid for uid in pool if not self.successes.get(uid, 0)]
        recent_start = anchors[-2] if len(anchors) >= 2 else (anchors[0] if anchors else 0)
        recent = [uid for uid in unseen if uid >= recent_start]
        selected = _spread(recent, (count + 1) // 2)
        chosen = set(selected)
        # FIFO backlog prevents repeated recent sampling from starving history.
        selected.extend(uid for uid in unseen if uid not in chosen)
        selected = selected[:count]
        chosen = set(selected)
        if len(selected) < count:
            replay = [uid for uid in pool if uid not in chosen]
            while replay and len(selected) < count:
                minimum = min(self.successes.get(uid, 0) for uid in replay)
                level = [uid for uid in replay if self.successes.get(uid, 0) == minimum]
                batch = _spread(level, count - len(selected))
                selected.extend(batch)
                chosen.update(batch)
                replay = [uid for uid in replay if uid not in chosen]
        self.eligible, self.selected, self.budget = tuple(pool), tuple(selected), int(budget)
        return selected

    def observe_success(self, viewpoint, stats):
        uid = int(viewpoint.uid)
        if (not getattr(viewpoint, 'is_mapping_nonkeyframe', False)
                or getattr(viewpoint, 'mapping_payload_retired', False)
                or uid not in self.eligible
                or int(stats.get('valid_rgb', 0)) <= 0
                or not math.isfinite(float(stats.get('rgb_mse', float('nan'))))):
            return False
        self.successes[uid] = self.successes.get(uid, 0) + 1
        self.successful_steps += 1
        replay = getattr(self, "covis", None)
        if replay is not None:
            replay.record(uid, stats["rgb_mse"])
        return True

    def summary(self):
        trained = sum(self.successes.get(uid, 0) > 0 for uid in self.eligible)
        summary = dict(policy='coverage', keyframe_round=self.keyframe_rounds,
                    newest_keyframe=self.last_keyframe, budget=self.budget,
                    selected_nonkeyframes=len(self.selected),
                    eligible_nonkeyframes=len(self.eligible),
                    eligible_trained_unique=trained,
                    eligible_untrained=len(self.eligible) - trained,
                    unique_trained_total=len(self.successes),
                    successful_steps=self.successful_steps)
        replay = getattr(self, "covis", None)
        if replay is not None:
            summary["online_covis"] = replay.summary()
        return summary


def choose_coverage_viewpoint_ids(mapper, viewpoints, candidate_ids, steps,
                                  apply_history_window=True):
    params = mapper.params
    valid = list(dict.fromkeys(int(uid) for uid in candidate_ids
                 if int(uid) in viewpoints
                 and not getattr(viewpoints[int(uid)], 'mapping_payload_retired', False)))
    nonkeys = [uid for uid in valid if getattr(viewpoints[uid], 'is_mapping_nonkeyframe', False)]
    nonkey_set = set(nonkeys)
    keyframes = [uid for uid in valid if uid not in nonkey_set]
    if apply_history_window and params.use_history_window and keyframes:
        keyframes = sorted(keyframes)[-max(1, int(params.history_window_keyframes)):]
        nonkeys = [uid for uid in nonkeys if uid >= keyframes[0]]
    state = getattr(mapper, '_nonkeyframe_training_coverage', None)
    if state is None:
        state = mapper._nonkeyframe_training_coverage = NonkeyframeTrainingCoverage()
    steps = max(0, int(steps))
    quota = max(0, int(params.nonkeyframe_sample_count))
    training = getattr(mapper, 'config', {}).get('Training', {})
    if apply_history_window and training.get('nonkeyframe_use_mature_budget_increment', False):
        # Use additional scheduled work on non-keyframes while keeping the
        # original keyframe slots in the same mapping round.
        quota += max(0, steps - int(params.keyframe_iterations))
    quota = min(len(nonkeys), quota, max(0, steps - bool(keyframes)))
    sampled = state.plan(nonkeys, keyframes, quota, steps)
    replay_slots = int(training.get('nonkeyframe_covis_replay_slots', 0))
    if apply_history_window and replay_slots > 0 and keyframes:
        from main.mapping.nonkeyframe_covis import apply_covis
        sampled = apply_covis(mapper, viewpoints, nonkeys, max(keyframes), sampled, replay_slots)
    elif getattr(state, 'covis', None) is not None:
        state.covis.added.clear()
        state.covis.credited_this_round.clear()
    selected = choose_mapping_viewpoint_ids(
        keyframes, steps - len(sampled), params.max_train_keyframes,
        params.force_recent_mapping, params.mapping_recent_keyframes,
        params.mapping_recent_iterations, mapper.rng)
    selected.extend(sampled)
    if not keyframes and sampled:
        selected = (sampled * ((steps + len(sampled) - 1) // len(sampled)))[:steps]
    mapper.rng.shuffle(selected)
    return selected


def record_mapping_success(mapper, viewpoint, stats):
    """Call after the finite RGB loss has actually completed its Adam update."""
    state = getattr(mapper, '_nonkeyframe_training_coverage', None)
    if state is not None:
        state.observe_success(viewpoint, stats)


def finish_coverage_round(mapper):
    state = getattr(mapper, '_nonkeyframe_training_coverage', None)
    if state is not None and state.log_due:
        print('Mapping: NonkeyframeTrainingCoverage ' + json.dumps(
            state.summary(), allow_nan=False, separators=(',', ':')), flush=True)
        state.log_due = False
