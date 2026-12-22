"""Opt-in lifecycle for historical non-keyframe hole insertion only.

Admission precedes the insertion renderer and seed/depth loading. It never
removes a view from training, changes its pose/graph ownership, or resets after
a loop correction. Age counts registered keyframes and cooldowns count online
mapping rounds; individual training iterations do not wake an exhausted view.
"""
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
import json


SWITCH = 'use_nonkeyframe_hole_budget'
PREFIX = 'nonkeyframe_hole_'
DEFAULTS = dict(max_attempts_per_view=3, max_points_per_view=1000,
    max_keyframe_age=30, min_round_interval=5,
    empty_cooldown_rounds=20, max_consecutive_zeros=2,
    max_attempts_per_round=1, max_points_per_round=500, budget_log_every=100)


def _settings(owner):
    return getattr(owner, 'config', {}).get('Backend', {}).get('Mapping', {})


def enabled(owner):
    value = _settings(owner).get(SWITCH, False)
    return value.strip().lower() in ('1', 'true', 'yes', 'on') if isinstance(value, str) else bool(value)


def _options(owner):
    cfg = _settings(owner)
    result = {}
    for key, default in DEFAULTS.items():
        value = cfg.get(PREFIX + key, default)
        try:
            integer = int(value)
            valid = not isinstance(value, bool) and float(value) == integer and integer >= 0
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid or (key == 'budget_log_every' and integer < 1):
            raise ValueError('invalid non-keyframe hole budget option ' + PREFIX + key)
        result[key] = integer
    return result


@dataclass
class _View:
    attempts: int = 0
    points: int = 0
    zero_attempts: int = 0
    consecutive_zeros: int = 0
    next_round: int = 0
    retired_reason: object = None


@dataclass
class Ticket:
    allowed: bool
    reason: str
    frame: int
    max_points: int = 0
    anchor_id: object = None
    round_index: int = 0
    completed: bool = False


class HoleBudget:
    def __init__(self, options):
        self.options = options
        self.views = {}
        self.totals = Counter()
        self.skips = Counter()
        self.round_index = 0
        self.anchors = ()
        self.round_attempts = self.round_points = 0
        self.last_frame = None

    def begin(self, viewpoints):
        self.round_index += 1
        self.round_attempts = self.round_points = 0
        # Camera scalar metadata only: no payload restore, tensor access, or
        # Gaussian/chunk traversal is needed to reject an insertion.
        self.anchors = tuple(sorted(int(uid) for uid, view in viewpoints.items()
            if not getattr(view, 'is_mapping_nonkeyframe', False)))

    def reserve(self, view, max_points):
        uid = int(view.uid)
        self.last_frame = uid
        state = self.views.setdefault(uid, _View())
        opt = self.options
        reason = state.retired_reason
        if reason is None:
            if getattr(view, 'mapping_payload_retired', False):
                reason = state.retired_reason = 'payload_retired'
            elif not self.anchors:
                reason = 'no_keyframe_anchor'
            elif len(self.anchors) - bisect_right(self.anchors, uid) > opt['max_keyframe_age']:
                reason = state.retired_reason = 'keyframe_age'
            elif state.attempts >= opt['max_attempts_per_view']:
                reason = state.retired_reason = 'view_attempt_budget'
            elif state.points >= opt['max_points_per_view']:
                reason = state.retired_reason = 'view_point_budget'
            elif state.consecutive_zeros >= opt['max_consecutive_zeros']:
                reason = state.retired_reason = 'consecutive_zero_budget'
            elif self.round_index < state.next_round:
                reason = 'round_cooldown'
            elif self.round_attempts >= opt['max_attempts_per_round']:
                reason = 'round_attempt_budget'
            elif self.round_points >= opt['max_points_per_round']:
                reason = 'round_point_budget'
        cap = min(int(max_points), opt['max_points_per_view'] - state.points,
                  opt['max_points_per_round'] - self.round_points)
        if reason is None and cap <= 0:
            reason = 'point_budget'
        if reason is not None:
            self.skips[reason] += 1
            self.totals['skipped'] += 1
            return Ticket(False, reason, uid, round_index=self.round_index)
        state.attempts += 1
        state.next_round = self.round_index + opt['min_round_interval']
        self.round_attempts += 1
        self.totals['attempts'] += 1
        anchor_index = max(0, bisect_right(self.anchors, uid) - 1)
        return Ticket(True, 'allowed', uid, cap, self.anchors[anchor_index],
                      self.round_index)

    def finish(self, ticket, added, *, failed=False):
        if not ticket.allowed or ticket.completed or ticket.round_index != self.round_index:
            raise ValueError('hole insertion ticket is not current and unfinished')
        count = int(added)
        if count < 0 or count != added:
            raise ValueError('invalid hole insertion count')
        ticket.completed = True
        state = self.views[ticket.frame]
        state.points += count
        self.round_points += count
        self.totals['points'] += count
        if failed:
            self.totals['errors'] += 1
        if count:
            state.consecutive_zeros = 0
            self.totals['productive_attempts'] += 1
        else:
            state.zero_attempts += 1
            state.consecutive_zeros += 1
            state.next_round = max(state.next_round,
                ticket.round_index + self.options['empty_cooldown_rounds'])
            self.totals['zero_attempts'] += 1
        if count > ticket.max_points:
            self.totals['point_budget_overruns'] += 1

    def summary(self):
        last = self.views.get(self.last_frame)
        return dict(round=self.round_index, keyframes=len(self.anchors),
            last_frame=self.last_frame, views_tracked=len(self.views),
            views_retired=sum(v.retired_reason is not None for v in self.views.values()),
            attempts_per_view_histogram=dict(Counter(v.attempts for v in self.views.values())),
            last_view=(None if last is None else dict(attempts=last.attempts,
                points=last.points, zero_attempts=last.zero_attempts,
                consecutive_zeros=last.consecutive_zeros,
                next_eligible_round=last.next_round, retired_reason=last.retired_reason)),
            round_attempts=self.round_attempts, round_points=self.round_points,
            totals=dict(self.totals), skipped_by_reason=dict(self.skips))


def begin_round(owner):
    if not enabled(owner):
        return None
    budget = getattr(owner, '_nonkeyframe_hole_budget', None)
    if budget is None:
        budget = owner._nonkeyframe_hole_budget = HoleBudget(_options(owner))
    budget.begin(owner.viewpoints)
    return budget


def reserve(owner, view, max_points):
    if not enabled(owner):
        return None  # Preserve the original callback path and point cap.
    budget = getattr(owner, '_nonkeyframe_hole_budget', None)
    if budget is None:
        budget = begin_round(owner)
    return budget.reserve(view, max_points)


def finish(owner, ticket, added, *, failed=False):
    if ticket is not None:
        owner._nonkeyframe_hole_budget.finish(ticket, added, failed=failed)


def end_round(owner):
    if not enabled(owner):
        return
    budget = getattr(owner, '_nonkeyframe_hole_budget', None)
    if budget is None:
        return
    if budget.round_index == 1 or budget.round_index % budget.options['budget_log_every'] == 0:
        try:
            print('Mapping: NonkeyframeHoleBudget ' + json.dumps(
                budget.summary(), allow_nan=False, separators=(',', ':')), flush=True)
        except (OSError, TypeError, ValueError):
            pass
