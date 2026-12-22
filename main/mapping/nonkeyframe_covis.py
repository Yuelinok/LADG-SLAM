"""Spend a bounded share of ordinary repeated NKF observations on committed, co-visible visits."""
from collections import defaultdict

import numpy as np
import torch


def _version(tensor):
    return None if torch.is_inference(tensor) else tensor._version


def _poses(state, views, uids):
    """Read world-space camera center/forward. Batch transfers, refresh on any pose change."""
    cache = state.pose_cache
    groups = defaultdict(list)
    rows = {}
    for uid in uids:
        view = views.get(uid)
        R, T = getattr(view, 'R', None), getattr(view, 'T', None)
        if (not isinstance(R, torch.Tensor) or not isinstance(T, torch.Tensor)
                or R.shape != (3, 3) or T.numel() != 3 or R.device != T.device):
            continue
        sig = (_version(R), _version(T))
        saved = cache.get(uid)
        if (saved and saved[0] is R and saved[1] is T and saved[2] == sig
                and None not in sig):
            rows[uid] = saved[3]
        else:
            groups[(R.device, R.dtype)].append((uid, R, T, sig))
    for batch in groups.values():
        with torch.no_grad():
            rotation = torch.stack([r for _, r, _, _ in batch]).float()
            translation = torch.stack([t.reshape(3) for _, _, t, _ in batch]).float()
            centers = -torch.bmm(rotation.transpose(1, 2), translation[:, :, None]).squeeze(-1)
            poses = torch.cat([centers, rotation[:, 2]], dim=1).cpu().numpy()
        for (uid, R, T, sig), pose in zip(batch, poses):
            cache[uid] = (R, T, sig, pose)
            rows[uid] = pose
    return rows


def _nearby(rows, uids, ref):
    available = [u for u in uids if u in rows]
    if not available:
        return []
    poses = np.stack([rows[u] for u in available])
    valid = (np.sum((poses[:, :3] - ref[:3])**2, axis=1) <= 100.) & (poses[:, 3:] @ ref[3:] >= .94)
    return [u for u, take in zip(available, valid) if take]


class CovisReplay:
    def __init__(self):
        self.pose_cache = {}
        self.pairs = set()
        self.credits = {}
        self.last_mse = {}
        self.added = set()
        self.credited_this_round = set()
        self.replay_count = 0
        self.scheduled = 0
        self.succeeded = 0
        self.completed_pairs = 0
        self.last = {}

    def discover(self, rows, old, recent, newest):
        if newest not in rows:
            return set(), set()
        old = _nearby(rows, old, rows[newest])
        recent = _nearby(rows, recent, rows[newest])
        if not old or not recent:
            return set(), set()
        # One nearest opposite-visit observation per endpoint. Every stored pair
        # also passes the angle/distance test directly, not just via a common KF.
        a = np.stack([rows[u] for u in old]); b = np.stack([rows[u] for u in recent])
        distances = np.sum((a[:, None, :3] - b[None, :, :3])**2, axis=-1)
        valid = ((distances <= 100.) & (a[:, 3:] @ b[:, 3:].T >= .94)
                 & (np.asarray(recent)[None, :] - np.asarray(old)[:, None] >= 160))
        distances[~valid] = np.inf
        for i in np.flatnonzero(valid.any(axis=1)):
            self.pairs.add((old[i], recent[int(np.argmin(distances[i]))]))
        for j in np.flatnonzero(valid.any(axis=0)):
            self.pairs.add((old[int(np.argmin(distances[:, j]))], recent[j]))
        return set(old), set(recent)

    def available(self, rows, pool, selected, successes, local_old, local_recent):
        options = []
        for a, b in self.pairs:
            if (a not in pool or b not in pool or a not in rows or b not in rows
                    or not successes.get(a) or (not successes.get(b) and b not in selected)):
                continue
            ra, rb = rows[a], rows[b]
            distance_sq = np.sum((ra[:3] - rb[:3]) ** 2)
            if not (distance_sq <= 100. and ra[3:] @ rb[3:] >= .94):
                continue
            # Cycle through aligned pairs fairly. Use the most recent real RGB
            # update's loss as a tie-break among equally replayed pairs.
            credit_a, credit_b = self.credits.get(a, 0), self.credits.get(b, 0)
            mse = self.last_mse.get(a, 0.) + self.last_mse.get(b, 0.)
            local = a in local_old and b in local_recent
            options.append((not local, max(credit_a, credit_b), credit_a + credit_b, -mse, distance_sq, a, b))
        return sorted(options)

    def record(self, uid, mse):
        self.last_mse[uid] = float(mse)
        if uid in self.added:
            self.succeeded += 1
            self.added.remove(uid)
        if uid in self.credited_this_round:
            self.credits[uid] = self.credits.get(uid, 0) + 1
            self.credited_this_round.remove(uid)

    def summary(self):
        return dict(known_pairs=len(self.pairs), rounds_with_pairs=self.replay_count,
                    selected_pairs=self.completed_pairs, duplicate_slots_replaced=self.scheduled,
                    replaced_slots_optimized=self.succeeded, last=self.last)


def apply_covis(mapper, views, valid, newest, selected, slots):
    state = mapper._nonkeyframe_training_coverage
    replay = getattr(state, 'covis', None)
    if replay is None:
        replay = state.covis = CovisReplay()
    replay.added.clear()
    replay.credited_this_round = set()
    replay.last = {}
    loops = getattr(mapper, '_confirmed_covis_pairs', ())
    if not loops or newest is None or slots < 2 or not selected:
        return selected
    chosen = set(selected)
    eligible = set(valid)
    # A pair can only enter the store after both its visits and the geometrical
    # loop transaction have arrived. Continue supervising confirmed pairs after
    # leaving the locality; recheck the latest corrected poses at each use.
    anchors = [earlier for later, earlier in loops if 0 <= newest - later <= 360]
    old = sorted(u for u in valid if newest - u >= 160 and state.successes.get(u, 0)
                 and any(abs(u - anchor) <= 360 for anchor in anchors)) if anchors else []
    recent = sorted(u for u in valid if 0 < newest - u <= 40) if old else []
    candidates = {u for pair in replay.pairs for u in pair if u in eligible}
    rows = _poses(replay, views, candidates | set(old) | set(recent) | {newest})
    local_old, local_recent = replay.discover(rows, old, recent, newest)
    options = replay.available(rows, eligible, chosen, state.successes, local_old, local_recent)
    if not options:
        return selected
    # A view with zero successful prior RGB updates cannot be displaced.
    # Keep all protected endpoints and remove the most-trained repeats first.
    result = list(selected)
    donors = sorted(range(len(result)), key=lambda i: (-state.successes.get(result[i], 0), i))
    protected = set()
    scheduled = set()
    pairs = []
    for _, _, _, _, _, a, b in options:
        if a in protected or b in protected:
            continue
        missing = [u for u in (a, b) if u not in chosen]
        victims = [i for i in donors if state.successes.get(result[i], 0) and result[i] not in protected
                   and result[i] != a and result[i] != b][:len(missing)]
        if len(victims) != len(missing):
            continue
        for i, uid in zip(victims, missing):
            chosen.remove(result[i]); result[i] = uid; chosen.add(uid); scheduled.add(uid)
        protected.update((a, b)); pairs.append((a, b))
        if len(pairs) >= slots // 2:
            break
    if pairs:
        replay.added = scheduled
        replay.credited_this_round = protected
        replay.replay_count += 1
        replay.completed_pairs += len(pairs)
        replay.scheduled += len(scheduled)
        replay.last = dict(newest=int(newest), pairs=[list(p) for p in pairs], added=sorted(scheduled))
    state.selected = tuple(result)
    return result
