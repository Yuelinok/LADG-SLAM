"""Retry a rejected direct update using individual Gaussian surfaces in uncovered rows."""
import copy
import json
import time


# Native diagnostic fields read by the subsequent fallback path. On a rejected
# retry return them to the state of the original center-plane solve.
_DIAGNOSTICS = (
    "_last_lio_icp_inliers", "_last_lio_icp_rmse", "_last_lio_icp_fitness",
    "_last_lio_direct_eskf_diagnostics", "_last_lio_direct_rotation_guard",
    "_last_lio_direct_eskf_condition", "_last_lio_direct_eskf_degenerate_dof",
    "_last_lio_direct_eskf_correspondence_distance", "_last_lio_bias_trust",
)
_MISSING = object()


def retry_rejected_update(owner, viewpoint, inputs, predicted_translation, target, center_search, reason):
    from main.lio.lio_ellipsoid_target import build_retry_search
    started = time.perf_counter()
    base_fitness = float(owner._last_lio_icp_fitness)
    search = build_retry_search(owner, viewpoint, inputs, target, center_search)
    if search is None:
        print("GaussianPlaneRetry " + json.dumps(dict(
            frame=int(viewpoint.uid), primary=reason, accepted=False, reason="unavailable",
            base_fitness=base_fitness, ms=1000*(time.perf_counter()-started))), flush=True)
        return False, None

    # The primary solver has not reached its state-injection or guard finish.
    # Isolate the retry's guard records/diagnostics, including failed updates.
    original_state = owner.lio_state
    originals = {k: getattr(owner, k, _MISSING) for k in _DIAGNOSTICS}
    pending = getattr(owner, "_lio_motion_diagnostics_pending", _MISSING)
    owner.lio_state = owner._clone_lio_state_dict(original_state)
    if pending is not _MISSING and pending is not None:
        owner._lio_motion_diagnostics_pending = copy.deepcopy(pending)

    accepted = False
    try:
        accepted, pose = owner._lio_direct_scan_to_map_once(
            viewpoint, inputs, predicted_translation, plane_search_override=search)
        diag = owner._last_lio_direct_eskf_diagnostics
        counts = search.last_counts
        record = dict(frame=int(viewpoint.uid), primary=reason, accepted=bool(accepted),
                      reason=diag['reason'], failed_gates=diag.get('failed_gates', []),
                      base_fitness=base_fitness, fitness=float(owner._last_lio_icp_fitness),
                      centers=int(counts.get('center_matches', 0)),
                      extra=int(counts.get('ellipsoid_matches', 0)),
                      iterations=len(diag['iterations']), ms=1000*(time.perf_counter()-started))
        print("GaussianPlaneRetry " + json.dumps(record, allow_nan=False), flush=True)
        return accepted, pose
    finally:
        if not accepted:
            owner.lio_state = original_state
            for k, value in originals.items():
                if value is _MISSING:
                    if hasattr(owner, k):
                        delattr(owner, k)
                else:
                    setattr(owner, k, value)
            if pending is not _MISSING:
                owner._lio_motion_diagnostics_pending = pending
