"""Bounded coplanar matching and optional tangent-only seed scale adjustment."""
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree


def reliable_plane_pairs(points, basis, scales, rms, reliable, queries, radius, chunk_size=4096):
    """Yield nearest compatible pairs in chunks; indices refer to input arrays.

    Uses at most 32 neighbors within radius, a 15 degree normal gate and mutual
    plane residual gates. Only the supplied reliable set may become a partner.
    """
    if len(reliable) < 2 or not len(queries):
        return
    tree = cKDTree(points[reliable])
    for start in range(0, len(queries), chunk_size):
        query = queries[start:start+chunk_size]
        distances, indices = tree.query(points[query], k=min(32,len(reliable)),
                                        distance_upper_bound=radius)
        valid = np.isfinite(distances)
        neighbors = reliable[np.minimum(indices,len(reliable)-1)]
        delta = points[neighbors]-points[query,None]
        ni, nj = basis[query,:,2], basis[neighbors,:,2]
        offset_i = np.einsum('nki,ni->nk',delta,ni)
        offset_j = np.einsum('nki,nki->nk',delta,nj)
        valid &= (neighbors != query[:,None]) & (distances > 1e-8)
        valid &= np.abs(np.einsum('ni,nki->nk',ni,nj)) >= np.cos(np.deg2rad(15.))
        valid &= np.abs(offset_i) <= np.maximum(.01,3*rms[query])[:,None]
        valid &= np.abs(offset_j) <= np.maximum(.01,3*rms[neighbors])
        tangents = delta-offset_i[:,:,None]*ni[:,None,:]
        lengths = np.linalg.norm(tangents,axis=2)
        valid &= lengths > 1e-8
        best = np.argmin(np.where(valid,distances,np.inf),axis=1)
        row = np.flatnonzero(valid.any(axis=1))
        qi, qj = query[row], neighbors[row,best[row]]
        spacing = lengths[row,best[row]]
        direction = tangents[row,best[row]]/spacing[:,None]
        si = directional_sigma(basis, scales, qi, direction)
        sj = directional_sigma(basis, scales, qj, direction)
        yield qi, qj, spacing, direction, si, sj


def directional_sigma(basis, scales, ids, direction):
    return np.linalg.norm(np.einsum('ni,nij->nj',direction,basis[ids])*scales[ids],axis=1)


def compensate_surface_spacing(trace, retained, focal, params):
    """Expand near reliable tangents using retained pairs; preserve normals.

    The target is d <= 2*(sigma_i+sigma_j), with a bounded uniform multiplier
    on each query's two tangent axes. Limits may prevent reaching the target.
    Old map/fallback Gaussians are excluded, so this is a coverage experiment,
    not evidence that a rendered hole exists.
    """
    started = perf_counter()
    retained = np.asarray(retained, dtype=np.int64)
    reliable = retained[trace.reasons[retained] == 'accepted']
    near = reliable[np.linalg.norm(trace.points[reliable],axis=1) <= params.geometry_init_spacing_max_range]
    stats = dict(enabled=True, scope='retained_new_batch_reliable_planes', queried=len(near),
                 matched=0, changed=0, capped=0, two_sigma_gap_before=0, two_sigma_gap_after=0,
                 factor_sum=0., factor_max=1., time_ms=0.)
    # All factors use original scales, independent of iteration/chunk order.
    before = trace.scales.copy()
    pairs = []
    rms = trace.values.get('plane_rms_m', np.full(len(trace.points), np.nan))
    for qi,qj,spacing,direction,si,sj in reliable_plane_pairs(
            trace.points,trace.basis,before,rms,reliable,near,params.geometry_init_radius,
            params.geometry_init_chunk_size):
        gap = spacing/(si+sj)
        requested = np.maximum(1., gap/2.)
        upper = np.minimum(params.geometry_init_max_scale,
                           params.geometry_init_max_projected_sigma*trace.points[qi,2]/focal)
        # Cap tangents rather than thickening the normal to satisfy axis ratio.
        upper = np.minimum(upper, before[qi,2]*params.geometry_init_max_axis_ratio)
        bound = np.minimum(params.geometry_init_spacing_max_factor,
                           upper/before[qi,:2].max(axis=1))
        factor = np.maximum(1.,np.minimum(requested,bound))
        trace.scales[qi,:2] = before[qi,:2]*factor[:,None]
        changed = factor > 1.+1e-8
        stats['matched'] += len(qi)
        stats['changed'] += int(changed.sum())
        stats['capped'] += int(np.count_nonzero(factor < requested-1e-8))
        stats['two_sigma_gap_before'] += int(np.count_nonzero(gap > 2.))
        stats['factor_sum'] += float(factor.sum())
        stats['factor_max'] = max(stats['factor_max'],float(factor.max()) if len(factor) else 1.)
        trace.record(qi, spacing_scale_factor=factor, spacing_gap_before=gap)
        pairs.append((qi,qj,spacing,direction))
    # Recompute using BOTH partners' final scales, after all chunks finish.
    for qi,qj,spacing,direction in pairs:
        si = directional_sigma(trace.basis,trace.scales,qi,direction)
        sj = directional_sigma(trace.basis,trace.scales,qj,direction)
        gap = spacing/(si+sj)
        trace.record(qi, spacing_gap_after=gap)
        stats['two_sigma_gap_after'] += int(np.count_nonzero(gap > 2.+1e-8))
    stats['factor_mean'] = stats['factor_sum']/max(stats['matched'],1)
    stats['time_ms'] = (perf_counter()-started)*1000
    trace.spacing_compensation = stats
    return stats
