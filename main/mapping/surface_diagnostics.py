"""Surface state and aggregate diagnostics; temporary O(N) arrays.

Recording/reporting consumes no RNG and never changes initialized geometry.
The optional spacing algorithm explicitly updates this state before reporting.
Only summaries are serialized; retained indices use geometry's input index space.
"""
from collections import Counter
from time import perf_counter

import numpy as np
from main.mapping.surface_spacing import reliable_plane_pairs


DISTANCE_EDGES = (0., 10., 20., 40., 80., np.inf)


def distribution(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(n=0, mean=None, p10=None, p50=None, p90=None)
    p10, p50, p90 = np.quantile(values, [.1, .5, .9])
    return dict(n=len(values), mean=float(values.mean()),
                p10=float(p10), p50=float(p50), p90=float(p90))


class SurfaceDiagnostics:
    def __init__(self, points):
        self.points = np.asarray(points, dtype=np.float64)
        self.reasons = np.full(len(points), 'unclassified', dtype='<U32')
        self.values = {}
        self.basis = np.zeros((len(points), 3, 3), dtype=np.float64)
        self.scales = np.zeros((len(points), 3), dtype=np.float64)
        valid = np.isfinite(self.points).all(axis=1) & (self.points[:, 2] > 0)
        self.bins = np.full(len(points), -1, dtype=np.int8)
        self.bins[valid] = np.searchsorted(
            DISTANCE_EDGES[1:], np.linalg.norm(self.points[valid], axis=1), side='right')
        self.observation_host_ms = 0.
        self.retry_outcomes = np.full(len(points), 'not_attempted', dtype='<U32')

    def merge_retry(self, ids, other, accepted):
        """Keep original failure evidence and replace only recovered geometry."""
        started = perf_counter()
        self.retry_outcomes[ids] = other.reasons
        for name, values in other.values.items():
            original = self.values.get(name, np.full(len(self.points), np.nan))
            if name in ('linearity_ratio', 'planarity_ratio'):
                self.record(ids, **{'initial_'+name: original[ids]})
            if name in ('neighbor_count', 'neighbor_radius_m', 'linearity_ratio',
                        'planarity_ratio', 'plane_rms_m', 'center_plane_residual_m'):
                self.record(ids, **{'retry_'+name: values})
            self.record(ids[accepted], **{name: values[accepted]})
        recovered = ids[accepted]
        self.accepted(recovered, other.basis[accepted], other.scales[accepted])
        self.observation_host_ms += other.observation_host_ms+(perf_counter()-started)*1000

    def reject(self, ids, reason):
        self.reasons[ids] = reason

    def record(self, ids, **metrics):
        for name, values in metrics.items():
            if name not in self.values:
                self.values[name] = np.full(len(self.points), np.nan)
            self.values[name][ids] = values

    def neighbors(self, ids, distances, present, patches, depth_tolerance):
        started = perf_counter()
        depth_offset = np.abs(patches[:, :, 2] - self.points[ids, None, 2])
        radius = np.max(np.where(present, distances, 0.), axis=1)
        jump = np.max(np.where(present, depth_offset, 0.), axis=1)
        self.record(ids, neighbor_count=present.sum(axis=1),
                    positive_neighbor_count=(present & (distances > 1e-8)).sum(axis=1),
                    neighbor_radius_m=radius, max_depth_offset_m=jump,
                    depth_jump_over_tolerance=np.divide(jump, depth_tolerance,
                        out=np.full_like(jump, np.nan), where=depth_tolerance > 0))
        self.observation_host_ms += (perf_counter()-started)*1000

    def pca(self, ids, eigenvalues, eigenvectors, mean, eligible):
        started = perf_counter()
        ids, ev = ids[eligible], eigenvalues[eligible]
        self.record(ids, linearity_ratio=ev[:, 1]/ev[:, 2],
                    planarity_ratio=np.maximum(ev[:, 0], 0)/ev[:, 1],
                    plane_rms_m=np.sqrt(np.maximum(ev[:, 0], 0)),
                    center_plane_residual_m=np.abs(np.einsum('ni,ni->n',
                        self.points[ids]-mean[eligible], eigenvectors[eligible, :, 0])))
        self.observation_host_ms += (perf_counter()-started)*1000

    def accepted(self, ids, basis, scales):
        self.reasons[ids] = 'accepted'
        self.basis[ids] = basis
        self.scales[ids] = scales

    def _counts(self, ids, linearity, planarity):
        reasons = dict(sorted(Counter(self.reasons[ids].tolist()).items()))
        lin = self.values.get('linearity_ratio', np.full(len(self.points), np.nan))[ids]
        pla = self.values.get('planarity_ratio', np.full(len(self.points), np.nan))[ids]
        valid = np.isfinite(lin) & np.isfinite(pla)
        return dict(points=len(ids), first_outcome=reasons, pca_evaluated=int(valid.sum()),
                    independent_failures=dict(
                        linear=int(np.count_nonzero(valid & (lin < linearity))),
                        nonplanar=int(np.count_nonzero(valid & (pla > planarity))),
                        both=int(np.count_nonzero(valid & (lin < linearity) & (pla > planarity)))))

    def _distance_bins(self, ids, linearity, planarity, detailed):
        result = []
        for b in [-1, *range(len(DISTANCE_EDGES)-1)]:
            group = ids[self.bins[ids] == b]
            if not len(group):
                continue
            row = dict(range_m=None if b < 0 else [DISTANCE_EDGES[b],
                       None if np.isinf(DISTANCE_EDGES[b+1]) else DISTANCE_EDGES[b+1]],
                       **self._counts(group, linearity, planarity))
            if detailed:
                row['metrics'] = {k: distribution(v[group]) for k,v in self.values.items()}
                row['by_outcome'] = {}
                for reason in ('accepted', 'linear', 'nonplanar'):
                    subset = group[self.reasons[group] == reason]
                    if len(subset):
                        row['by_outcome'][reason] = {k: distribution(v[subset])
                                                    for k,v in self.values.items()}
            result.append(row)
        return result

    def spacing(self, retained, max_samples, radius):
        ids = retained[self.reasons[retained] == 'accepted']
        # Stratify deterministically by distance, without consuming training RNG.
        groups = [ids[self.bins[ids] == b] for b in range(len(DISTANCE_EDGES)-1)]
        samples = []
        nonempty = [g for g in groups if len(g)]
        if nonempty:
            budgets = [max_samples//len(nonempty)+(i < max_samples % len(nonempty))
                       for i in range(len(nonempty))]
            for group,budget in zip(nonempty,budgets):
                if budget:
                    samples.extend(group[np.linspace(0,len(group)-1,min(len(group),budget),dtype=int)])
        queries = np.asarray(samples, dtype=np.int64)
        record = dict(scope='new_batch_retained_reliable_planes_only',
                      distance='camera_euclidean_m', reliable_points=len(ids),
                      sampled_queries=len(queries), matched_queries=0,
                      unmatched_queries=len(queries), max_queries=max_samples,
                      search_radius_m=radius, neighbor_limit=32,
                      normal_angle_max_deg=15., plane_tolerance='max(0.01m,3*plane_rms)',
                      excludes_existing_map=True, is_rendered_coverage=False, distance_bins=[])
        if len(ids) < 2 or not len(queries):
            for b in range(len(DISTANCE_EDGES)-1):
                count = int(np.count_nonzero(self.bins[queries] == b))
                if count:
                    record['distance_bins'].append(dict(
                        range_m=[DISTANCE_EDGES[b], None if np.isinf(DISTANCE_EDGES[b+1]) else DISTANCE_EDGES[b+1]],
                        sampled_queries=count, matched_queries=0, one_sigma_gap_pairs=0,
                        two_sigma_gap_pairs=0, metrics={}))
            return record
        qi, qj, spacing, direction, si, sj = next(reliable_plane_pairs(
            self.points, self.basis, self.scales, self.values['plane_rms_m'],
            ids, queries, radius, chunk_size=max(1,len(queries))))
        gap = spacing / (si+sj)
        metrics = dict(nn_tangent_spacing_m=spacing, sigma_direction_m=si,
                       spacing_over_support_proxy=spacing/self.values['support_spacing_proxy_m'][qi],
                       one_sigma_gap_ratio=gap)
        record.update(matched_queries=len(qi), unmatched_queries=len(queries)-len(qi))
        for b in range(len(DISTANCE_EDGES)-1):
            sampled_count = int(np.count_nonzero(self.bins[queries] == b))
            if not sampled_count:
                continue
            mask = self.bins[qi] == b
            record['distance_bins'].append(dict(
                range_m=[DISTANCE_EDGES[b],None if np.isinf(DISTANCE_EDGES[b+1]) else DISTANCE_EDGES[b+1]],
                sampled_queries=sampled_count, matched_queries=int(mask.sum()),
                one_sigma_gap_pairs=int(np.count_nonzero(gap[mask]>1)),
                two_sigma_gap_pairs=int(np.count_nonzero(gap[mask]>2)),
                metrics={k:distribution(v[mask]) for k,v in metrics.items()}))
        return record

    def report(self, retained, params):
        started = perf_counter()
        retained = np.asarray(retained, dtype=np.int64)
        lin, pla = params.geometry_init_linearity_ratio, params.geometry_init_planarity_ratio
        result = dict(schema_version=1, distance='camera_euclidean_m',
                      thresholds=dict(linearity_min=lin,planarity_max=pla,
                                      neighbors=params.geometry_init_neighbors,
                                      min_neighbors=params.geometry_init_min_neighbors,
                                      radius_m=params.geometry_init_radius,
                                      linear_retry=params.geometry_init_linear_retry,
                                      retry_neighbors=params.geometry_init_retry_neighbors),
                      candidates=len(self.points), retained=len(retained),
                      candidate_distance_bins=self._distance_bins(np.arange(len(self.points)),lin,pla,False),
                      retained_distance_bins=self._distance_bins(retained,lin,pla,True),
                      spacing=self.spacing(retained,params.geometry_diagnostic_max_spacing_queries,
                                           params.geometry_init_radius))
        result['linear_retry_distance_bins'] = []
        for b in range(len(DISTANCE_EDGES)-1):
            ids = retained[(self.bins[retained] == b) &
                           (self.retry_outcomes[retained] != 'not_attempted')]
            if len(ids):
                result['linear_retry_distance_bins'].append(dict(
                    range_m=[DISTANCE_EDGES[b], None if np.isinf(DISTANCE_EDGES[b+1]) else DISTANCE_EDGES[b+1]],
                    attempted=len(ids), accepted=int(np.count_nonzero(self.retry_outcomes[ids] == 'accepted')),
                    outcomes=dict(Counter(self.retry_outcomes[ids].tolist()))))
        result['spacing_compensation'] = getattr(self, 'spacing_compensation', {'enabled': False})
        result['summary_host_ms'] = (perf_counter()-started)*1000
        result['observation_host_ms'] = self.observation_host_ms
        return result
