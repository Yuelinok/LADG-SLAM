"""Metadata-only map mutation ledger, separate from residency changes."""
from collections import Counter


def point_counts(model):
    resident = len(model.get_xyz)
    cache = getattr(model, '_chunk_cache', None)
    cold = sum(len(p['_xyz']) for p in cache.cold.values()) if cache is not None else 0
    archive_count = getattr(model, 'cpu_archive_count', None)
    archive = int(archive_count()) if archive_count is not None else 0
    return dict(resident=resident, cold=cold, archive=archive, total=resident+cold+archive)


class MapGrowthDiagnostics:
    def __init__(self, initial_total):
        self.initial_total = self.previous_total = int(initial_total)
        self.interval = {}
        self.cumulative = {}
        self.reports = 0

    def record(self, source, added=0, removed=0):
        if added < 0 or removed < 0:
            raise ValueError('map mutation counts must be nonnegative')
        for groups in (self.interval, self.cumulative):
            row = groups.setdefault(source, Counter())
            row.update(events=1, added=int(added), removed=int(removed), net=int(added-removed))

    def report(self, model):
        counts = point_counts(model)
        delta = counts['total']-self.previous_total
        accounted = sum(v['net'] for v in self.interval.values())
        cumulative_net = sum(v['net'] for v in self.cumulative.values())
        result = dict(schema_version=1, scope='resident_plus_cold_plus_archive',
                      interval=self.reports, initial_total=self.initial_total,
                      previous_total=self.previous_total, points=counts,
                      observed_delta=delta, accounted_delta=accounted,
                      unaccounted_delta=delta-accounted,
                      cumulative_unaccounted_delta=counts['total']-self.initial_total-cumulative_net,
                      sources=self.interval, cumulative_sources={k:dict(v) for k,v in self.cumulative.items()})
        self.interval = {}
        self.previous_total = counts['total']
        self.reports += 1
        return result


def record_map_growth(mapper, model, source, *, added=0, removed=0):
    if not mapper.config.get('Training', {}).get('mapping_diagnostic_enabled', False):
        return
    ledger = getattr(mapper, '_map_growth_diagnostics', None)
    if ledger is None:
        # Called immediately after the mutation. Include all residency tiers.
        ledger = mapper._map_growth_diagnostics = MapGrowthDiagnostics(
            point_counts(model)['total']-added+removed)
    ledger.record(source, added=added, removed=removed)
