"""Order-preserving partition of already computed ground ring/sector IDs.

Only ownership grouping changes. Point geometry, ring boundaries, plane fitting
and all thresholds remain with the caller. No random generator is accessed.
"""
from numbers import Integral

import numpy as np


OPTION = "use_lio_batched_ground_partition"
_INT64_MAX = 2**63 - 1


def _legacy_positions(ring_ids, sector_ids, num_rings, num_sectors):
    """Original ring-major / sector-major boolean selectors, without fitting."""
    positions = np.arange(len(ring_ids), dtype=np.intp)
    for ring_id in range(num_rings):
        in_ring = ring_ids == ring_id
        if not np.any(in_ring):
            continue
        ring_positions = positions[in_ring]
        ring_sectors = sector_ids[in_ring]
        for sector_id in range(num_sectors):
            in_sector = ring_sectors == sector_id
            if not np.any(in_sector):
                continue
            yield ring_positions[in_sector]


def patch_positions(ring_ids, sector_ids, num_rings, num_sectors, *, enabled=False):
    """Yield nonempty bin positions in exactly the original visitation order.

    Inputs are the caller's computed NumPy ID arrays. The returned indices
    refer to their original positions; neither the arrays nor the cloud are
    reordered. Stable sorting retains the old boolean-index order inside bins.
    Unsupported inputs use legacy selectors, including their ordinary indexing
    errors. Negative or out-of-domain IDs retain the old ignore behavior.
    Memory is O(number of points), never proportional to rings * sectors.
    """
    if not enabled:
        yield from _legacy_positions(ring_ids, sector_ids, num_rings, num_sectors)
        return
    compatible = (
        type(ring_ids) is np.ndarray and type(sector_ids) is np.ndarray
        and ring_ids.ndim == sector_ids.ndim == 1
        and ring_ids.shape == sector_ids.shape
        and ring_ids.dtype.kind in "iu" and sector_ids.dtype.kind in "iu"
        and isinstance(num_rings, Integral) and not isinstance(num_rings, (bool, np.bool_))
        and isinstance(num_sectors, Integral) and not isinstance(num_sectors, (bool, np.bool_))
    )
    if not compatible:
        yield from _legacy_positions(ring_ids, sector_ids, num_rings, num_sectors)
        return
    rings, sectors = int(num_rings), int(num_sectors)
    # Python integer arithmetic prevents overflow before the guard. Positive
    # dimensions and representable composite bins make int64 multiplication safe.
    if (rings <= 0 or sectors <= 0 or rings > _INT64_MAX or sectors > _INT64_MAX
            or rings * sectors - 1 > _INT64_MAX):
        yield from _legacy_positions(ring_ids, sector_ids, num_rings, num_sectors)
        return
    if not len(ring_ids):
        return
    if (np.any(ring_ids < 0) or np.any(ring_ids >= rings)
            or np.any(sector_ids < 0) or np.any(sector_ids >= sectors)):
        yield from _legacy_positions(ring_ids, sector_ids, num_rings, num_sectors)
        return

    bins = ring_ids.astype(np.int64, copy=False) * sectors + sector_ids.astype(np.int64, copy=False)
    order = np.argsort(bins, kind="stable")
    sorted_bins = bins[order]
    breaks = np.flatnonzero(sorted_bins[1:] != sorted_bins[:-1]) + 1
    start = 0
    for stop in breaks:
        yield order[start:stop]
        start = int(stop)
    yield order[start:]
