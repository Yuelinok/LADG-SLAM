"""Fresh, streamed hole-seed occupancy across resident and CPU map storage.

Only candidate cells are sorted. Map rows are scanned in bounded blocks, with
CPU bounding-box filtering before transfer. No point index/position cache is
retained across optimizer steps, paging, pruning or world-pose corrections.
"""
import math

import torch


BLOCK_SIZE=65536


def _hash(voxels):
    return voxels[:,0]*73856093 ^ voxels[:,1]*19349663 ^ voxels[:,2]*83492791


def _valid_points(value,name):
    if not torch.is_tensor(value)or value.ndim!=2 or value.shape[1]!=3:
        raise RuntimeError('Unsupported '+name+' Gaussian XYZ storage')
    return value.detach()


def _map_sources(model,stats,low,high):
    resident=_valid_points(model.get_xyz,'resident')
    cache=getattr(model,'_chunk_cache',None)
    cold={}if cache is None else getattr(cache,'cold',{})
    if not isinstance(cold,dict):raise RuntimeError('Unsupported cold Gaussian storage')
    stats['cold_chunks_available']=len(cold)
    yield 'resident',resident
    # These bounds are owned/rebuilt by GaussianChunkCache._store_cold;
    # loop/recovery code also rebuilds them before publishing a new version.
    from main.mapping.gaussian_chunk_cache import GaussianChunkCache
    owned_bounds=bool(isinstance(cache,GaussianChunkCache)and cache.model is model)
    for key,payload in cold.items():
        if not isinstance(payload,dict)or '_xyz'not in payload:
            raise RuntimeError('Unsupported cold Gaussian payload')
        xyz=_valid_points(payload['_xyz'],'cold')
        try:unmodified=xyz._version==0
        except RuntimeError:unmodified=False  # Inference tensors have no version counter.
        bound=getattr(cache,'cold_bounds',{}).get(key)if owned_bounds and unmodified else None
        if bound is not None:
            lo=torch.as_tensor(bound[0],dtype=torch.float64).reshape(-1)
            hi=torch.as_tensor(bound[1],dtype=torch.float64).reshape(-1)
            if lo.shape==(3,)and hi.shape==(3,)and torch.isfinite(lo).all()and torch.isfinite(hi).all():
                if bool(((hi<low)|(lo>high)).any()):
                    stats['cold_chunks_bbox_skipped']+=1
                    continue
        stats['cold_chunks_examined']+=1
        yield 'cold',xyz
    archive=getattr(model,'cpu_archive',None)
    if archive is not None:
        if not isinstance(archive,dict):raise RuntimeError('Unsupported CPU Gaussian archive')
        xyz=archive.get('xyz')
        if xyz is not None:yield 'archive',_valid_points(xyz,'archive')


@torch.no_grad()
def exclude_occupied(points,model,voxel_size):
    """Return a mask rejecting exact occupied XYZ cells in all map storage.

    This is voxel occupancy, not a Euclidean-radius or surface-distance test.
    The caller independently thins candidate cells and applies the insert cap.
    """
    size=float(voxel_size)
    if not math.isfinite(size)or size<=0:raise ValueError('hole voxel size must be finite and positive')
    points=_valid_points(points,'candidate')
    if not torch.isfinite(points).all():raise ValueError('hole candidates must be finite')
    stats=dict(scope='resident+cold+archive',voxel_size_m=size,
        resident_rows_scanned=0,cold_rows_scanned=0,archive_rows_scanned=0,
        rows_in_candidate_bbox=0,cpu_rows_transferred=0,cold_chunks_available=0,
        cold_chunks_examined=0,cold_chunks_bbox_skipped=0,query_complete=True)
    count=len(points)
    if not count:return torch.ones(0,dtype=torch.bool,device=points.device),stats
    cells=torch.floor(points/size).to(torch.int64)
    unique,inverse=torch.unique(cells,dim=0,return_inverse=True)
    keys,order=torch.sort(_hash(unique));sorted_cells=unique[order]
    _,hash_counts=torch.unique_consecutive(keys,return_counts=True)
    collisions=int(hash_counts.max().item())
    occupied=torch.zeros(len(unique),dtype=torch.bool,device=points.device)
    # Expanding the point bbox by a full cell conservatively includes every
    # same-cell center, including negative coordinates and boundary roundoff.
    low=(points.amin(dim=0)-size).to(device='cpu',dtype=torch.float64)
    high=(points.amax(dim=0)+size).to(device='cpu',dtype=torch.float64)
    for source,storage in _map_sources(model,stats,low,high):
        lo=low.to(device=storage.device,dtype=storage.dtype)
        hi=high.to(device=storage.device,dtype=storage.dtype)
        for start in range(0,len(storage),BLOCK_SIZE):
            block=storage[start:start+BLOCK_SIZE]
            stats[source+'_rows_scanned']+=len(block)
            near=torch.isfinite(block).all(dim=1)&((block>=lo)&(block<=hi)).all(dim=1)
            block=block[near]
            stats['rows_in_candidate_bbox']+=len(block)
            if not len(block):continue
            if block.device!=points.device and block.device.type=='cpu':stats['cpu_rows_transferred']+=len(block)
            block=block.to(device=points.device,dtype=points.dtype)
            existing_cells=torch.floor(block/size).to(torch.int64)
            hashes=_hash(existing_cells);positions=torch.searchsorted(keys,hashes)
            bounded=positions<len(keys)
            positions,hashes,existing_cells=positions[bounded],hashes[bounded],existing_cells[bounded]
            exact_hash=keys[positions]==hashes
            positions,hashes,existing_cells=positions[exact_hash],hashes[exact_hash],existing_cells[exact_hash]
            for offset in range(collisions):
                index=positions+offset;bounded=index<len(keys);index=index[bounded]
                match=(keys[index]==hashes[bounded])&(sorted_cells[index]==existing_cells[bounded]).all(dim=1)
                occupied[index[match]]=True
        # No need to inspect distant/cold payloads once all candidate cells are
        # known occupied; the result is already exact for the complete map.
        if bool(occupied.all()):break
    original=torch.zeros_like(occupied);original[order]=occupied
    return ~original[inverse],stats
