"""Rigid anchor corrections for Gaussian rows in every storage tier."""
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def multiply_wxyz(a, b):
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    return torch.cat((aw*bw-(av*bv).sum(-1, keepdim=True),
                      aw*bv+bw*av+torch.cross(av.expand_as(bv), bv, dim=-1)), -1)


def rotate_sh(dc, rest, rotation):
    """Rotate the real SH basis used by this renderer; DC stays invariant."""
    from gaussian_splatting.utils.sh_utils import eval_sh
    count = rest.shape[1]+1
    degree = int(round(np.sqrt(count)-1))
    if count != (degree+1)**2 or degree > 4:
        raise ValueError('Unsupported SH layout for loop correction')
    if degree == 0:
        return rest
    n = max(64, count*4)
    z = 1.-2.*(np.arange(n)+.5)/n
    angle = np.arange(n)*np.pi*(3.-np.sqrt(5.))
    dirs = np.c_[np.sqrt(1.-z*z)*np.cos(angle), np.sqrt(1.-z*z)*np.sin(angle), z]
    def basis(d):
        d = torch.tensor(d, dtype=torch.float64)
        columns = []
        for k in range(count):
            c = torch.zeros((n, 1, count), dtype=torch.float64); c[:, 0, k] = 1.
            columns.append(eval_sh(degree, c, d).numpy().reshape(-1))
        return np.stack(columns, axis=1)
    M = np.linalg.lstsq(basis(dirs), basis(dirs @ rotation), rcond=None)[0]
    coefficients = torch.cat((dc, rest), dim=1)
    return torch.einsum('ij,njc->nic', torch.as_tensor(M, device=rest.device, dtype=rest.dtype), coefficients)[:, 1:]


def correct_rows(payload, corrections, old_poses, *, local_dynamic_appearance=True):
    """Preserve row identity. Unknown owners use nearest historical camera."""
    xyz, quat = payload['_xyz'], payload['_rotation']
    if not len(xyz):
        return dict(points=0, unknown_owners=0)
    owners = payload['unique_kfIDs'].detach().cpu().numpy().astype(np.int64)
    keys = np.array(sorted(corrections), dtype=np.int64)
    known = np.isin(owners, keys)
    unknown = int((~known).sum())
    if unknown:
        centers = np.array([old_poses[int(k)][:3, 3] for k in keys])
        nearest = cKDTree(centers).query(xyz.detach().cpu().numpy()[~known])[1]
        owners = owners.copy(); owners[~known] = keys[nearest]
    for k in np.unique(owners):
        D = corrections[int(k)]
        if np.allclose(D, np.eye(4), atol=1e-10, rtol=0):
            continue
        ids = torch.as_tensor(np.flatnonzero(owners == k), device=xyz.device)
        R = torch.as_tensor(D[:3, :3], dtype=xyz.dtype, device=xyz.device)
        t = torch.as_tensor(D[:3, 3], dtype=xyz.dtype, device=xyz.device)
        xyz[ids] = xyz[ids] @ R.T + t
        q = Rotation.from_matrix(D[:3, :3]).as_quat()[[3, 0, 1, 2]]
        q = torch.as_tensor(q, dtype=quat.dtype, device=quat.device).expand(len(ids), -1)
        # Dynamic rotations are canonical-local. Their object world pose is
        # transported separately, so rotating these quaternions would apply D
        # twice. _xyz remains a world-space snapshot and still moves above.
        dynamic = payload.get('dygs')
        static_ids = ids if dynamic is None else ids[~dynamic[ids.to(dynamic.device)].to(ids.device).bool()]
        if len(static_ids):
            quat[static_ids] = torch.nn.functional.normalize(
                multiply_wxyz(q[:len(static_ids)], quat[static_ids]), dim=-1)
        rest = payload.get('_features_rest')
        appearance_ids = static_ids if local_dynamic_appearance else ids
        if rest is not None and rest.shape[1] and len(appearance_ids):
            # Object-local SH moves with the transported object pose. Rotating
            # its coefficients as world radiance would apply the correction twice.
            rest[appearance_ids] = rotate_sh(payload['_features_dc'][appearance_ids], rest[appearance_ids], D[:3, :3])
        # Optimizer arrays on cold chunks have the same row correspondence.
        for name, value in payload.items():
            reset = (name.startswith(('optim/xyz/', 'optim/rotation/', 'optim/f_rest/'))
                     or name in ('xyz_gradient_accum', 'denom', 'max_radii2D'))
            if reset and torch.is_tensor(value) and value.ndim and len(value) == len(xyz):
                value[ids.to(value.device)] = 0
    return dict(points=len(xyz), unknown_owners=unknown)


def validate_map(model):
    """Fail before graph/map mutation if a storage schema cannot be corrected."""
    groups = [dict(_xyz=model._xyz, _rotation=model._rotation,
                   unique_kfIDs=model.unique_kfIDs)]
    cache = getattr(model, '_chunk_cache', None)
    if cache:
        groups.extend(cache.cold.values())
    archive = getattr(model, 'cpu_archive', None)
    if archive and len(archive.get('xyz', ())):
        groups.append(dict(_xyz=archive['xyz'], _rotation=archive['rotation'], unique_kfIDs=archive['unique_kfIDs']))
    for p in groups:
        if len(p['_xyz']) != len(p['unique_kfIDs']) or len(p['_rotation']) != len(p['_xyz']):
            raise ValueError('Loop correction requires aligned xyz/rotation/owner rows')
        if not torch.isfinite(p['_xyz']).all() or not torch.isfinite(p['_rotation']).all():
            raise ValueError('Nonfinite Gaussian geometry before loop correction')
        if torch.any(torch.linalg.norm(p['_rotation'], dim=-1) < 1e-8):
            raise ValueError('Zero quaternion before loop correction')
    degree = int(getattr(model, 'max_sh_degree', 0))
    if degree > 4:
        raise ValueError('Loop correction supports renderer SH degrees 0 through 4')


@torch.no_grad()
def correct_map(model, corrections, old_poses):
    validate_map(model)
    if model._xyz.is_cuda:
        torch.cuda.synchronize(model._xyz.device)
    cache = getattr(model, '_chunk_cache', None)
    if cache:
        for key in list(cache.pending):
            cache._discard_pending(key)
    attrs = ('_xyz', '_rotation', '_features_dc', '_features_rest', 'unique_kfIDs', 'dygs',
             'xyz_gradient_accum', 'denom', 'max_radii2D')
    payload = {name: getattr(model, name) for name in attrs if hasattr(model, name)}
    local_appearance = (getattr(model, 'config', None) or {}).get('Training', {}).get('dynamic_local_appearance', True)
    stats = correct_rows(payload, corrections, old_poses, local_dynamic_appearance=local_appearance)
    stats['active_points'] = stats['points']; stats['cold_points'] = stats['archive_points'] = 0
    for name in ('optimizer', 'xyz_optimizer'):
        optimizer = getattr(model, name, None)
        if optimizer is None:
            continue
        for group in optimizer.param_groups:
            if group.get('name') not in ('xyz', 'rotation', 'f_rest'):
                continue
            p = group['params'][0]
            for value in optimizer.state.get(p, {}).values():
                if torch.is_tensor(value) and value.shape == p.shape:
                    value.zero_()
            p.grad = None
        if hasattr(optimizer, 'clear_visibility'):
            optimizer.clear_visibility()
    archive = getattr(model, 'cpu_archive', None)
    if archive and len(archive.get('xyz', ())):
        mapping = dict(_xyz='xyz', _rotation='rotation', _features_dc='features_dc',
                       _features_rest='features_rest', unique_kfIDs='unique_kfIDs')
        archive_payload = {k: archive[v] for k, v in mapping.items()}
        if 'dygs' in archive:
            archive_payload['dygs'] = archive['dygs']
        a = correct_rows(archive_payload, corrections, old_poses, local_dynamic_appearance=local_appearance)
        stats['archive_points'] = a['points']; stats['unknown_owners'] += a['unknown_owners']
    if cache:
        # Cold payloads are re-binned by their NEW coordinates, with all metadata
        # and row optimizer arrays sliced together. No full-map CUDA allocation.
        old_cold = list(cache.cold.values())
        cache.cold = {}; cache.cold_bounds = {}
        for p in old_cold:
            a = correct_rows(p, corrections, old_poses, local_dynamic_appearance=local_appearance)
            stats['cold_points'] += a['points']; stats['unknown_owners'] += a['unknown_owners']
            cells = torch.floor(p['_xyz'] / cache.size).to(torch.int64).numpy()
            dynamic = np.zeros(len(cells), dtype=bool)
            if 'dygs' in p:
                dynamic |= p['dygs'].numpy().astype(bool)
            if 'dynamic_obj_ids' in p:
                dynamic |= p['dynamic_obj_ids'].numpy() >= 0
            from main.mapping.gaussian_chunk_cache import DYNAMIC_KEY
            cells[dynamic] = DYNAMIC_KEY
            for key in np.unique(cells, axis=0):
                ids = torch.from_numpy(np.flatnonzero(np.all(cells == key, axis=1)))
                part = {n: v.index_select(0, ids) for n, v in p.items()}
                key = tuple(key.tolist())
                if key in cache.cold:
                    part = cache._merge_payloads([cache.cold[key], part])
                cache._store_cold(key, part)
        cache.index_dirty = True
        cache.refresh()
    stats['points'] = stats['active_points']+stats['cold_points']+stats['archive_points']
    return stats


def set_camera_pose(camera, T):
    w2c = np.linalg.inv(T)
    R = torch.as_tensor(w2c[:3, :3], device=camera.R.device, dtype=camera.R.dtype)
    t = torch.as_tensor(w2c[:3, 3], device=camera.T.device, dtype=camera.T.dtype)
    camera.update_RT(R, t, source='loop_correction')
    camera.reset_pose_deltas()


def correct_object_poses(camera, D):
    """World object poses change; object-local Gaussian coordinates do not."""
    def transform(pose):
        R, t = pose
        if torch.is_tensor(R):
            rot = torch.as_tensor(D[:3, :3], dtype=R.dtype, device=R.device)
            shift = torch.as_tensor(D[:3, 3], dtype=t.dtype, device=t.device)
            return rot @ R, rot @ t + shift
        return D[:3, :3] @ R, D[:3, :3] @ t + D[:3, 3]
    poses = getattr(camera, 'dynamic_obj_poses', None)
    if poses:
        camera.dynamic_obj_poses = {k: transform(p) for k, p in poses.items()}
    for box in getattr(camera, 'dynamic_boxes3d', ()) or ():
        if 'pose_world' in box:
            box['pose_world'] = transform(box['pose_world'])
    anchor = getattr(camera, '_dynamic_pose_camera_to_world', None)
    if anchor is not None:
        camera._dynamic_pose_camera_to_world = torch.as_tensor(
            D, dtype=anchor.dtype, device=anchor.device) @ anchor
        camera._dynamic_camera_signature = tuple((id(value), getattr(value, '_version', 0))
                                                for value in (camera.R, camera.T))
