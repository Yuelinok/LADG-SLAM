"""Causal two-view depth and surface frames for monocular Gaussian seeds."""

from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from main.mapping.optical_flow import triangulate_and_filter_correspondences


TRACKED_SEED_REFERENCE_GAPS = (2, 3, 1, 4)


def seed_observation(view, rgb, excluded):
    """Keep only the immutable state used by the next keyframe's two-view fit."""
    pose = {name: getattr(view, name).detach().cpu().numpy().copy() for name in ('R', 'T')}
    intrinsics = {name: float(getattr(view, name)) for name in ('fx', 'fy', 'cx', 'cy')}
    return SimpleNamespace(uid=int(view.uid), epoch=int(getattr(view, 'loop_pose_version', 0)),
                           gray=cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY),
                           excluded=np.asarray(excluded, dtype=bool), **pose, **intrinsics)


def tracked_seed_reference(cameras, sky_masks, uid, epoch, config):
    """Package an admitted, same-epoch left-camera observation for the mapper."""
    from main.dynamic.dynamic_masks import reconstruction_dynamic_mask
    from main.lio.lio_mapping_guard import decision
    from main.depth.monocular_static_depth import _camera_rgb, _image_field

    for gap in TRACKED_SEED_REFERENCE_GAPS:
        reference_uid = uid - gap
        view = cameras.get(reference_uid)
        sky = sky_masks.get(reference_uid)
        if (view is None or sky is None or getattr(view, "original_image", None) is None
                or getattr(view, "R", None) is None or getattr(view, "T", None) is None
                or int(getattr(view, "loop_pose_version", 0)) != epoch
                or not decision(config, view)["allowed"]):
            continue
        shape = (int(view.image_height), int(view.image_width))
        excluded = _image_field(sky, shape, "Reference sky mask").astype(bool, copy=True)
        dynamic = reconstruction_dynamic_mask(view, config)
        if dynamic is not None:
            excluded |= dynamic
        return seed_observation(view, _camera_rgb(view, shape), excluded)
    return None


def _sample(image, pixels, *, nearest=False, border=0):
    shape = pixels.astype(np.float32, copy=False).reshape(-1, 1, 2)
    mode = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.remap(image, shape, None, mode, borderMode=cv2.BORDER_CONSTANT,
                     borderValue=border).reshape((len(pixels),) + image.shape[2:])


def seed_flow(previous, current):
    if (previous is None or previous.epoch != current.epoch or current.uid <= previous.uid
            or current.uid - previous.uid > 12):
        return None
    height, width = current.gray.shape
    if previous.gray.shape != (height, width):
        return None
    side = (max(16, width // 2), max(16, height // 2))
    gray_now = cv2.resize(current.gray, side, interpolation=cv2.INTER_AREA)
    gray_old = cv2.resize(previous.gray, side, interpolation=cv2.INTER_AREA)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(gray_now, gray_old, None)
    reverse = dis.calc(gray_old, gray_now, None)
    return flow, reverse, np.array([side[0] / width, side[1] / height], dtype=np.float32)


def refine_seed_depth(previous, current, rows, cols, prior, *, flow_cache=None):
    """Use a neighboring observation where flow and two-view geometry agree."""
    if not len(rows):
        return prior, np.zeros(0, dtype=bool)
    data = flow_cache if flow_cache is not None else seed_flow(previous, current)
    if data is None:
        return prior, np.zeros(len(rows), dtype=bool)
    flow, reverse, scale = data
    height, width = current.gray.shape
    pixels = np.column_stack((cols, rows)).astype(np.float32)
    sample_xy = (pixels + .5) * scale - .5
    delta = _sample(flow, sample_xy)
    old_xy = sample_xy + delta
    old_pixels = (old_xy + .5) / scale - .5
    fb = np.linalg.norm((delta + _sample(reverse, old_xy)) / scale, axis=1)
    accepted = (
        (old_pixels[:, 0] >= 1) & (old_pixels[:, 0] < width - 2)
        & (old_pixels[:, 1] >= 1) & (old_pixels[:, 1] < height - 2)
        & (fb < 1.25)
        & (_sample(previous.excluded.astype(np.uint8), old_pixels,
                   nearest=True, border=1) == 0)
    )
    appearance_error = np.abs(
        _sample(previous.gray, old_pixels).astype(np.float32)
        - current.gray[rows, cols].astype(np.float32))
    accepted &= appearance_error < 28
    index = np.flatnonzero(accepted)
    if not index.size:
        return prior, accepted
    _, measured, good, _ = triangulate_and_filter_correspondences(
        old_pixels[index], pixels[index], previous, current, .5, 80., .45, 1.25)
    ratio = measured / prior[index]
    good &= (ratio >= .50) & (ratio <= 2.)
    index = index[good]
    accepted[:] = False
    accepted[index] = True
    output = prior.copy()
    output[index] = 1. / (.20 / prior[index] + .80 / measured[good])
    return output, accepted


def seed_surface_rotation(view, depth, rows, cols, z, c2w, base_scales,
                          *, preserve_image_footprint=False):
    """Estimate local ray-surface tangent axes, with isotropic fallback."""
    n=len(rows)
    scales=np.repeat(base_scales.reshape(n,1),3,axis=1)
    rotations=np.zeros((n,4),dtype=np.float32)
    rotations[:,0]=1
    height,width=depth.shape
    valid=(rows>=1)&(rows<height-1)&(cols>=1)&(cols<width-1)
    index=np.flatnonzero(valid)
    if not index.size:
        return scales,rotations,valid
    r,c=rows[index],cols[index]
    values=np.column_stack((depth[r,c-1],depth[r,c+1],depth[r-1,c],depth[r+1,c]))
    base=depth[r,c]
    sane=np.isfinite(values).all(1)&(values>0).all(1)
    sane&=(np.max(np.abs(values-base[:,None]),axis=1)<=np.maximum(.2,.035*base))
    sane&=(z[index]>=.75*base)&(z[index]<=1.33*base)
    index=index[sane]
    if not index.size:
        valid[:]=False
        return scales,rotations,valid
    r,c=rows[index],cols[index]
    def unproject(row,col):
        value=depth[row,col]
        return np.column_stack(((col-view.cx)*value/view.fx,(row-view.cy)*value/view.fy,value))
    tx=unproject(r,c+1)-unproject(r,c-1)
    ty=unproject(r+1,c)-unproject(r-1,c)
    normal=np.cross(tx,ty)
    normal_length=np.linalg.norm(normal,axis=1)
    txlength=np.linalg.norm(tx,axis=1)
    sane=(normal_length>1e-9)&(txlength>1e-6)
    index=index[sane]
    valid[:]=False
    valid[index]=True
    if not index.size:
        return scales,rotations,valid
    a=tx[sane]/txlength[sane,None]
    nvec=normal[sane]/normal_length[sane,None]
    if preserve_image_footprint:
        # The differential of unprojection maps a pixel footprint onto the
        # surface tangent. Its singular values give the two tangent scales.
        jacobian = .5 * np.stack((tx[sane], ty[sane]), axis=2)
        gram = jacobian.transpose(0, 2, 1) @ jacobian
        eigenvalues, axes = np.linalg.eigh(gram)
        principal = (jacobian @ axes[:, :, 1:2]).squeeze(-1)
        principal_norm = np.linalg.norm(principal, axis=1)
        a = principal / np.maximum(principal_norm[:, None], 1e-10)
        world_per_pixel = depth[rows[index], cols[index]] / (.5 * (view.fx + view.fy))
        ratios = np.sqrt(np.maximum(eigenvalues[:, ::-1], 0.)) / world_per_pixel[:, None]
        scales[index, :2] *= np.clip(ratios, .7, 2.)
    b=np.cross(nvec,a)
    bases=np.stack((a,b,nvec),axis=2)
    quaternion=Rotation.from_matrix(c2w[None] @ bases).as_quat()[:,[3,0,1,2]]
    rotations[index]=quaternion
    scales[index,2]*=.30
    return scales,rotations,valid
