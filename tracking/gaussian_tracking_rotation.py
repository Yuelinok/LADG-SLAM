"""A frame-scoped diagnostic: retain the Gaussian-coordinate LIO rotation seed.

Only the tracking solver is constrained. The parameter identity and its original
requires_grad flag are restored before cameras are sent to mapping/BA.
"""
from functools import wraps

import torch

SWITCH = 'use_gaussian_tracking_fixed_rotation'
ANCHOR = '_tracking_fixed_rotation'


def validate_config(config):
    training = config.get('Training', {})
    value = training.get(SWITCH, False)
    if not isinstance(value, bool):
        raise ValueError(SWITCH + ' must be a boolean')
    if value:
        from main.lio.lio_gyro_rotation import validate_config as validate_lio
        validate_lio(config)
        if not training.get('use_lio_gyro_rotation_only', False):
            raise ValueError(SWITCH + ' requires use_lio_gyro_rotation_only=True')


def tracking_rotation_scope(fn):
    @wraps(fn)
    def wrapped(owner, cur_frame_idx, viewpoint):
        view = viewpoint
        if not owner.config['Training'].get(SWITCH, False):
            try:
                return fn(owner, cur_frame_idx, view)
            finally:
                # The guard owns device tensors and a frontend reference. It
                # must never travel with this camera into the mapping process.
                view.__dict__.pop('_tracking_pose_guard', None)
                view.__dict__.pop('_tracking_sync_quality_scale', None)
        original_grad = view.cam_rot_delta.requires_grad
        try:
            result = fn(owner, cur_frame_idx, view)
            anchor = getattr(view, ANCHOR, None)
            if anchor is not None:
                # One audit per frame, after all acceptance/rollback paths.
                valid = torch.stack(((view.R == anchor).all(),
                                     (view.cam_rot_delta == 0).all())).cpu().tolist()
                view._tracking_rotation_diagnostic.update(
                    gaussian_rotation_unchanged=bool(all(valid)))
                if not all(valid):
                    raise RuntimeError('Frozen Gaussian tracking rotation changed')
            return result
        finally:
            view.__dict__.pop('_tracking_pose_guard', None)
            view.__dict__.pop('_tracking_sync_quality_scale', None)
            if hasattr(view, ANCHOR):
                delattr(view, ANCHOR)
                view.cam_rot_delta.grad = None
                view.cam_rot_delta.requires_grad_(original_grad)
    return wrapped


@torch.no_grad()
def begin(owner, view, using_lio):
    active = bool(owner.config['Training'].get(SWITCH, False) and using_lio)
    view._tracking_rotation_diagnostic = dict(
        gaussian_tracking_fixed_rotation=bool(owner.config['Training'].get(SWITCH, False)),
        gaussian_tracking_rotation_frozen=active)
    if active:
        # complete_initialization has already transported the LIO motion into
        # the Gaussian world. Never copy an independent LIO absolute rotation.
        setattr(view, ANCHOR, view.R.detach().clone())
        view.cam_rot_delta.zero_()
        view.cam_rot_delta.grad = None
        view.cam_rot_delta.requires_grad_(False)
    return active


def active(view):
    return getattr(view, ANCHOR, None) is not None


@torch.no_grad()
def restore_pose(view, rotation, translation, rot_delta=None):
    """Validate a checkpoint before committing only T (no SVD on fixed R)."""
    anchor = getattr(view, ANCHOR)
    if rotation.shape != anchor.shape or translation.shape != view.T.shape:
        return False
    checks = [(rotation == anchor).all(), (view.R == anchor).all(),
              torch.isfinite(translation).all()]
    if rot_delta is not None:
        checks.append((rot_delta == 0).all())
    if not all(torch.stack(checks).cpu().tolist()):
        return False
    _commit_translation(view, translation)
    return True


def _commit_translation(view, translation):
    view.T = translation.detach().clone().contiguous()
    view._last_valid_R = view.R.detach().clone()
    view._last_valid_T = view.T.detach().clone()
    view._pose_increment_signature = (id(view.R), view.R._version, id(view.T), view.T._version)


@torch.no_grad()
def update_translation(view, converged_threshold=1e-4, source='unknown'):
    # At theta=0 the renderer's SE(3) increment is exactly T <- T + rho.
    # No rotation solve, post-update rotation replacement, or SVD is involved.
    translation = view.T + view.cam_trans_delta
    valid, converged = torch.stack((
        torch.isfinite(translation).all() & torch.isfinite(view.cam_trans_delta).all()
        & (view.cam_rot_delta == 0).all() & (view.R == getattr(view, ANCHOR)).all(),
        view.cam_trans_delta.norm() < converged_threshold,
    )).cpu().tolist()
    if valid:
        _commit_translation(view, translation)
    else:
        print(f'Camera[{view.uid}]: rejected fixed-rotation update from {source}')
    view.cam_rot_delta.zero_()
    view.cam_trans_delta.zero_()
    return bool(valid and converged)
