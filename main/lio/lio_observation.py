"""Explicit per-frame measurement provenance; never infer it from residuals."""

SOURCES = {'prediction', 'gaussian', 'frame_icp', 'raw', 'stationary'}


def set_source(owner, frame, translation, rotation='gaussian'):
    if translation not in SOURCES:
        raise ValueError('unknown LIO translation source: ' + str(translation))
    owner._lio_observation_provenance = dict(frame=int(frame),
        version=int(getattr(owner, '_loop_pose_version', 0)),
        translation_source=translation, rotation_source=str(rotation))


def provenance(owner, frame, default='gaussian'):
    value = getattr(owner, '_lio_observation_provenance', None)
    if (value and value['frame'] == int(frame)
            and value['version'] == int(getattr(owner, '_loop_pose_version', 0))):
        return value
    return dict(frame=int(frame), version=int(getattr(owner, '_loop_pose_version', 0)),
                translation_source=default, rotation_source='prediction' if default == 'prediction' else 'gaussian')
