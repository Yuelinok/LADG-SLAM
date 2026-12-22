"""Opt-in bounded SH allocation and map-local appearance warmup."""
from math import isfinite
from numbers import Integral, Real
import weakref


def _enabled(value):
    if isinstance(value, str):
        return value.strip().lower() in {'true', '1', 'yes', 'on'}
    return bool(value)


def settings(config):
    training = (config or {}).get('Training', {})
    if not (_enabled(training.get('spherical_harmonics', False))
            and _enabled(training.get('use_gaussian_sh_schedule', False))):
        return None
    maximum = training.get('gaussian_sh_max_degree')
    if maximum is None:
        return None  # No explicit override preserves the existing model.
    if isinstance(maximum, bool) or not isinstance(maximum, Integral) or maximum not in (1, 2):
        raise ValueError('Training.gaussian_sh_max_degree must be 1 or 2')
    warmup = training.get('gaussian_sh_warmup_rounds', 3)
    if isinstance(warmup, bool) or not isinstance(warmup, Integral) or warmup < 1:
        raise ValueError('Training.gaussian_sh_warmup_rounds must be a positive integer')
    scale = training.get('gaussian_sh_rest_lr_scale', 1.)
    if isinstance(scale, bool) or not isinstance(scale, Real) or not isfinite(scale) or scale <= 0:
        raise ValueError('Training.gaussian_sh_rest_lr_scale must be finite and positive')
    return dict(maximum=int(maximum), warmup=int(warmup), rest_lr_scale=float(scale))


def maximum_degree(config, legacy_degree):
    options = settings(config)
    return legacy_degree if options is None else options['maximum']


def rest_lr_scale(config):
    options = settings(config)
    return 1. if options is None else options['rest_lr_scale']


def reset_schedule(mapper, model):
    if settings(getattr(mapper, 'config', None)) is None:
        return
    mapper._gaussian_sh_rounds = 0
    mapper._gaussian_sh_model_ref = None if model is None else weakref.ref(model)
    mapper._gaussian_sh_round_pending = False
    if model is not None:
        model.active_sh_degree = 0


def prepare_round(mapper, model, *, initialization=False, online=True, steps=0):
    """Set degree BEFORE dispatch; first N online rounds use SH0.

    Round counters belong to this map/model, never the mapper's optimizer
    iteration. Initialization resets them. Offline refinement and no-op rounds
    do not advance them; rendering/optimizer behavior is otherwise unchanged.
    """
    options = settings(getattr(mapper, 'config', None))
    if options is None:
        return
    if int(model.max_sh_degree) != options['maximum']:
        raise ValueError('SH schedule requires bounded allocation at model construction')
    model_ref = getattr(mapper, '_gaussian_sh_model_ref', None)
    if initialization or model_ref is None or model_ref() is not model:
        reset_schedule(mapper, model)
    mapper._gaussian_sh_round_pending = False
    if initialization or not online or int(steps) <= 0 or len(model._xyz) == 0:
        return
    completed = getattr(mapper, '_gaussian_sh_rounds', 0)
    model.active_sh_degree = min(options['maximum'], completed // options['warmup'])
    mapper._gaussian_sh_round_pending = True


def record_step(mapper, model, stats):
    """Credit a round once, only AFTER an actual finite RGB Adam update."""
    if not getattr(mapper, '_gaussian_sh_round_pending', False):
        return
    model_ref = getattr(mapper, '_gaussian_sh_model_ref', None)
    if model_ref is None or model_ref() is not model:
        return
    if (int(stats.get('valid_rgb', 0)) <= 0
            or not isfinite(float(stats.get('rgb_mse', float('nan'))))):
        return
    mapper._gaussian_sh_rounds = getattr(mapper, '_gaussian_sh_rounds', 0) + 1
    mapper._gaussian_sh_round_pending = False
