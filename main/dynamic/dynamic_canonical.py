"""Bounded, independently trainable centers in each object's local frame.

The CPU local coordinates remain the insertion/measurement anchors.  This
parameter belongs to the ordinary row optimizers, so topology and paging retain
exactly the same ownership rules as opacity and covariance.
"""
import torch


def canonical_limit(model):
    return max(0., float((getattr(model, 'config', None) or {}).get(
        'Training', {}).get('dynamic_canonical_max', 0.)))


def ensure_canonical_parameter(model):
    value = getattr(model, '_dynamic_local_delta', None)
    xyz = model._xyz
    if not torch.is_tensor(value) or value.shape != xyz.shape:
        value = torch.nn.Parameter(torch.zeros_like(xyz), requires_grad=True)
        model._dynamic_local_delta = value
    return value


def canonical_offsets(model, *, rows=None):
    value = getattr(model, '_dynamic_local_delta', None)
    limit = canonical_limit(model)
    if limit <= 0. or not torch.is_tensor(value) or value.shape != model._xyz.shape:
        if rows is not None:
            return model._xyz.new_zeros((rows.numel(), model._xyz.shape[-1]))
        return torch.zeros_like(model._xyz)
    if rows is not None:
        value = value.index_select(0, rows)
    return value / torch.sqrt(1. + value.square().sum(-1, keepdim=True) / limit ** 2)


def cloned_canonical_delta(model, mask, repeat=1, *, jitter=False):
    value = ensure_canonical_parameter(model).detach()[mask].repeat(repeat, 1)
    limit = canonical_limit(model)
    if jitter and limit > 0.:
        cfg = (getattr(model, 'config', None) or {}).get('Training', {})
        radius = min(limit * .25, max(0., float(cfg.get('dynamic_clone_jitter', .005))))
        dynamic = model.dygs.to(mask.device).bool()[mask].repeat(repeat)
        if radius > 0. and bool(dynamic.any()):
            raw = value[dynamic]
            bounded = raw / torch.sqrt(1. + raw.square().sum(-1, keepdim=True) / limit ** 2)
            noise = torch.randn_like(bounded)
            noise = torch.nn.functional.normalize(noise, dim=-1) * radius
            bounded = bounded + noise
            norm = bounded.norm(dim=-1, keepdim=True)
            bounded = bounded * (limit * .999 / norm.clamp_min(1e-12)).clamp_max(1.)
            value[dynamic] = bounded / torch.sqrt(
                (1. - bounded.square().sum(-1, keepdim=True) / limit ** 2).clamp_min(1e-6))
    return value
