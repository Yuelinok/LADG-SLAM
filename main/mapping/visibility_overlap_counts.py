"""Bound scratch allocation while counting large keyframe visibility masks."""
import torch


def overlap_counts(visibility_a, visibility_b, model, training, chunk_size, *, simpson):
    a = visibility_a.reshape(-1)
    b = visibility_b.reshape(-1)
    mono = getattr(model, "_monocular_depth_seed", None)
    dynamic = None
    if training.get("use_dynamic_gaussians", False) and training.get(
            "dynamic_measured_keyframe_overlap", False):
        dynamic = getattr(model, "dygs", None)
    flags = tuple(value.reshape(-1) for value in (mono, dynamic)
                  if value is not None and value.numel() == a.numel())
    intersection, population_a, population_b = a.new_zeros(3, dtype=torch.int64).unbind()
    for offset in range(0, a.numel(), chunk_size):
        subset = slice(offset, offset + chunk_size)
        left, right = a[subset], b[subset]
        for excluded in flags:
            keep = ~excluded[subset].to(device=a.device, dtype=torch.bool)
            left = torch.logical_and(left, keep)
            right = torch.logical_and(right, keep)
        intersection.add_(torch.logical_and(left, right).count_nonzero())
        population_a.add_(left.count_nonzero())
        population_b.add_(right.count_nonzero())
    if simpson:
        denominator = torch.minimum(population_a, population_b)
    else:
        denominator = population_a + population_b - intersection
    return intersection, denominator
