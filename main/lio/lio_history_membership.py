"""Exact, bounded membership for integer Gaussian keyframe IDs.

The caller supplies the same Python history IDs as the legacy ``as_tensor``
and ``torch.isin`` path. Only metadata and these Python IDs select the fast
path; no element values are read back, synchronized, sampled, or mutated.
"""
from numbers import Integral

import torch


OPTION = "use_lio_history_membership_lut"
MAX_LUT_SPAN = 65536
_INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1


def history_membership(elements, history_ids):
    """Return exactly ``torch.isin(elements, as_tensor(history_ids, ...))``.

    Casting is performed first and exactly as in the original frontend, even
    for unsupported fast-path inputs. Narrow-dtype overflow/conversion errors
    and floating history-ID casts therefore keep their original behavior.
    Unrecognized histories, tensor shapes/dtypes, large ranges, and absolute
    int64 endpoints retain ``torch.isin``. No range is inferred from a Tensor.
    The table contains at most 65536 booleans and lives on the input device.
    """
    allowed = torch.as_tensor(history_ids, device=elements.device, dtype=elements.dtype)
    if (elements.ndim != 1 or elements.dtype not in _INTEGER_DTYPES
            or elements.layout != torch.strided
            or not isinstance(history_ids, (list, tuple))
            or any(not isinstance(value, Integral) for value in history_ids)):
        return torch.isin(elements, allowed)
    if not history_ids:
        return torch.zeros_like(elements, dtype=torch.bool)

    low, high = min(int(value) for value in history_ids), max(int(value) for value in history_ids)
    limits = torch.iinfo(elements.dtype)
    span = high - low + 1  # Python integers cannot overflow.
    if (low < limits.min or high > limits.max or span > MAX_LUT_SPAN
            or low <= _INT64_MIN or high >= _INT64_MAX):
        return torch.isin(elements, allowed)

    table = torch.zeros(span, dtype=torch.bool, device=elements.device)
    table[allowed.to(dtype=torch.int64) - low] = True
    # Clamp BEFORE converting/subtracting: arbitrary input int64 extremes must
    # not overflow the offset, and negative/out-of-range IDs never index-wrap.
    # Widen BEFORE subtraction: uint8/int8/int16 offsets may exceed their range.
    indices = elements.clamp(min=low, max=high).to(dtype=torch.int64) - low
    return table[indices] & (elements >= low) & (elements <= high)
