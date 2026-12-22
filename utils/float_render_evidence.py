"""Independent CPU arithmetic for final-render float evidence (no metric mutation)."""
import math
import numpy as np

def measure_float_rgb(pred, target, mask, *, uid, timestamp, psnr):
    pred=np.asarray(pred);target=np.asarray(target)
    if pred.shape!=target.shape or pred.ndim!=3 or pred.shape[0]!=3:
        raise ValueError('Expected equal CHW RGB float arrays')
    if not (np.isfinite(pred).all() and np.isfinite(target).all()):
        raise ValueError('Nonfinite evaluation pixels')
    if min(float(pred.min()),float(target.min()))<0 or max(float(pred.max()),float(target.max()))>1:
        raise ValueError('Evaluation arrays must retain original range[0,1]')
    if mask is None:
        valid=np.ones(pred.shape[1:],dtype=bool)
    else:
        mask=np.asarray(mask)
        if mask.shape==(1,*pred.shape[1:]):mask=mask[0]
        if mask.shape!=pred.shape[1:]:raise ValueError('Mask dimensions differ')
        valid=mask>.5
    count=int(valid.sum())*3
    if not count:raise ValueError('Empty valid pixel population')
    delta=pred.astype(np.float64)-target.astype(np.float64)
    squared_error_sum=float(np.square(delta[:,valid]).sum(dtype=np.float64))
    mean_mse=squared_error_sum/count
    cpu_psnr=-10*math.log10(max(mean_mse,1e-12))
    return dict(uid=int(uid),timestamp=float(timestamp),psnr=float(psnr),
                mean_mse=mean_mse,squared_error_sum_float64=squared_error_sum,
                count_RGB=count,cpu_psnr=cpu_psnr,absolute_psnr_difference=abs(cpu_psnr-float(psnr)),
                method='Independent NumPy CPU float64 subtraction/squared sum over identical original valid RGB population; range1; no oracle or parameter update')
