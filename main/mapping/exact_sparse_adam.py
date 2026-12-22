"""Private opt-in Torch2.4.1 float32 CUDA Adam; unsupported cases use old ops."""
import importlib,math,sys
from pathlib import Path
import torch
_EXT=None
_PATH=Path(__file__).resolve().parents[2]/'submodules/exact-sparse-adam'

def hyper_supported(beta1,beta2,eps,lr,step,lr_scales=None,name=None):
    if type(step) is not int:return False
    if any(type(x) not in (int,float) or not math.isfinite(x) for x in (beta1,beta2,eps,lr)):return False
    if not(0<=beta1<1 and 0<=beta2<1):return False
    if lr_scales is not None:
        if type(lr_scales) is not dict or type(name) is not str:return False
        scale=lr_scales.get(name,0.)
        if type(scale) not in (int,float) or not math.isfinite(scale):return False
    return True


def try_update(param,grad,m,v,rows,grad_rows,grad_global,beta1,beta2,sqrt_bc2,eps,step_size):
    # No tensor-value scan, transfer or synchronization is introduced here.
    if torch.__version__!='2.4.1+cu121' or param.ndim<1 or param.numel()==0:return False
    tensors=(param,grad,m,v)
    if any(t.dtype!=torch.float32 or t.device!=param.device or not t.is_cuda or not t.is_contiguous() or t.is_sparse or t.is_inference() for t in tensors):return False
    if m.shape!=param.shape or v.shape!=param.shape:return False
    if len({t.untyped_storage().data_ptr() for t in tensors})!=len(tensors):return False
    if rows is not None and (rows.dtype!=torch.long or rows.device!=param.device or rows.ndim!=1 or not rows.is_contiguous()):return False
    if grad_rows is not None and (grad_rows.dtype!=torch.long or grad_rows.device!=param.device or grad_rows.ndim!=1 or not grad_rows.is_contiguous()):return False
    scalars=(beta1,beta2,sqrt_bc2,eps,step_size)
    if any(type(x) not in (int,float) or not math.isfinite(x) for x in scalars):return False
    if not(0<=beta1<1 and 0<=beta2<1 and sqrt_bc2>0):return False
    global _EXT
    path=_PATH
    if _EXT is None:
        sys.path.insert(0,str(path));_EXT=importlib.import_module('_exact_sparse_adam_cuda')
        if Path(_EXT.__file__).resolve().parent!=path:raise RuntimeError('Wrong isolated exact sparse Adam binary')
    _EXT.update(param,m,v,grad,rows,grad_rows,grad_global,beta1,beta2,sqrt_bc2,eps,step_size)
    return True
