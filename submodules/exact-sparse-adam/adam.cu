#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <algorithm>

__global__ void exact_adam_update(float* p,float* m,float* v,const float* g,
 const int64_t* rows,const int64_t* grad_rows,int64_t width,int64_t elements,
 bool grad_global,float b1,float b2,float a1,float a2,
 float reciprocal_sqrt_bc2,float eps,float negative_step) {
 for (int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<elements;i+=int64_t(blockDim.x)*gridDim.x) {
  const int64_t local=i/width,col=i%width;
  const int64_t row=rows?rows[local]:local;
  const int64_t grow=grad_global?row:(grad_rows?grad_rows[local]:local);
  const int64_t offset=row*width+col;
  const float gv=g[grow*width+col];
  // Separate tensor operations force the first multiply to round. PyTorch's
  // float32 add(alpha) and addcmul then contract their outer add/multiply.
  const float mm=__fmaf_rn(a1,gv,__fmul_rn(b1,m[offset]));
  const float vv=__fmaf_rn(a2,__fmul_rn(gv,gv),__fmul_rn(b2,v[offset]));
  // Torch2.4.1 BinaryDivTrue's CPU-scalar path uses float reciprocal*sqrt,
  // not an elementwise division. addcdiv computes m/denom before its FMA.
  const float denom=__fadd_rn(__fmul_rn(__fsqrt_rn(vv),reciprocal_sqrt_bc2),eps);
  const float value=__fmaf_rn(negative_step,__fdiv_rn(mm,denom),p[offset]);
  m[offset]=mm;v[offset]=vv;p[offset]=value;
 }
}
void exact_sparse_adam_cuda(at::Tensor p,at::Tensor m,at::Tensor v,at::Tensor g,
 c10::optional<at::Tensor> rows,c10::optional<at::Tensor> grad_rows,bool grad_global,
 double beta1,double beta2,double sqrt_bc2,double eps,double step_size) {
 TORCH_CHECK(p.is_cuda()&&m.is_cuda()&&v.is_cuda()&&g.is_cuda(),"CUDA only");
 TORCH_CHECK(p.scalar_type()==at::kFloat&&m.scalar_type()==at::kFloat&&v.scalar_type()==at::kFloat&&g.scalar_type()==at::kFloat,"float32 only");
 TORCH_CHECK(p.is_contiguous()&&m.is_contiguous()&&v.is_contiguous()&&g.is_contiguous(),"contiguous only");
 TORCH_CHECK(p.dim()>=1&&p.numel()>0&&p.sizes()==m.sizes()&&p.sizes()==v.sizes(),"parameter/state layout");
 TORCH_CHECK(p.device()==m.device()&&p.device()==v.device()&&p.device()==g.device(),"device mismatch");
 const int64_t width=p.numel()/p.size(0);
 TORCH_CHECK(width>0,"empty row width");
 if(rows){TORCH_CHECK(rows->is_cuda()&&rows->scalar_type()==at::kLong&&rows->is_contiguous()&&rows->dim()==1&&rows->device()==p.device(),"invalid rows");}
 if(grad_rows){TORCH_CHECK(rows&&grad_rows->is_cuda()&&grad_rows->scalar_type()==at::kLong&&grad_rows->is_contiguous()&&grad_rows->dim()==1&&grad_rows->sizes()==rows->sizes()&&grad_rows->device()==p.device(),"invalid grad rows");}
 const int64_t active=rows?rows->numel():p.size(0);
 TORCH_CHECK(g.numel()%width==0,"gradient row width");
 TORCH_CHECK(!grad_global||g.sizes()==p.sizes(),"full gradient shape");
 TORCH_CHECK(grad_global||grad_rows||g.numel()==active*width,"local gradient shape");
 if(!active)return;
 const c10::cuda::CUDAGuard guard(p.device());
 // CPU scalar conversion and reciprocal are intentionally float32, matching
 // TensorIterator's common dtype and BinaryDivTrue's host reciprocal.
 const float reciprocal=1.0f/static_cast<float>(sqrt_bc2);
 const int blocks=static_cast<int>(std::min<int64_t>((active*width+255)/256,65535));
 exact_adam_update<<<blocks,256,0,at::cuda::getCurrentCUDAStream(p.get_device())>>>(
  p.data_ptr<float>(),m.data_ptr<float>(),v.data_ptr<float>(),g.data_ptr<float>(),
  rows?rows->data_ptr<int64_t>():nullptr,grad_rows?grad_rows->data_ptr<int64_t>():nullptr,
  width,active*width,grad_global,static_cast<float>(beta1),static_cast<float>(beta2),
  static_cast<float>(1.-beta1),static_cast<float>(1.-beta2),reciprocal,
  static_cast<float>(eps),static_cast<float>(-step_size));
 C10_CUDA_KERNEL_LAUNCH_CHECK();
 // Retain original public tensor version changes (scatter=1, dense m/v=2).
 p.unsafeGetTensorImpl()->bump_version();m.unsafeGetTensorImpl()->bump_version();v.unsafeGetTensorImpl()->bump_version();
 if(!rows){m.unsafeGetTensorImpl()->bump_version();v.unsafeGetTensorImpl()->bump_version();}
}
