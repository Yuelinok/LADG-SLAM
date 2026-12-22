from setuptools import setup
from torch.utils.cpp_extension import BuildExtension,CUDAExtension
setup(name='exact_sparse_adam_cuda',ext_modules=[CUDAExtension('_exact_sparse_adam_cuda',sources=['adam_bindings.cpp','adam.cu'],extra_compile_args={'cxx':['-O3'],'nvcc':['-O3','--ftz=false','--prec-div=true','--prec-sqrt=true']})],cmdclass={'build_ext':BuildExtension})
