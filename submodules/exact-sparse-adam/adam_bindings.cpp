#include <torch/extension.h>
void exact_sparse_adam_cuda(torch::Tensor p, torch::Tensor m, torch::Tensor v,
 torch::Tensor g, c10::optional<torch::Tensor> rows,
 c10::optional<torch::Tensor> grad_rows, bool grad_global,
 double beta1, double beta2, double sqrt_bc2, double eps, double step_size);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
 module.def("update", &exact_sparse_adam_cuda,
  "Frozen Torch2.4.1 float32 sparse Adam arithmetic; caller proves unique rows");
}
