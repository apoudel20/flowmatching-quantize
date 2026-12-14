#include <torch/extension.h>

void cuda_fused_qknorm_rope_2d_inplace(
    torch::Tensor q, torch::Tensor k, torch::Tensor cos, torch::Tensor sin, double eps);
torch::Tensor cuda_fused_relu2_bf16(torch::Tensor x);
std::vector<torch::Tensor> cuda_quantize_nvfp4(torch::Tensor x, torch::Tensor tensor_scale);
void cuda_fused_cfg_euler_step_inplace(
    torch::Tensor x, torch::Tensor v_cond, torch::Tensor v_uncond, double dt, double cfg_scale);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("qknorm_rope_inplace", &cuda_fused_qknorm_rope_2d_inplace);
    module.def("relu2", &cuda_fused_relu2_bf16);
    module.def("quantize_nvfp4", &cuda_quantize_nvfp4);
    module.def("cfg_euler_step_inplace", &cuda_fused_cfg_euler_step_inplace);
}
