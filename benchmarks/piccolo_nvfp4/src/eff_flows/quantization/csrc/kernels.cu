#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

__global__ void fused_qknorm_rope_2d_hd64_kernel(
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ COS,
    const __nv_bfloat16* __restrict__ SIN,
    int T,
    float eps
) {
    int bh = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    if (t >= T) return;

    size_t base = ((size_t)bh * T + t) * 64;
    float q0 = __bfloat162float(Q[base + lane]);
    float q1 = __bfloat162float(Q[base + lane + 32]);
    float k0 = __bfloat162float(K[base + lane]);
    float k1 = __bfloat162float(K[base + lane + 32]);

    float q_sq = q0 * q0 + q1 * q1;
    float k_sq = k0 * k0 + k1 * k1;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        q_sq += __shfl_xor_sync(0xffffffff, q_sq, offset);
        k_sq += __shfl_xor_sync(0xffffffff, k_sq, offset);
    }

    float q_rstd = rsqrtf(q_sq * (1.0f / 64.0f) + eps);
    float k_rstd = rsqrtf(k_sq * (1.0f / 64.0f) + eps);

    q0 *= q_rstd;
    q1 *= q_rstd;
    k0 *= k_rstd;
    k1 *= k_rstd;

    size_t cs_idx = (size_t)t * 32 + lane;
    float c = __bfloat162float(COS[cs_idx]);
    float s = __bfloat162float(SIN[cs_idx]);

    Q[base + lane]      = __float2bfloat16_rn(q0 * c - q1 * s);
    Q[base + lane + 32] = __float2bfloat16_rn(q0 * s + q1 * c);
    K[base + lane]      = __float2bfloat16_rn(k0 * c - k1 * s);
    K[base + lane + 32] = __float2bfloat16_rn(k0 * s + k1 * c);
}

__global__ void fused_relu2_bf16_vec_kernel(
    const uint4* __restrict__ in_vec,
    uint4* __restrict__ out_vec,
    int n_vec
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec) return;

    uint4 v = in_vec[idx];
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(&v);
    __nv_bfloat162 zero2 = __float2bfloat162_rn(0.0f);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 r = __hmax2(x2[i], zero2);
        y2[i] = __hmul2(r, r);
    }
    out_vec[idx] = v;
}

__device__ __forceinline__ uint8_t float_to_e2m1_rn(float x) {
    uint32_t bits = __float_as_uint(x);
    uint8_t sign = static_cast<uint8_t>((bits >> 28) & 0x8u);
    float a = fabsf(x);
    uint8_t mag = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) +
                  (a >= 1.75f) + (a > 2.50f) + (a >= 3.50f) + (a > 5.00f);
    return sign | mag;
}

template <typename Input>
__global__ void quantize_nvfp4_sm100_vec_kernel(
    const Input* __restrict__ input,
    uint8_t* __restrict__ out_packed,
    __nv_fp8_e4m3* __restrict__ out_scales,
    const float* __restrict__ tensor_scale_ptr,
    int M,
    int K,
    int k_tiles
) {
    int row = blockIdx.x;
    int blk_idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (blk_idx >= k_tiles * 4) return;
    // cuBLAS 128-row x 4-scale tiles in [32, 4, 4] order.
    size_t scale_idx = ((size_t)(row / 128) * k_tiles + blk_idx / 4) * 512
                     + (row % 32) * 16 + (row % 128 / 32) * 4 + blk_idx % 4;
    if (row >= M || blk_idx >= K / 16) {
        out_scales[scale_idx] = __nv_fp8_e4m3(0.0f);
        return;
    }

    const uint4* vec_ptr = reinterpret_cast<const uint4*>(input + (size_t)row * K + (blk_idx << 4));
    uint4 v0 = vec_ptr[0];
    uint4 v1 = vec_ptr[1];
    const Input* b0 = reinterpret_cast<const Input*>(&v0);
    const Input* b1 = reinterpret_cast<const Input*>(&v1);

    float vals[16];
    float local_amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float f0 = static_cast<float>(b0[i]);
        float f1 = static_cast<float>(b1[i]);
        vals[i] = f0;
        vals[i + 8] = f1;
        local_amax = fmaxf(local_amax, fmaxf(fabsf(f0), fabsf(f1)));
    }

    float tensor_scale = tensor_scale_ptr[0];
    float scale_hp = fminf(local_amax / (6.0f * tensor_scale), 448.0f);
    __nv_fp8_e4m3 sf_fp8 = __nv_fp8_e4m3(scale_hp);
    out_scales[scale_idx] = sf_fp8;

    float block_scale = float(sf_fp8) * tensor_scale;
    float inv_scale = block_scale > 0.0f ? 1.0f / block_scale : 0.0f;
    uint8_t* dst = out_packed + (size_t)row * (K >> 1) + (blk_idx << 3);

    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        uint8_t lo = float_to_e2m1_rn(vals[2 * p] * inv_scale);
        uint8_t hi = float_to_e2m1_rn(vals[2 * p + 1] * inv_scale);
        dst[p] = (hi << 4) | lo;
    }
}

__global__ void fused_cfg_euler_step_bf16_kernel(
    uint4* __restrict__ x_vec,
    const uint4* __restrict__ vc_vec,
    const uint4* __restrict__ vu_vec,
    float dt,
    float cfg_scale,
    int n_vec
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec) return;

    uint4 vx = x_vec[idx];
    uint4 vvc = vc_vec[idx];
    uint4 vvu = vu_vec[idx];

    __nv_bfloat162* x2 = reinterpret_cast<__nv_bfloat162*>(&vx);
    const __nv_bfloat162* vc2 = reinterpret_cast<const __nv_bfloat162*>(&vvc);
    const __nv_bfloat162* vu2 = reinterpret_cast<const __nv_bfloat162*>(&vvu);

    __nv_bfloat162 dt2 = __float2bfloat162_rn(dt);
    __nv_bfloat162 cfg2 = __float2bfloat162_rn(cfg_scale);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 diff = __hsub2(vc2[i], vu2[i]);
        __nv_bfloat162 v_guided = __hfma2(cfg2, diff, vu2[i]);
        x2[i] = __hfma2(dt2, v_guided, x2[i]);
    }
    x_vec[idx] = vx;
}

void cuda_fused_qknorm_rope_2d_inplace(
    torch::Tensor q, torch::Tensor k, torch::Tensor cos, torch::Tensor sin, double eps
) {
    const c10::cuda::CUDAGuard device_guard(q.device());
    int B = q.size(0), H = q.size(1), T = q.size(2), D = q.size(3);
    TORCH_CHECK(D == 64 && q.is_contiguous() && k.is_contiguous());
    dim3 grid(B * H, T);
    fused_qknorm_rope_2d_hd64_kernel<<<grid, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<__nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(cos.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(sin.data_ptr<at::BFloat16>()),
        T,
        static_cast<float>(eps)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor cuda_fused_relu2_bf16(torch::Tensor x) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    TORCH_CHECK(x.is_contiguous() && x.dtype() == torch::kBFloat16 && (x.numel() % 8 == 0));
    auto out = torch::empty_like(x);
    int n_vec = x.numel() / 8;
    int threads = 256;
    fused_relu2_bf16_vec_kernel<<<(n_vec + threads - 1) / threads, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint4*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<uint4*>(out.data_ptr<at::BFloat16>()),
        n_vec
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> cuda_quantize_nvfp4(torch::Tensor input, torch::Tensor tensor_scale) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    TORCH_CHECK(input.dim() == 2 && input.is_contiguous());
    TORCH_CHECK(tensor_scale.device() == input.device() && tensor_scale.numel() == 1);
    TORCH_CHECK(input.size(0) > 0 && input.size(1) > 0 && input.size(1) % 16 == 0);
    int M = input.size(0), K = input.size(1);
    int m_tiles = (M + 127) / 128;
    int k_tiles = (K + 63) / 64;
    auto out_packed = torch::empty({M, K / 2}, input.options().dtype(torch::kUInt8));
    auto out_scales = torch::empty({m_tiles * k_tiles * 512}, input.options().dtype(torch::kFloat8_e4m3fn));
    int threads = 128;
    dim3 grid(m_tiles * 128, (k_tiles * 4 + threads - 1) / threads);
    AT_DISPATCH_REDUCED_FLOATING_TYPES(input.scalar_type(), "pack_nvfp4", [&] {
        quantize_nvfp4_sm100_vec_kernel<<<grid, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            input.data_ptr<scalar_t>(),
            out_packed.data_ptr<uint8_t>(),
            reinterpret_cast<__nv_fp8_e4m3*>(out_scales.data_ptr<at::Float8_e4m3fn>()),
            tensor_scale.data_ptr<float>(),
            M,
            K,
            k_tiles
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_packed, out_scales};
}

void cuda_fused_cfg_euler_step_inplace(
    torch::Tensor x, torch::Tensor v_cond, torch::Tensor v_uncond, double dt, double cfg_scale
) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    TORCH_CHECK(x.is_contiguous() && v_cond.is_contiguous() && v_uncond.is_contiguous() && (x.numel() % 8 == 0));
    int n_vec = x.numel() / 8;
    int threads = 256;
    fused_cfg_euler_step_bf16_kernel<<<(n_vec + threads - 1) / threads, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<uint4*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const uint4*>(v_cond.data_ptr<at::BFloat16>()),
        reinterpret_cast<const uint4*>(v_uncond.data_ptr<at::BFloat16>()),
        static_cast<float>(dt),
        static_cast<float>(cfg_scale),
        n_vec
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
