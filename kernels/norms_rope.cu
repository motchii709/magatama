// Magatama (sm_75) Elementwise, Norm, Activation Quantization & RoPE Kernels
// Zero-dependency CUDA C++ (nvcc -arch=sm_75), 100% explainable & width-invariant (M=1..16).
//
// Qwen3.5-9B conventions:
//  - input_layernorm, post_attention_layernorm, q_norm, k_norm, model.norm, mtp.norms:
//    ZERO-CENTERED RMSNorm: y = (x / sqrt(mean(x^2) + eps)) * (1.0f + w)
//  - linear_attn.norm (Gated DeltaNet head norm):
//    STANDARD RMSNorm:      y = (x / sqrt(mean(x^2) + eps)) * w   (handled inside deltanet_step.cu)
//  - Activation quantization for dp4a:
//    Per-group symmetric int8: s_x = max(|x|) / 127.0f, q_x = clamp(round(x / s_x), -127, 127)
//    Also computes group sum_x = sum(q_x) in int32 for odd-grid zero-point cancellation:
//      dot = s_w * s_x * (2 * dp4a(q_w, q_x) - Z * sum_x), where Z in {3, 7, 15}.

#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

namespace magatama {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

// ---------------------------------------------------------------------------
// 1. RMSNorm (supports both zero-centered (1+w) and standard (w) modes)
//    Grid: (M), Block: (256)
//    x: [M, H] (FP32), w: [H] (FP16 or FP32), y: [M, H] (FP32)
// ---------------------------------------------------------------------------
template <bool ZERO_CENTERED>
__global__ void rmsnorm_f32_w_f16_kernel(
    const float* __restrict__ x,
    const __half* __restrict__ w,
    float* __restrict__ y,
    int H,
    float eps
) {
    const int row = blockIdx.x;
    const float* xr = x + (size_t)row * H;
    float* yr = y + (size_t)row * H;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = xr[i];
        sum_sq += v * v;
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float s_warp[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) s_warp[wid] = sum_sq;
    __syncthreads();

    float total_sq = 0.0f;
    if (wid == 0) {
        total_sq = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0) s_warp[0] = rsqrtf(total_sq / (float)H + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float wi = __half2float(w[i]);
        float scale = ZERO_CENTERED ? (1.0f + wi) : wi;
        yr[i] = xr[i] * inv_rms * scale;
    }
}

// ---------------------------------------------------------------------------
// 2. Dynamic Activation Quantization to INT8 for dp4a (G=64 or G=128)
//    Produces packed int8 (as int32 words = G/4 ints per group),
//    per-group FP32 scale `s_x`, and per-group int32 `sum_x = sum(q_x)`.
//    Grid: (num_groups, M), Block: (G) where G in {64, 128}
// ---------------------------------------------------------------------------
template <int G>
__global__ void quantize_act_q8_kernel(
    const float* __restrict__ x,      // [M, K]
    int8_t* __restrict__ qx,          // [M, K]
    float* __restrict__ sx,           // [M, K/G]
    int32_t* __restrict__ sum_x,      // [M, K/G]
    int K
) {
    const int g   = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int idx = g * G + tid;

    float v = (idx < K) ? x[(size_t)row * K + idx] : 0.0f;
    float av = fabsf(v);

    // Block-level max across G=64 (2 warps) or G=128 (4 warps)
    av = warp_reduce_max(av);
    __shared__ float s_max[4];
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    if (lane == 0) s_max[wid] = av;
    __syncthreads();

    float gmax = 0.0f;
    if (wid == 0) {
        gmax = (lane < (G >> 5)) ? s_max[lane] : 0.0f;
        gmax = warp_reduce_max(gmax);
        if (lane == 0) s_max[0] = gmax;
    }
    __syncthreads();
    gmax = s_max[0];

    const float scale = (gmax > 1e-12f) ? (gmax / 127.0f) : 1.0f;
    const float inv_s = (gmax > 1e-12f) ? (127.0f / gmax) : 0.0f;

    int q = __float2int_rn(v * inv_s);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    if (idx < K) {
        qx[(size_t)row * K + idx] = (int8_t)q;
    }

    // Block-level sum of int8 q for zero-point cancellation
    int qsum = q;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        qsum += __shfl_down_sync(0xffffffffu, qsum, offset);
    }
    __shared__ int s_sum[4];
    if (lane == 0) s_sum[wid] = qsum;
    __syncthreads();

    if (tid == 0) {
        int tot = 0;
        #pragma unroll
        for (int w = 0; w < (G >> 5); ++w) tot += s_sum[w];
        const int num_g = K / G;
        sx[(size_t)row * num_g + g]    = scale;
        sum_x[(size_t)row * num_g + g] = tot;
    }
}

// ---------------------------------------------------------------------------
// 3. Fused SwiGLU: out[i] = silu(gate[i]) * up[i]
//    Grid: ((M*I + 255)/256), Block: (256)
// ---------------------------------------------------------------------------
__global__ void swiglu_f32_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        float g = gate[i];
        float s = g / (1.0f + expf(-g));
        out[i] = s * up[i];
    }
}

// ---------------------------------------------------------------------------
// 4. Residual Add: y[i] += x[i]
// ---------------------------------------------------------------------------
__global__ void add_inplace_f32_kernel(
    float* __restrict__ y,
    const float* __restrict__ x,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        y[i] += x[i];
    }
}

} // namespace magatama
