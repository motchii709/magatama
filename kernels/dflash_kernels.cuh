#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

// Native DFlash (z-lab/Qwen3.5-9B-DFlash) parallel block-diffusion drafter kernels.
// Designed to be #included inside namespace magatama (uses warp_reduce_sum / warp_reduce_max).
// CRITICAL: ALL DFlash norms are standard Qwen3 RMSNorm (y = x * inv_rms * w, NOT Gemma 1+w).
// Zero stack frame and zero register spill across all kernels (2-pass loops, no local arrays).

// Concatenate 8 target hidden-state taps [8, max_batch, 4096] -> [M_pad, 32768] Q8.
// Grid: dim3(32768 / G, M_pad), Block: G threads (G = 64 or 128).
// Rows with m >= num_tokens are zero-padded so padded GEMM rows stay finite.
template <int G>
__global__ void dflash_concat8_quant_kernel(
    const float*   __restrict__ tap_buf, // [8, max_batch, 4096]
    int8_t*        __restrict__ fc_q8,   // [M_pad, 32768]
    float*         __restrict__ fc_s,    // [M_pad, 32768 / G]
    const int32_t* __restrict__ d_pos_kv, // [pos0, kv_len, num_tokens]
    int max_batch
) {
    const int num_tokens = d_pos_kv[2];
    const int g   = blockIdx.x;
    const int m   = blockIdx.y;
    const int tid = threadIdx.x; // 0 .. G-1

    constexpr int GROUPS_PER_SLOT = 4096 / G;
    const int slot         = g / GROUPS_PER_SLOT;
    const int elem_in_slot = (g - slot * GROUPS_PER_SLOT) * G + tid;

    float v = 0.0f;
    if (m < num_tokens) {
        size_t src_off = ((size_t)slot * (size_t)max_batch + (size_t)m) * 4096ULL + (size_t)elem_in_slot;
        v = __ldg(tap_buf + src_off);
    }

    __shared__ float smax[4];
    float amax = warp_reduce_max(fabsf(v));
    if ((tid & 31) == 0) smax[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32) {
        constexpr int NWARPS = G >> 5;
        float mx = (tid < NWARPS) ? smax[tid] : 0.0f;
        mx = warp_reduce_max(mx);
        if (tid == 0) smax[0] = fmaxf(mx / 127.0f, 1e-8f);
    }
    __syncthreads();

    const float sc = smax[0];
    if (tid == 0) {
        fc_s[(size_t)m * (32768 / G) + (size_t)g] = sc;
    }
    int q = __float2int_rn(v / sc);
    q = max(-127, min(127, q));
    fc_q8[(size_t)m * 32768ULL + (size_t)g * G + (size_t)tid] = (int8_t)q;
}

// Batched [optional residual_add] + standard Qwen3 RMSNorm (y = x * inv_rms * w, NO +1)
// + optional FP32 output + barrier-free group-wise Q8 quantization (G = 64 or 128).
// Single-pass float4/half2/char4 vectorized (dim = 4096, 2 syncthreads total, 0 bytes spill).
// Grid: M blocks, Block: 256 threads.
template <int G>
__global__ void dflash_rmsnorm_std_quant_batch_kernel(
    float*       __restrict__ x,        // [M, dim]
    const float* __restrict__ add_y,    // [M, dim] or nullptr
    const half*  __restrict__ w,        // [dim]
    float*       __restrict__ out_fp32, // [M, dim] or nullptr
    int8_t*      __restrict__ x_q8,     // [M, dim]
    float*       __restrict__ x_s,      // [M, dim / G]
    int dim,                            // 4096
    float eps                           // 1e-6f
) {
    __shared__ float ssum[8];

    const int m      = blockIdx.x;
    const int tid    = threadIdx.x; // 0..255
    const size_t off4  = (size_t)m * (size_t)(dim >> 2);
    const size_t s_off = (size_t)m * (size_t)(dim / G);

    float4*       x4 = reinterpret_cast<float4*>(x) + off4;
    const float4* y4 = add_y ? (reinterpret_cast<const float4*>(add_y) + off4) : nullptr;
    float4*       o4 = out_fp32 ? (reinterpret_cast<float4*>(out_fp32) + off4) : nullptr;
    char4*        q4 = reinterpret_cast<char4*>(x_q8) + off4;
    const half2*  w2 = reinterpret_cast<const half2*>(w);

    // Pass 1: single-pass float4 load + optional residual add + sum of squares (dim == 4096 -> 4 float4/thread)
    float4 vals[4];
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx4 = k * 256 + tid;
        float4 v = x4[idx4];
        if (y4) {
            float4 a = y4[idx4];
            v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
            x4[idx4] = v;
        }
        vals[k] = v;
        sq = fmaf(v.x, v.x, sq);
        sq = fmaf(v.y, v.y, sq);
        sq = fmaf(v.z, v.z, sq);
        sq = fmaf(v.w, v.w, sq);
    }
    sq = warp_reduce_sum(sq);
    if ((tid & 31) == 0) ssum[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float t = (tid < 8) ? ssum[tid] : 0.0f;
        t = warp_reduce_sum(t);
        if (tid == 0) ssum[0] = rsqrtf(t / (float)dim + eps);
    }
    __syncthreads();
    const float inv_rms = ssum[0];

    // Pass 2: standard RMSNorm (* w, NO +1) + barrier-free warp/half-warp Q8 quantization
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx4 = k * 256 + tid;
        float2 w01 = __half22float2(__ldg(w2 + idx4 * 2 + 0));
        float2 w23 = __half22float2(__ldg(w2 + idx4 * 2 + 1));
        float4 v = vals[k];
        v.x = v.x * inv_rms * w01.x;
        v.y = v.y * inv_rms * w01.y;
        v.z = v.z * inv_rms * w23.x;
        v.w = v.w * inv_rms * w23.y;
        if (o4) o4[idx4] = v;

        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        if constexpr (G == 128) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            float sc = fmaxf(amax / 127.0f, 1e-8f);
            if ((tid & 31) == 0) x_s[s_off + k * 8 + (tid >> 5)] = sc;
            float inv_sc = 1.0f / sc;
            char4 out_q;
            out_q.x = (signed char)max(-127, min(127, __float2int_rn(v.x * inv_sc)));
            out_q.y = (signed char)max(-127, min(127, __float2int_rn(v.y * inv_sc)));
            out_q.z = (signed char)max(-127, min(127, __float2int_rn(v.z * inv_sc)));
            out_q.w = (signed char)max(-127, min(127, __float2int_rn(v.w * inv_sc)));
            q4[idx4] = out_q;
        } else {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            float sc = fmaxf(amax / 127.0f, 1e-8f);
            if ((tid & 15) == 0) x_s[s_off + k * 16 + (tid >> 4)] = sc;
            float inv_sc = 1.0f / sc;
            char4 out_q;
            out_q.x = (signed char)max(-127, min(127, __float2int_rn(v.x * inv_sc)));
            out_q.y = (signed char)max(-127, min(127, __float2int_rn(v.y * inv_sc)));
            out_q.z = (signed char)max(-127, min(127, __float2int_rn(v.z * inv_sc)));
            out_q.w = (signed char)max(-127, min(127, __float2int_rn(v.w * inv_sc)));
            q4[idx4] = out_q;
        }
    }
}

// Context KV ingestion: standard RMSNorm on k_ctx + full 128-dim RoPE at (pos0 + m)
// + FP16 store of (k_ctx, v_ctx) into draft KV cache at (kv_len + m).
// Grid: dim3(8, num_tokens), Block: 128 threads (d = 0..127).
__global__ void dflash_kv_norm_rope_store_kernel(
    const float*   __restrict__ k_buf,    // [M_pad, 8, 128]
    const float*   __restrict__ v_buf,    // [M_pad, 8, 128]
    const half*    __restrict__ k_norm,   // [128]
    half*          __restrict__ k_cache,  // [max_ctx, 8, 128]
    half*          __restrict__ v_cache,  // [max_ctx, 8, 128]
    const int32_t* __restrict__ d_pos_kv  // [pos0, kv_len, num_tokens]
) {
    const int pos0       = d_pos_kv[0];
    const int kv_len     = d_pos_kv[1];
    const int num_tokens = d_pos_kv[2];
    const int kh = blockIdx.x; // 0..7
    const int m  = blockIdx.y; // 0..M_pad-1
    if (m >= num_tokens) return;
    const int d  = threadIdx.x; // 0..127

    __shared__ float ssum[4];
    __shared__ float srot[128];

    const size_t src_off = (size_t)m * 1024ULL + (size_t)kh * 128ULL + (size_t)d;
    float v = k_buf[src_off];
    float v2 = warp_reduce_sum(v * v);
    if ((d & 31) == 0) ssum[d >> 5] = v2;
    __syncthreads();
    if (d < 32) {
        float t = (d < 4) ? ssum[d] : 0.0f;
        t = warp_reduce_sum(t);
        if (d == 0) ssum[0] = rsqrtf(t / 128.0f + 1e-6f);
    }
    __syncthreads();

    float normed = v * ssum[0] * __half2float(__ldg(k_norm + d));
    srot[d] = normed;
    __syncthreads();

    const int pair = d & 63;
    const float inv_freq = powf(10000000.0f, -2.0f * (float)pair / 128.0f);
    const float ang = (float)(pos0 + m) * inv_freq;
    const float c = cosf(ang);
    const float s = sinf(ang);
    const float x0 = srot[pair];
    const float x1 = srot[pair + 64];
    const float k_rot = (d < 64) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);

    const size_t dst_off = ((size_t)(kv_len + m) * 8ULL + (size_t)kh) * 128ULL + (size_t)d;
    k_cache[dst_off] = __float2half(k_rot);
    v_cache[dst_off] = __float2half(v_buf[src_off]);
}

// Draft block Q/K standard RMSNorm + full 128-dim RoPE at (pos + m) + temporary KV store.
// Q has NO Q-gate (32 heads x 128 = 4096). K/V have 8 heads x 128 = 1024.
// Grid: dim3(40, block_size) (0..31 = Q heads, 32..39 = K/V heads), Block: 128 threads.
__global__ void dflash_qknorm_rope_cache_noise_kernel(
    float*       __restrict__ q_buf,   // [block_size, 32, 128]
    const float* __restrict__ k_buf,   // [block_size, 8, 128]
    const float* __restrict__ v_buf,   // [block_size, 8, 128]
    const half*  __restrict__ q_norm,  // [128]
    const half*  __restrict__ k_norm,  // [128]
    half*        __restrict__ k_cache, // [max_ctx, 8, 128]
    half*        __restrict__ v_cache, // [max_ctx, 8, 128]
    const int32_t* __restrict__ d_pos_kv // [pos0, kv_len, total_kv_len]
) {
    const int pos0   = d_pos_kv[0];
    const int kv_len = d_pos_kv[1];
    const int b = blockIdx.x; // 0..39
    const int m = blockIdx.y; // 0..block_size-1
    const int d = threadIdx.x; // 0..127

    __shared__ float ssum[4];
    __shared__ float srot[128];

    const bool is_q = (b < 32);
    const size_t q_off = (size_t)m * 4096ULL + (size_t)b * 128ULL + (size_t)d;
    const size_t k_off = (size_t)m * 1024ULL + (size_t)(b - 32) * 128ULL + (size_t)d;
    const half* nw = is_q ? q_norm : k_norm;

    float v = is_q ? q_buf[q_off] : k_buf[k_off];
    float v2 = warp_reduce_sum(v * v);
    if ((d & 31) == 0) ssum[d >> 5] = v2;
    __syncthreads();
    if (d < 32) {
        float t = (d < 4) ? ssum[d] : 0.0f;
        t = warp_reduce_sum(t);
        if (d == 0) ssum[0] = rsqrtf(t / 128.0f + 1e-6f);
    }
    __syncthreads();

    float normed = v * ssum[0] * __half2float(__ldg(nw + d));
    srot[d] = normed;
    __syncthreads();

    const int pair = d & 63;
    const float inv_freq = powf(10000000.0f, -2.0f * (float)pair / 128.0f);
    const float ang = (float)(pos0 + m) * inv_freq;
    const float c = cosf(ang);
    const float s = sinf(ang);
    const float x0 = srot[pair];
    const float x1 = srot[pair + 64];
    const float rot = (d < 64) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);

    if (is_q) {
        q_buf[q_off] = rot;
    } else {
        const int kh = b - 32;
        const size_t dst_off = ((size_t)(kv_len + m) * 8ULL + (size_t)kh) * 128ULL + (size_t)d;
        k_cache[dst_off] = __float2half(rot);
        v_cache[dst_off] = __float2half(v_buf[k_off]);
    }
}

// Non-causal (is_causal = false) GQA 32:8 online-softmax attention (head_dim = 128)
// + fused Q8 quantization for o_proj (NO Q-gate).
// Attends over [t_start .. total_kv_len - 1] where total_kv_len = kv_len + block_size.
// Grid: dim3(32, block_size), Block: 128 threads (d = 0..127).
__global__ void dflash_noncausal_attn_quant_kernel(
    const float* __restrict__ q_buf,   // [block_size, 32, 128]
    const half*  __restrict__ k_cache, // [max_ctx, 8, 128]
    const half*  __restrict__ v_cache, // [max_ctx, 8, 128]
    int8_t*      __restrict__ x_q8,    // [block_size, 4096]
    float*       __restrict__ x_s,     // [block_size, 4096 / group_size]
    int group_size,                    // 64 or 128
    const int32_t* __restrict__ d_pos_kv, // [pos0, kv_len, total_kv_len]
    int sliding_window                 // 4096 for layers 0..4, 0 for layer 5
) {
    const int total_kv_len = d_pos_kv[2];
    const int qh = blockIdx.x; // 0..31
    const int m  = blockIdx.y; // 0..block_size-1
    const int d  = threadIdx.x; // 0..127
    const int kh = qh >> 2;    // 32:8 GQA (4:1)
    const int ng = 4096 / group_size;

    __shared__ float ssum[2][4];
    __shared__ float smax[4];
    const float q_d   = q_buf[(size_t)m * 4096ULL + (size_t)qh * 128ULL + (size_t)d];
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    const int t_start = (sliding_window > 0 && total_kv_len > sliding_window)
                      ? (total_kv_len - sliding_window) : 0;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    for (int t = t_start; t < total_kv_len; ++t) {
        const int buf = t & 1;
        const size_t off = ((size_t)t * 8ULL + (size_t)kh) * 128ULL + (size_t)d;
        const float k_d  = __half2float(__ldg(k_cache + off));
        float dot = warp_reduce_sum(q_d * k_d);
        if ((d & 31) == 0) ssum[buf][d >> 5] = dot;
        __syncthreads();

        const float score   = ((ssum[buf][0] + ssum[buf][1]) + (ssum[buf][2] + ssum[buf][3])) * scale;
        const float m_new   = fmaxf(m_max, score);
        const float exp_old = expf(m_max - m_new);
        const float exp_new = expf(score - m_new);
        const float v_d     = __half2float(__ldg(v_cache + off));

        acc   = acc * exp_old + exp_new * v_d;
        l_sum = l_sum * exp_old + exp_new;
        m_max = m_new;
    }

    const float out_val = acc / l_sum;

    // Fused Q8 quantization (group_size = 128 or 64)
    float amax = warp_reduce_max(fabsf(out_val));
    if ((d & 31) == 0) smax[d >> 5] = amax;
    __syncthreads();
    float sc;
    if (group_size == 128) {
        float mx = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
        sc = fmaxf(mx / 127.0f, 1e-8f);
        if (d == 0) x_s[(size_t)m * ng + (size_t)qh] = sc;
    } else {
        int sub = d >> 6;
        float mx = fmaxf(smax[sub * 2], smax[sub * 2 + 1]);
        sc = fmaxf(mx / 127.0f, 1e-8f);
        if ((d & 63) == 0) x_s[(size_t)m * ng + (size_t)qh * 2 + (size_t)sub] = sc;
    }
    int q = __float2int_rn(out_val / sc);
    q = max(-127, min(127, q));
    x_q8[(size_t)m * 4096ULL + (size_t)qh * 128ULL + (size_t)d] = (int8_t)q;
}

__global__ void dflash_set_pos_kv_kernel(int32_t* __restrict__ d_pos_kv, int32_t a, int32_t b, int32_t c) {
    d_pos_kv[0] = a;
    d_pos_kv[1] = b;
    d_pos_kv[2] = c;
}
