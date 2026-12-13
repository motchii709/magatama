#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

// Native MTP (Multi-Token Prediction) Drafter kernels for Magatama.
// Designed to be #included inside namespace magatama (uses warp_reduce_sum / warp_reduce_max).
// Zero stack frame and zero register spill across all kernels.

// Single-block (256 threads) fused Gemma RMSNorm on emb[dim] and hid[dim]
// + concatenation [norm(emb), norm(hid)] + group-wise Q8 quantization (G = 64 or 128).
template <int G>
__global__ void mtp_concat_norm_quant_kernel(
    const float* __restrict__ emb,       // [dim]
    const float* __restrict__ hid,       // [dim]
    const half*  __restrict__ w_emb,     // [dim] mtp.pre_fc_norm_embedding.weight
    const half*  __restrict__ w_hid,     // [dim] mtp.pre_fc_norm_hidden.weight
    int8_t*      __restrict__ x_q8,      // [2 * dim]
    float*       __restrict__ x_s,       // [2 * dim / G]
    int dim,                             // 4096
    float eps                            // 1e-6f
) {
    __shared__ float ssum_e[8];
    __shared__ float ssum_h[8];
    __shared__ float smax[4][4];
    const int tid = threadIdx.x;

    // Pass 1: compute RMS of emb and hid simultaneously (0 local array -> 0 spill)
    float sum_e = 0.0f;
    float sum_h = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        float ve = emb[i];
        float vh = hid[i];
        sum_e = fmaf(ve, ve, sum_e);
        sum_h = fmaf(vh, vh, sum_h);
    }
    sum_e = warp_reduce_sum(sum_e);
    sum_h = warp_reduce_sum(sum_h);
    if ((tid & 31) == 0) {
        ssum_e[tid >> 5] = sum_e;
        ssum_h[tid >> 5] = sum_h;
    }
    __syncthreads();
    if (tid < 32) {
        float te = (tid < 8) ? ssum_e[tid] : 0.0f;
        float th = (tid < 8) ? ssum_h[tid] : 0.0f;
        te = warp_reduce_sum(te);
        th = warp_reduce_sum(th);
        if (tid == 0) {
            ssum_e[0] = rsqrtf(te / (float)dim + eps);
            ssum_h[0] = rsqrtf(th / (float)dim + eps);
        }
    }
    __syncthreads();
    const float inv_rms_e = ssum_e[0];
    const float inv_rms_h = ssum_h[0];

    constexpr int WARPS_PER_GRP = G / 32;
    const int grp_in_blk  = tid / G;
    const int lane_in_grp = tid % G;
    const int warp_in_grp = lane_in_grp >> 5;

    // Pass 2a: normalize & quantize emb -> x_q8[0 .. dim-1], x_s[0 .. dim/G - 1]
    for (int base = 0; base < dim; base += 256) {
        int i = base + tid;
        float val = emb[i] * inv_rms_e * (1.0f + __half2float(__ldg(w_emb + i)));

        float amax = warp_reduce_max(fabsf(val));
        if ((lane_in_grp & 31) == 0) smax[grp_in_blk][warp_in_grp] = amax;
        __syncthreads();
        if (lane_in_grp == 0) {
            float m = smax[grp_in_blk][0];
            #pragma unroll
            for (int k = 1; k < WARPS_PER_GRP; ++k) m = fmaxf(m, smax[grp_in_blk][k]);
            float s = fmaxf(m / 127.0f, 1e-8f);
            smax[grp_in_blk][0] = s;
            x_s[(base / G) + grp_in_blk] = s;
        }
        __syncthreads();
        float s = smax[grp_in_blk][0];
        int q = __float2int_rn(val / s);
        q = max(-127, min(127, q));
        x_q8[i] = (int8_t)q;
        __syncthreads();
    }

    // Pass 2b: normalize & quantize hid -> x_q8[dim .. 2*dim-1], x_s[dim/G .. 2*dim/G - 1]
    const int s_base_off = dim / G;
    for (int base = 0; base < dim; base += 256) {
        int i = base + tid;
        float val = hid[i] * inv_rms_h * (1.0f + __half2float(__ldg(w_hid + i)));

        float amax = warp_reduce_max(fabsf(val));
        if ((lane_in_grp & 31) == 0) smax[grp_in_blk][warp_in_grp] = amax;
        __syncthreads();
        if (lane_in_grp == 0) {
            float m = smax[grp_in_blk][0];
            #pragma unroll
            for (int k = 1; k < WARPS_PER_GRP; ++k) m = fmaxf(m, smax[grp_in_blk][k]);
            float s = fmaxf(m / 127.0f, 1e-8f);
            smax[grp_in_blk][0] = s;
            x_s[s_base_off + (base / G) + grp_in_blk] = s;
        }
        __syncthreads();
        float s = smax[grp_in_blk][0];
        int q = __float2int_rn(val / s);
        q = max(-127, min(127, q));
        x_q8[dim + i] = (int8_t)q;
        __syncthreads();
    }
}

// Warp-level exact top-2 reduction: maintains v1 >= v2 across distinct elements.
__device__ __forceinline__ void warp_reduce_top2(float& v1, int32_t& i1, float& v2) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov1 = __shfl_down_sync(0xffffffffu, v1, off);
        int32_t oi1 = __shfl_down_sync(0xffffffffu, i1, off);
        float   ov2 = __shfl_down_sync(0xffffffffu, v2, off);
        if (ov1 > v1) {
            v2 = fmaxf(v1, ov2);
            v1 = ov1;
            i1 = oi1;
        } else {
            v2 = fmaxf(v2, ov1);
        }
    }
}

// 2-stage multi-block top-2 argmax over logits[n] for DSpark dynamic depth scheduling.
// Stage 1: Grid <= 32 blocks (e.g. 28), Block = 256 threads.
__global__ void argmax_top2_stage1_kernel(
    const float* __restrict__ logits,
    int n,
    float*   __restrict__ block_v1,
    int32_t* __restrict__ block_i1,
    float*   __restrict__ block_v2
) {
    __shared__ float   sv1[8];
    __shared__ int32_t si1[8];
    __shared__ float   sv2[8];

    const int tid = threadIdx.x;
    const int stride_g = gridDim.x * blockDim.x;
    float   v1 = -1e30f;
    int32_t i1 = 0;
    float   v2 = -1e30f;

    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride_g) {
        float v = __ldg(logits + i);
        if (v > v1) {
            v2 = v1;
            v1 = v;
            i1 = i;
        } else if (v > v2) {
            v2 = v;
        }
    }

    warp_reduce_top2(v1, i1, v2);
    if ((tid & 31) == 0) {
        int w = tid >> 5;
        sv1[w] = v1;
        si1[w] = i1;
        sv2[w] = v2;
    }
    __syncthreads();

    if (tid < 32) {
        float   wv1 = (tid < 8) ? sv1[tid] : -1e30f;
        int32_t wi1 = (tid < 8) ? si1[tid] : 0;
        float   wv2 = (tid < 8) ? sv2[tid] : -1e30f;
        warp_reduce_top2(wv1, wi1, wv2);
        if (tid == 0) {
            block_v1[blockIdx.x] = wv1;
            block_i1[blockIdx.x] = wi1;
            block_v2[blockIdx.x] = wv2;
        }
    }
}

// Stage 2: Grid = 1, Block = 32 threads.
// Outputs top-1 token ID and logit margin (top1_val - top2_val) for DSpark confidence gating.
__global__ void argmax_top2_stage2_kernel(
    const float*   __restrict__ block_v1,
    const int32_t* __restrict__ block_i1,
    const float*   __restrict__ block_v2,
    int num_blocks,
    int32_t*       __restrict__ out_idx,
    float*         __restrict__ out_conf
) {
    const int lane = threadIdx.x;
    float   v1 = (lane < num_blocks) ? block_v1[lane] : -1e30f;
    int32_t i1 = (lane < num_blocks) ? block_i1[lane] : 0;
    float   v2 = (lane < num_blocks) ? block_v2[lane] : -1e30f;
    warp_reduce_top2(v1, i1, v2);
    if (lane == 0) {
        *out_idx = i1;
        if (out_conf) *out_conf = v1 - v2;
    }
}

// Precomputed RoPE inverse frequencies (rotary_dim=64, theta=1e7) — Issue #95
static __device__ __constant__ float kMtpRopeInvFreq[32] = {
    1.000000000e+00f, 6.042963902e-01f, 3.651741273e-01f, 2.206734069e-01f,
    1.333521432e-01f, 8.058421878e-02f, 4.869675252e-02f, 2.942727176e-02f,
    1.778279410e-02f, 1.074607828e-02f, 6.493816316e-03f, 3.924189758e-03f,
    2.371373706e-03f, 1.433012570e-03f, 8.659643234e-04f, 5.232991147e-04f,
    3.162277660e-04f, 1.910952975e-04f, 1.154781985e-04f, 6.978305849e-05f,
    4.216965034e-05f, 2.548296748e-05f, 1.539926526e-05f, 9.305720409e-06f,
    5.623413252e-06f, 3.398208329e-06f, 2.053525026e-06f, 1.240937761e-06f,
    7.498942093e-07f, 4.531583638e-07f, 2.738419634e-07f, 1.654817100e-07f,
};

// MTP Full-Attention Q/K Gemma RMSNorm + Partial RoPE (rotary_dim=64, theta=1e7) + Q8_64 KV cache store.
// Decouples true sequence rope_pos from contiguous MTP KV cache_pos (since MTP skips prefill).
// Grid: 20 blocks (0..15 = Q heads, 16..19 = K/V heads), Block: 256 threads.
__global__ void full_attn_qknorm_rope_cache_mtp_kernel(
    float*       __restrict__ q_and_gate, // [16, 2, 256]
    float*       __restrict__ k_buf,      // [4, 256]
    const float* __restrict__ v_buf,      // [4, 256]
    const half*  __restrict__ q_norm_w,   // [256]
    const half*  __restrict__ k_norm_w,   // [256]
    int8_t*      __restrict__ k_cache,    // [max_ctx, 4, 256] Q8 (group=64)
    int8_t*      __restrict__ v_cache,    // [max_ctx, 4, 256] Q8 (group=64)
    half*        __restrict__ k_scale,    // [max_ctx, 4, 4]
    half*        __restrict__ v_scale,    // [max_ctx, 4, 4]
    const int32_t* __restrict__ d_pos_pair // [2]: {rope_pos, cache_pos}
) {
    const int rope_pos  = d_pos_pair[0];
    const int cache_pos = d_pos_pair[1];
    const int b = blockIdx.x;
    const int d = threadIdx.x; // 0..255
    __shared__ float ssum[8];
    __shared__ float srot[64];

    const bool is_q = (b < 16);
    float* vec = is_q ? (q_and_gate + b * 512) : (k_buf + (b - 16) * 256);
    const half* nw = is_q ? q_norm_w : k_norm_w;

    float v = vec[d];
    float v2 = warp_reduce_sum(v * v);
    if ((d & 31) == 0) ssum[d >> 5] = v2;
    __syncthreads();
    if (d < 32) {
        float t = (d < 8) ? ssum[d] : 0.0f;
        t = warp_reduce_sum(t);
        if (d == 0) ssum[0] = rsqrtf(t / 256.0f + 1e-6f);
    }
    __syncthreads();

    float normed = v * ssum[0] * (1.0f + __half2float(__ldg(nw + d)));
    if (d < 64) srot[d] = normed;
    __syncthreads();

    if (d < 64) {
        int pair = d & 31;
        float ang = (float)rope_pos * kMtpRopeInvFreq[pair];
        float s, c;
        __sincosf(ang, &s, &c);
        float x0 = srot[pair];
        float x1 = srot[pair + 32];
        normed = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }

    if (is_q) {
        vec[d] = normed;
        return;
    }

    // Per-group (64 dims) symmetric INT8 quantization for MTP K and V
    const int kh = b - 16;
    const float kv = normed;
    const float vv = v_buf[kh * 256 + d];
    float ak = fabsf(kv);
    float av = fabsf(vv);
    #pragma unroll
    for (int off_s = 16; off_s > 0; off_s >>= 1) {
        ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, off_s));
        av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, off_s));
    }
    __syncthreads();
    if ((d & 31) == 0) {
        const int w = d >> 5;
        srot[w]     = ak;
        srot[8 + w] = av;
    }
    __syncthreads();
    const int g = d >> 6; // 0..3
    const float g_ak = fmaxf(srot[g * 2],     srot[g * 2 + 1]);
    const float g_av = fmaxf(srot[8 + g * 2], srot[8 + g * 2 + 1]);
    const float k_sc = fmaxf(g_ak / 127.0f, 1e-8f);
    const float v_sc = fmaxf(g_av / 127.0f, 1e-8f);
    const size_t off = ((size_t)cache_pos * 4 + kh) * 256 + d;
    int qk = __float2int_rn(kv / k_sc);
    int qv = __float2int_rn(vv / v_sc);
    k_cache[off] = static_cast<int8_t>(max(-127, min(127, qk)));
    v_cache[off] = static_cast<int8_t>(max(-127, min(127, qv)));
    if ((d & 63) == 0) {
        const size_t sc_off = ((size_t)cache_pos * 4 + kh) * 4 + g;
        k_scale[sc_off] = __float2half(k_sc);
        v_scale[sc_off] = __float2half(v_sc);
    }
}

// MTP Full-Attention online-softmax decode (GQA 16:4) + sigmoid(gate) + fused Q8 quant.
// Attends over contiguous MTP KV entries [0 .. seq_len - 1].
// Grid: 16 blocks (qh = 0..15), Block: 256 threads (d = 0..255).
__global__ void full_attn_decode_mtp_kernel(
    const float* __restrict__ q_and_gate, // [16, 2, 256]
    const half*  __restrict__ k_cache,    // [max_ctx, 4, 256]
    const half*  __restrict__ v_cache,    // [max_ctx, 4, 256]
    int8_t*      __restrict__ x_q8,       // [4096]
    float*       __restrict__ x_s,        // [4096 / group_size]
    int group_size,                       // 64 or 128
    const int32_t* __restrict__ d_pos_pair // [2]: {rope_pos, cache_pos} -> seq_len = cache_pos + 1
) {
    const int seq_len = d_pos_pair[1] + 1;
    const int qh = blockIdx.x;
    const int d = threadIdx.x; // 0..255
    const int kh = qh >> 2;    // GQA 16:4

    __shared__ float ssum[8];
    const float q_d = q_and_gate[qh * 512 + d];
    const float gate_d = q_and_gate[qh * 512 + 256 + d];
    const float scale = 0.0625f; // 1 / sqrt(256)

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        size_t off = ((size_t)t * 4 + kh) * 256 + d;
        float k_d = __half2float(__ldg(k_cache + off));
        float dot = warp_reduce_sum(q_d * k_d);
        if ((d & 31) == 0) ssum[d >> 5] = dot;
        __syncthreads();
        if (d < 32) {
            float s = (d < 8) ? ssum[d] : 0.0f;
            s = warp_reduce_sum(s);
            if (d == 0) ssum[0] = s * scale;
        }
        __syncthreads();

        float score = ssum[0];
        float m_new = fmaxf(m_max, score);
        float exp_old = expf(m_max - m_new);
        float exp_new = expf(score - m_new);
        float v_d = __half2float(__ldg(v_cache + off));

        acc = acc * exp_old + exp_new * v_d;
        l_sum = l_sum * exp_old + exp_new;
        m_max = m_new;
        __syncthreads();
    }

    float out_val = (acc / l_sum) * (1.0f / (1.0f + expf(-gate_d)));

    float amax = warp_reduce_max(fabsf(out_val));
    if ((d & 31) == 0) ssum[d >> 5] = amax;
    __syncthreads();
    float sc;
    if (group_size == 128) {
        int sub = d >> 7;
        float m = fmaxf(fmaxf(ssum[sub * 4 + 0], ssum[sub * 4 + 1]),
                        fmaxf(ssum[sub * 4 + 2], ssum[sub * 4 + 3]));
        sc = fmaxf(m / 127.0f, 1e-8f);
        if ((d & 127) == 0) x_s[qh * 2 + sub] = sc;
    } else {
        int sub = d >> 6;
        float m = fmaxf(ssum[sub * 2 + 0], ssum[sub * 2 + 1]);
        sc = fmaxf(m / 127.0f, 1e-8f);
        if ((d & 63) == 0) x_s[qh * 4 + sub] = sc;
    }
    int q = __float2int_rn(out_val / sc);
    q = max(-127, min(127, q));
    x_q8[qh * 256 + d] = (int8_t)q;
}
