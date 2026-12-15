#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace magatama {

// Quantize 3 concatenated target hidden-state taps [3 * target_hidden] -> Q8 + scales
// Grid: 1 block, Block: 256 threads.
template <int G>
__global__ void eagle3_concat3_quant_kernel(
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_s,
    int target_hidden
) {
    static_assert(G == 64 || G == 128, "G must be 64 or 128");
    constexpr int GRPS_PER_BLK = 256 / G;
    constexpr int WARPS_PER_GRP = G / 32;

    const int tid = threadIdx.x;
    const int grp_in_blk = tid / G;
    const int lane_in_grp = tid % G;
    const int warp_in_grp = lane_in_grp >> 5;
    __shared__ float smax[GRPS_PER_BLK][WARPS_PER_GRP];

    const float* srcs[3] = { h0, h1, h2 };
    const int s_per_src = target_hidden / G;

    for (int s = 0; s < 3; ++s) {
        const float* src = srcs[s];
        const int dst_off = s * target_hidden;
        const int sc_off  = s * s_per_src;
        for (int base = 0; base < target_hidden; base += 256) {
            const int i = base + tid;
            const float val = src[i];
            float amax = warp_reduce_max(fabsf(val));
            if ((lane_in_grp & 31) == 0) smax[grp_in_blk][warp_in_grp] = amax;
            __syncthreads();
            if (lane_in_grp == 0) {
                float m = smax[grp_in_blk][0];
                #pragma unroll
                for (int k = 1; k < WARPS_PER_GRP; ++k) m = fmaxf(m, smax[grp_in_blk][k]);
                float sc = fmaxf(m / 127.0f, 1e-8f);
                smax[grp_in_blk][0] = sc;
                x_s[sc_off + (base / G) + grp_in_blk] = sc;
            }
            __syncthreads();
            const float sc = smax[grp_in_blk][0];
            int q = __float2int_rn(val / sc);
            q = max(-127, min(127, q));
            x_q8[dst_off + i] = static_cast<int8_t>(q);
            __syncthreads();
        }
    }
}

// Dual RMSNorm + Concat(norm(emb), norm(hid)) -> Q8 [2 * H] + scales [2 * H / G]
// Supports both standard Llama RMSNorm (w) and Gemma RMSNorm (1 + w).
// Grid: 1 block, Block: 256 threads.
template <int G>
__global__ void eagle3_dual_norm_concat_quant_kernel(
    const float* __restrict__ emb,
    const float* __restrict__ hid,
    const half* __restrict__ w_emb,
    const half* __restrict__ w_hid,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_s,
    int H,
    float eps,
    int gemma_norm
) {
    static_assert(G == 64 || G == 128, "G must be 64 or 128");
    constexpr int GRPS_PER_BLK = 256 / G;
    constexpr int WARPS_PER_GRP = G / 32;

    const int tid = threadIdx.x;
    const int grp_in_blk = tid / G;
    const int lane_in_grp = tid % G;
    const int warp_in_grp = lane_in_grp >> 5;

    __shared__ float ssum_e[8];
    __shared__ float ssum_h[8];
    __shared__ float smax[GRPS_PER_BLK][WARPS_PER_GRP];

    float se = 0.0f, sh = 0.0f;
    for (int i = tid; i < H; i += 256) {
        float ve = emb[i];
        float vh = hid[i];
        se += ve * ve;
        sh += vh * vh;
    }
    se = warp_reduce_sum(se);
    sh = warp_reduce_sum(sh);
    if ((tid & 31) == 0) {
        ssum_e[tid >> 5] = se;
        ssum_h[tid >> 5] = sh;
    }
    __syncthreads();
    if (tid < 32) {
        float te = (tid < 8) ? ssum_e[tid] : 0.0f;
        float th = (tid < 8) ? ssum_h[tid] : 0.0f;
        te = warp_reduce_sum(te);
        th = warp_reduce_sum(th);
        if (tid == 0) {
            ssum_e[0] = rsqrtf(te / (float)H + eps);
            ssum_h[0] = rsqrtf(th / (float)H + eps);
        }
    }
    __syncthreads();

    const float inv_e = ssum_e[0];
    const float inv_h = ssum_h[0];
    const float g_off = gemma_norm ? 1.0f : 0.0f;

    // Part 1: emb -> x_q8[0 .. H-1]
    for (int base = 0; base < H; base += 256) {
        const int i = base + tid;
        const float val = emb[i] * inv_e * (g_off + __half2float(__ldg(w_emb + i)));
        float amax = warp_reduce_max(fabsf(val));
        if ((lane_in_grp & 31) == 0) smax[grp_in_blk][warp_in_grp] = amax;
        __syncthreads();
        if (lane_in_grp == 0) {
            float m = smax[grp_in_blk][0];
            #pragma unroll
            for (int k = 1; k < WARPS_PER_GRP; ++k) m = fmaxf(m, smax[grp_in_blk][k]);
            float sc = fmaxf(m / 127.0f, 1e-8f);
            smax[grp_in_blk][0] = sc;
            x_s[(base / G) + grp_in_blk] = sc;
        }
        __syncthreads();
        const float sc = smax[grp_in_blk][0];
        int q = __float2int_rn(val / sc);
        q = max(-127, min(127, q));
        x_q8[i] = static_cast<int8_t>(q);
        __syncthreads();
    }

    // Part 2: hid -> x_q8[H .. 2*H-1]
    const int s_base = H / G;
    for (int base = 0; base < H; base += 256) {
        const int i = base + tid;
        const float val = hid[i] * inv_h * (g_off + __half2float(__ldg(w_hid + i)));
        float amax = warp_reduce_max(fabsf(val));
        if ((lane_in_grp & 31) == 0) smax[grp_in_blk][warp_in_grp] = amax;
        __syncthreads();
        if (lane_in_grp == 0) {
            float m = smax[grp_in_blk][0];
            #pragma unroll
            for (int k = 1; k < WARPS_PER_GRP; ++k) m = fmaxf(m, smax[grp_in_blk][k]);
            float sc = fmaxf(m / 127.0f, 1e-8f);
            smax[grp_in_blk][0] = sc;
            x_s[s_base + (base / G) + grp_in_blk] = sc;
        }
        __syncthreads();
        const float sc = smax[grp_in_blk][0];
        int q = __float2int_rn(val / sc);
        q = max(-127, min(127, q));
        x_q8[H + i] = static_cast<int8_t>(q);
        __syncthreads();
    }
}

// Generic RMSNorm (+ optional residual add) + Q8 quant for arbitrary H (multiple of 256)
// Grid: 1 block, Block: 256 threads.
template <int G>
__global__ void eagle3_rmsnorm_quant_kernel(
    float* __restrict__ x,
    const float* __restrict__ add_src,
    const half* __restrict__ w,
    float* __restrict__ y_fp32,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_s,
    int H,
    float eps,
    int gemma_norm
) {
    static_assert(G == 64 || G == 128, "G must be 64 or 128");
    constexpr int GRPS_PER_BLK = 256 / G;
    constexpr int WARPS_PER_GRP = G / 32;

    const int tid = threadIdx.x;
    const int grp_in_blk = tid / G;
    const int lane_in_grp = tid % G;
    const int warp_in_grp = lane_in_grp >> 5;

    __shared__ float ssum[8];
    __shared__ float smax[GRPS_PER_BLK][WARPS_PER_GRP];

    float s2 = 0.0f;
    for (int i = tid; i < H; i += 256) {
        float v = x[i];
        if (add_src) {
            v += add_src[i];
            x[i] = v;
        }
        s2 += v * v;
    }
    s2 = warp_reduce_sum(s2);
    if ((tid & 31) == 0) ssum[tid >> 5] = s2;
    __syncthreads();
    if (tid < 32) {
        float t = (tid < 8) ? ssum[tid] : 0.0f;
        t = warp_reduce_sum(t);
        if (tid == 0) ssum[0] = rsqrtf(t / (float)H + eps);
    }
    __syncthreads();

    const float inv_rms = ssum[0];
    const float g_off = gemma_norm ? 1.0f : 0.0f;
    for (int base = 0; base < H; base += 256) {
        const int i = base + tid;
        const float val = x[i] * inv_rms * (g_off + __half2float(__ldg(w + i)));
        if (y_fp32) y_fp32[i] = val;
        float amax = warp_reduce_max(fabsf(val));
        if ((lane_in_grp & 31) == 0) smax[grp_in_blk][warp_in_grp] = amax;
        __syncthreads();
        if (lane_in_grp == 0) {
            float m = smax[grp_in_blk][0];
            #pragma unroll
            for (int k = 1; k < WARPS_PER_GRP; ++k) m = fmaxf(m, smax[grp_in_blk][k]);
            float sc = fmaxf(m / 127.0f, 1e-8f);
            smax[grp_in_blk][0] = sc;
            x_s[(base / G) + grp_in_blk] = sc;
        }
        __syncthreads();
        const float sc = smax[grp_in_blk][0];
        int q = __float2int_rn(val / sc);
        q = max(-127, min(127, q));
        x_q8[i] = static_cast<int8_t>(q);
        __syncthreads();
    }
}

// Generic EAGLE-3 Q/K optional RMSNorm + RoPE + Q8_64 KV cache store.
// Grid: num_q_heads + num_kv_heads blocks, Block: head_dim threads (128 or 256).
__global__ void eagle3_qk_rope_cache_kernel(
    float* __restrict__ q_buf,       // [num_q_heads, head_dim]
    float* __restrict__ k_buf,       // [num_kv_heads, head_dim]
    const float* __restrict__ v_buf, // [num_kv_heads, head_dim]
    const half* __restrict__ q_norm_w, // nullable [head_dim]
    const half* __restrict__ k_norm_w, // nullable [head_dim]
    int8_t* __restrict__ k_cache,    // [max_ctx, num_kv_heads, head_dim]
    int8_t* __restrict__ v_cache,    // [max_ctx, num_kv_heads, head_dim]
    half* __restrict__ k_scale,      // [max_ctx, num_kv_heads, head_dim / 64]
    half* __restrict__ v_scale,      // [max_ctx, num_kv_heads, head_dim / 64]
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    const float* __restrict__ inv_freq_table, // [rotary_dim/2] precomputed (Issue #95)
    float eps,
    int gemma_norm,
    const int32_t* __restrict__ d_pos_pair // [2]: {rope_pos, cache_pos}
) {
    const int rope_pos  = d_pos_pair[0];
    const int cache_pos = d_pos_pair[1];
    const int b = blockIdx.x;
    const int d = threadIdx.x; // 0 .. head_dim-1
    const int nwarps = head_dim >> 5;
    __shared__ float ssum[8];
    __shared__ float srot[256];

    const bool is_q = (b < num_q_heads);
    float* vec = is_q ? (q_buf + (size_t)b * head_dim)
                      : (k_buf + (size_t)(b - num_q_heads) * head_dim);
    const half* nw = is_q ? q_norm_w : k_norm_w;

    float val = vec[d];
    if (nw) {
        float v2 = warp_reduce_sum(val * val);
        if ((d & 31) == 0) ssum[d >> 5] = v2;
        __syncthreads();
        if (d < 32) {
            float t = (d < nwarps) ? ssum[d] : 0.0f;
            t = warp_reduce_sum(t);
            if (d == 0) ssum[0] = rsqrtf(t / (float)head_dim + eps);
        }
        __syncthreads();
        const float g_off = gemma_norm ? 1.0f : 0.0f;
        val = val * ssum[0] * (g_off + __half2float(__ldg(nw + d)));
    }

    if (d < rotary_dim) srot[d] = val;
    __syncthreads();
    if (d < rotary_dim) {
        const int half_rot = rotary_dim >> 1;
        const int pair = (d < half_rot) ? d : (d - half_rot);
        const float inv_freq = __ldg(inv_freq_table + pair);
        const float ang = (float)rope_pos * inv_freq;
        float s, c;
        __sincosf(ang, &s, &c);
        const float x0 = srot[pair];
        const float x1 = srot[pair + half_rot];
        val = (d < half_rot) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }

    if (is_q) {
        vec[d] = val;
        return;
    }

    // Per-group (64 dims) symmetric INT8 quantization for K and V
    const int kh = b - num_q_heads;
    const float kv = val;
    const float vv = v_buf[(size_t)kh * head_dim + d];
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
    const int g = d >> 6; // 0 .. (head_dim/64 - 1)
    const int ng = head_dim >> 6;
    const float g_ak = fmaxf(srot[g * 2],     srot[g * 2 + 1]);
    const float g_av = fmaxf(srot[8 + g * 2], srot[8 + g * 2 + 1]);
    const float k_sc = fmaxf(g_ak / 127.0f, 1e-8f);
    const float v_sc = fmaxf(g_av / 127.0f, 1e-8f);
    const size_t off = ((size_t)cache_pos * num_kv_heads + kh) * head_dim + d;
    int qk = __float2int_rn(kv / k_sc);
    int qv = __float2int_rn(vv / v_sc);
    k_cache[off] = static_cast<int8_t>(max(-127, min(127, qk)));
    v_cache[off] = static_cast<int8_t>(max(-127, min(127, qv)));
    if ((d & 63) == 0) {
        const size_t sc_off = ((size_t)cache_pos * num_kv_heads + kh) * ng + g;
        k_scale[sc_off] = __float2half(k_sc);
        v_scale[sc_off] = __float2half(v_sc);
    }
}

// 1-warp/head Q8_64 online-softmax decode + fused Q8 quant for EAGLE-3 (HEAD_DIM = 128 or 256).
// Grid: num_q_heads blocks, Block: 32 threads (0 __syncthreads()).
template <int HEAD_DIM>
__global__ void eagle3_attn_decode_kernel(
    const float* __restrict__ q_buf,    // [num_q_heads, HEAD_DIM]
    const int8_t* __restrict__ k_cache, // [max_ctx, num_kv_heads, HEAD_DIM]
    const int8_t* __restrict__ v_cache, // [max_ctx, num_kv_heads, HEAD_DIM]
    const half* __restrict__ k_scale,   // [max_ctx, num_kv_heads, HEAD_DIM/64]
    const half* __restrict__ v_scale,   // [max_ctx, num_kv_heads, HEAD_DIM/64]
    int8_t* __restrict__ x_q8,          // [num_q_heads * HEAD_DIM]
    float* __restrict__ x_s,            // [num_q_heads * HEAD_DIM / group_size]
    int num_q_heads,
    int num_kv_heads,
    int group_size,
    const int32_t* __restrict__ d_pos_pair // [2]: {rope_pos, cache_pos}
) {
    static_assert(HEAD_DIM == 128 || HEAD_DIM == 256, "HEAD_DIM must be 128 or 256");
    constexpr int NG = HEAD_DIM / 64;
    const int seq_len = d_pos_pair[1] + 1;
    const int qh = blockIdx.x;
    const int lane = threadIdx.x;
    const int kh = qh / (num_q_heads / num_kv_heads);
    const float scale = (HEAD_DIM == 128) ? 0.0883883476f : 0.0625f;

    if constexpr (HEAD_DIM == 128) {
        const int grp = lane >> 4; // 0..1 (16 lanes = 64 dims)
        const float4 qv = __ldg(reinterpret_cast<const float4*>(q_buf + (size_t)qh * 128) + lane);
        float m_max = -1e30f;
        float l_sum = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (int t = 0; t < seq_len; ++t) {
            const size_t base = ((size_t)t * num_kv_heads + kh) * 128;
            const size_t sc_off = ((size_t)t * num_kv_heads + kh) * NG + grp;
            const uint32_t ku = __ldg(reinterpret_cast<const uint32_t*>(k_cache + base) + lane);
            const float k_sc = __half2float(__ldg(k_scale + sc_off));
            const float4 k0 = mgtm_unpack_s8x4_f4(ku);
            float dot = (qv.x * k0.x + qv.y * k0.y + qv.z * k0.z + qv.w * k0.w) * k_sc;
            dot = warp_reduce_sum(dot);
            const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;

            const float m_new = fmaxf(m_max, score);
            const float exp_old = expf(m_max - m_new);
            const float exp_new = expf(score - m_new);

            const uint32_t vu = __ldg(reinterpret_cast<const uint32_t*>(v_cache + base) + lane);
            const float v_sc = __half2float(__ldg(v_scale + sc_off));
            const float ev = exp_new * v_sc;
            const float4 v0 = mgtm_unpack_s8x4_f4(vu);

            a0 = a0 * exp_old + ev * v0.x;
            a1 = a1 * exp_old + ev * v0.y;
            a2 = a2 * exp_old + ev * v0.z;
            a3 = a3 * exp_old + ev * v0.w;
            l_sum = l_sum * exp_old + exp_new;
            m_max = m_new;
        }

        const float inv_l = 1.0f / l_sum;
        const float o0 = a0 * inv_l;
        const float o1 = a1 * inv_l;
        const float o2 = a2 * inv_l;
        const float o3 = a3 * inv_l;

        float amax = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        if (group_size == 128) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        }
        const float sc = fmaxf(amax / 127.0f, 1e-8f);
        if (group_size == 128) {
            if (lane == 0) x_s[qh] = sc;
        } else {
            if ((lane & 15) == 0) x_s[qh * 2 + (lane >> 4)] = sc;
        }
        const float inv_sc = 1.0f / sc;
        char4 c0 = make_char4(
            mgtm_quant_q8_elem(o0, inv_sc), mgtm_quant_q8_elem(o1, inv_sc),
            mgtm_quant_q8_elem(o2, inv_sc), mgtm_quant_q8_elem(o3, inv_sc)
        );
        reinterpret_cast<char4*>(x_q8 + (size_t)qh * 128)[lane] = c0;
    } else {
        const int grp = lane >> 3; // 0..3 (8 lanes = 64 dims)
        const float4* q4 = reinterpret_cast<const float4*>(q_buf + (size_t)qh * 256);
        const float4 qv0 = __ldg(q4 + lane * 2);
        const float4 qv1 = __ldg(q4 + lane * 2 + 1);
        float m_max = -1e30f;
        float l_sum = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        for (int t = 0; t < seq_len; ++t) {
            const size_t base = ((size_t)t * num_kv_heads + kh) * 256;
            const size_t sc_off = ((size_t)t * num_kv_heads + kh) * NG + grp;
            const uint2 ku = __ldg(reinterpret_cast<const uint2*>(k_cache + base) + lane);
            const float k_sc = __half2float(__ldg(k_scale + sc_off));
            const float4 k0 = mgtm_unpack_s8x4_f4(ku.x);
            const float4 k1 = mgtm_unpack_s8x4_f4(ku.y);
            float dot = (qv0.x * k0.x + qv0.y * k0.y + qv0.z * k0.z + qv0.w * k0.w
                       + qv1.x * k1.x + qv1.y * k1.y + qv1.z * k1.z + qv1.w * k1.w) * k_sc;
            dot = warp_reduce_sum(dot);
            const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;

            const float m_new = fmaxf(m_max, score);
            const float exp_old = expf(m_max - m_new);
            const float exp_new = expf(score - m_new);

            const uint2 vu = __ldg(reinterpret_cast<const uint2*>(v_cache + base) + lane);
            const float v_sc = __half2float(__ldg(v_scale + sc_off));
            const float ev = exp_new * v_sc;
            const float4 v0 = mgtm_unpack_s8x4_f4(vu.x);
            const float4 v1 = mgtm_unpack_s8x4_f4(vu.y);

            a0 = a0 * exp_old + ev * v0.x;
            a1 = a1 * exp_old + ev * v0.y;
            a2 = a2 * exp_old + ev * v0.z;
            a3 = a3 * exp_old + ev * v0.w;
            a4 = a4 * exp_old + ev * v1.x;
            a5 = a5 * exp_old + ev * v1.y;
            a6 = a6 * exp_old + ev * v1.z;
            a7 = a7 * exp_old + ev * v1.w;
            l_sum = l_sum * exp_old + exp_new;
            m_max = m_new;
        }

        const float inv_l = 1.0f / l_sum;
        const float o0 = a0 * inv_l, o1 = a1 * inv_l, o2 = a2 * inv_l, o3 = a3 * inv_l;
        const float o4 = a4 * inv_l, o5 = a5 * inv_l, o6 = a6 * inv_l, o7 = a7 * inv_l;

        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3))),
            fmaxf(fmaxf(fabsf(o4), fabsf(o5)), fmaxf(fabsf(o6), fabsf(o7)))
        );
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        if (group_size == 128) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        }
        const float sc = fmaxf(amax / 127.0f, 1e-8f);
        if (group_size == 128) {
            if ((lane & 15) == 0) x_s[qh * 2 + (lane >> 4)] = sc;
        } else {
            if ((lane & 7) == 0) x_s[qh * 4 + (lane >> 3)] = sc;
        }
        const float inv_sc = 1.0f / sc;
        char4 c0 = make_char4(
            mgtm_quant_q8_elem(o0, inv_sc), mgtm_quant_q8_elem(o1, inv_sc),
            mgtm_quant_q8_elem(o2, inv_sc), mgtm_quant_q8_elem(o3, inv_sc)
        );
        char4 c1 = make_char4(
            mgtm_quant_q8_elem(o4, inv_sc), mgtm_quant_q8_elem(o5, inv_sc),
            mgtm_quant_q8_elem(o6, inv_sc), mgtm_quant_q8_elem(o7, inv_sc)
        );
        char4* out4 = reinterpret_cast<char4*>(x_q8 + (size_t)qh * 256);
        out4[lane * 2] = c0;
        out4[lane * 2 + 1] = c1;
    }
}

// Generic SwiGLU + Q8 quant for arbitrary inter_size (multiple of 256).
// Grid: inter_size / 256 blocks, Block: 256 threads.
__global__ void eagle3_swiglu_quant_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_s,
    int group_size
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int tid = threadIdx.x;
    __shared__ float smax[8];

    const float g = gate[idx];
    const float u = up[idx];
    const float val = (g / (1.0f + expf(-g))) * u;

    float amax = warp_reduce_max(fabsf(val));
    if ((tid & 31) == 0) smax[tid >> 5] = amax;
    __syncthreads();

    float sc;
    if (group_size == 128) {
        const int half_id = tid >> 7;
        float m = fmaxf(fmaxf(smax[half_id * 4 + 0], smax[half_id * 4 + 1]),
                        fmaxf(smax[half_id * 4 + 2], smax[half_id * 4 + 3]));
        sc = fmaxf(m / 127.0f, 1e-8f);
        if ((tid & 127) == 0) x_s[blockIdx.x * 2 + half_id] = sc;
    } else {
        const int sub = tid >> 6;
        float m = fmaxf(smax[sub * 2 + 0], smax[sub * 2 + 1]);
        sc = fmaxf(m / 127.0f, 1e-8f);
        if ((tid & 63) == 0) x_s[blockIdx.x * 4 + sub] = sc;
    }
    int q = __float2int_rn(val / sc);
    q = max(-127, min(127, q));
    x_q8[idx] = static_cast<int8_t>(q);
}

// Map draft vocabulary token ID -> target vocabulary token ID via d2t offset table on GPU.
__global__ void eagle3_map_d2t_kernel(
    int32_t* __restrict__ d_tok,
    const int32_t* __restrict__ d2t,
    int draft_vocab_size,
    int target_vocab_size,
    int d2t_absolute = 0
) {
    int32_t d_id = *d_tok;
    if (d_id >= 0 && d_id < draft_vocab_size) {
        int32_t mapped = d2t_absolute ? d2t[d_id] : (d_id + d2t[d_id]);
        if (mapped >= 0 && mapped < target_vocab_size) {
            *d_tok = mapped;
        }
    }
}

// 1-warp/head Q8_64 online-softmax decode for EAGLE-3 Tree Drafting (prefix + masked tree slots).
// d_tree_params: [0]=rope_pos, [1]=cache_pos, [2]=prefix_len, [3]=tree_slot_mask, [4]=num_tree_slots
template <int HEAD_DIM>
__global__ void eagle3_attn_decode_tree_kernel(
    const float* __restrict__ q_buf,    // [num_q_heads, HEAD_DIM]
    const int8_t* __restrict__ k_cache, // [max_ctx, num_kv_heads, HEAD_DIM]
    const int8_t* __restrict__ v_cache, // [max_ctx, num_kv_heads, HEAD_DIM]
    const half* __restrict__ k_scale,   // [max_ctx, num_kv_heads, HEAD_DIM/64]
    const half* __restrict__ v_scale,   // [max_ctx, num_kv_heads, HEAD_DIM/64]
    int8_t* __restrict__ x_q8,          // [num_q_heads * HEAD_DIM]
    float* __restrict__ x_s,            // [num_q_heads * HEAD_DIM / group_size]
    int num_q_heads,
    int num_kv_heads,
    int group_size,
    const int32_t* __restrict__ d_tree_params
) {
    static_assert(HEAD_DIM == 128 || HEAD_DIM == 256, "HEAD_DIM must be 128 or 256");
    constexpr int NG = HEAD_DIM / 64;
    const int prefix_len = d_tree_params[2];
    const uint32_t tree_slot_mask = static_cast<uint32_t>(d_tree_params[3]);
    const int num_tree_slots = d_tree_params[4];
    const int qh = blockIdx.x;
    const int lane = threadIdx.x;
    const int kh = qh / (num_q_heads / num_kv_heads);
    const float scale = (HEAD_DIM == 128) ? 0.0883883476f : 0.0625f;

    if constexpr (HEAD_DIM == 128) {
        const int grp = lane >> 4;
        const float4 qv = __ldg(reinterpret_cast<const float4*>(q_buf + (size_t)qh * 128) + lane);
        float m_max = -1e30f;
        float l_sum = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (int t = 0; t < prefix_len; ++t) {
            const size_t base = ((size_t)t * num_kv_heads + kh) * 128;
            const size_t sc_off = ((size_t)t * num_kv_heads + kh) * NG + grp;
            const uint32_t ku = __ldg(reinterpret_cast<const uint32_t*>(k_cache + base) + lane);
            const float k_sc = __half2float(__ldg(k_scale + sc_off));
            const float4 k0 = mgtm_unpack_s8x4_f4(ku);
            float dot = (qv.x * k0.x + qv.y * k0.y + qv.z * k0.z + qv.w * k0.w) * k_sc;
            dot = warp_reduce_sum(dot);
            const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
            const float m_new = fmaxf(m_max, score);
            const float exp_old = expf(m_max - m_new);
            const float exp_new = expf(score - m_new);
            const uint32_t vu = __ldg(reinterpret_cast<const uint32_t*>(v_cache + base) + lane);
            const float v_sc = __half2float(__ldg(v_scale + sc_off));
            const float ev = exp_new * v_sc;
            const float4 v0 = mgtm_unpack_s8x4_f4(vu);
            a0 = a0 * exp_old + ev * v0.x;
            a1 = a1 * exp_old + ev * v0.y;
            a2 = a2 * exp_old + ev * v0.z;
            a3 = a3 * exp_old + ev * v0.w;
            l_sum = l_sum * exp_old + exp_new;
            m_max = m_new;
        }
        for (int j = 0; j < num_tree_slots; ++j) {
            if (!((tree_slot_mask >> j) & 1u)) continue;
            const int t = prefix_len + j;
            const size_t base = ((size_t)t * num_kv_heads + kh) * 128;
            const size_t sc_off = ((size_t)t * num_kv_heads + kh) * NG + grp;
            const uint32_t ku = __ldg(reinterpret_cast<const uint32_t*>(k_cache + base) + lane);
            const float k_sc = __half2float(__ldg(k_scale + sc_off));
            const float4 k0 = mgtm_unpack_s8x4_f4(ku);
            float dot = (qv.x * k0.x + qv.y * k0.y + qv.z * k0.z + qv.w * k0.w) * k_sc;
            dot = warp_reduce_sum(dot);
            const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
            const float m_new = fmaxf(m_max, score);
            const float exp_old = expf(m_max - m_new);
            const float exp_new = expf(score - m_new);
            const uint32_t vu = __ldg(reinterpret_cast<const uint32_t*>(v_cache + base) + lane);
            const float v_sc = __half2float(__ldg(v_scale + sc_off));
            const float ev = exp_new * v_sc;
            const float4 v0 = mgtm_unpack_s8x4_f4(vu);
            a0 = a0 * exp_old + ev * v0.x;
            a1 = a1 * exp_old + ev * v0.y;
            a2 = a2 * exp_old + ev * v0.z;
            a3 = a3 * exp_old + ev * v0.w;
            l_sum = l_sum * exp_old + exp_new;
            m_max = m_new;
        }

        const float inv_l = 1.0f / l_sum;
        const float o0 = a0 * inv_l, o1 = a1 * inv_l, o2 = a2 * inv_l, o3 = a3 * inv_l;
        float amax = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        if (group_size == 128) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        const float sc = fmaxf(amax / 127.0f, 1e-8f);
        if (group_size == 128) {
            if (lane == 0) x_s[qh] = sc;
        } else {
            if ((lane & 15) == 0) x_s[qh * 2 + (lane >> 4)] = sc;
        }
        const float inv_sc = 1.0f / sc;
        char4 c0 = make_char4(
            mgtm_quant_q8_elem(o0, inv_sc), mgtm_quant_q8_elem(o1, inv_sc),
            mgtm_quant_q8_elem(o2, inv_sc), mgtm_quant_q8_elem(o3, inv_sc)
        );
        reinterpret_cast<char4*>(x_q8 + (size_t)qh * 128)[lane] = c0;
    } else {
        const int grp = lane >> 3;
        const float4* q4 = reinterpret_cast<const float4*>(q_buf + (size_t)qh * 256);
        const float4 qv0 = __ldg(q4 + lane * 2);
        const float4 qv1 = __ldg(q4 + lane * 2 + 1);
        float m_max = -1e30f;
        float l_sum = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        for (int t = 0; t < prefix_len; ++t) {
            const size_t base = ((size_t)t * num_kv_heads + kh) * 256;
            const size_t sc_off = ((size_t)t * num_kv_heads + kh) * NG + grp;
            const uint2 ku = __ldg(reinterpret_cast<const uint2*>(k_cache + base) + lane);
            const float k_sc = __half2float(__ldg(k_scale + sc_off));
            const float4 k0 = mgtm_unpack_s8x4_f4(ku.x);
            const float4 k1 = mgtm_unpack_s8x4_f4(ku.y);
            float dot = (qv0.x * k0.x + qv0.y * k0.y + qv0.z * k0.z + qv0.w * k0.w
                       + qv1.x * k1.x + qv1.y * k1.y + qv1.z * k1.z + qv1.w * k1.w) * k_sc;
            dot = warp_reduce_sum(dot);
            const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
            const float m_new = fmaxf(m_max, score);
            const float exp_old = expf(m_max - m_new);
            const float exp_new = expf(score - m_new);
            const uint2 vu = __ldg(reinterpret_cast<const uint2*>(v_cache + base) + lane);
            const float v_sc = __half2float(__ldg(v_scale + sc_off));
            const float ev = exp_new * v_sc;
            const float4 v0 = mgtm_unpack_s8x4_f4(vu.x);
            const float4 v1 = mgtm_unpack_s8x4_f4(vu.y);
            a0 = a0 * exp_old + ev * v0.x; a1 = a1 * exp_old + ev * v0.y;
            a2 = a2 * exp_old + ev * v0.z; a3 = a3 * exp_old + ev * v0.w;
            a4 = a4 * exp_old + ev * v1.x; a5 = a5 * exp_old + ev * v1.y;
            a6 = a6 * exp_old + ev * v1.z; a7 = a7 * exp_old + ev * v1.w;
            l_sum = l_sum * exp_old + exp_new;
            m_max = m_new;
        }
        for (int j = 0; j < num_tree_slots; ++j) {
            if (!((tree_slot_mask >> j) & 1u)) continue;
            const int t = prefix_len + j;
            const size_t base = ((size_t)t * num_kv_heads + kh) * 256;
            const size_t sc_off = ((size_t)t * num_kv_heads + kh) * NG + grp;
            const uint2 ku = __ldg(reinterpret_cast<const uint2*>(k_cache + base) + lane);
            const float k_sc = __half2float(__ldg(k_scale + sc_off));
            const float4 k0 = mgtm_unpack_s8x4_f4(ku.x);
            const float4 k1 = mgtm_unpack_s8x4_f4(ku.y);
            float dot = (qv0.x * k0.x + qv0.y * k0.y + qv0.z * k0.z + qv0.w * k0.w
                       + qv1.x * k1.x + qv1.y * k1.y + qv1.z * k1.z + qv1.w * k1.w) * k_sc;
            dot = warp_reduce_sum(dot);
            const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
            const float m_new = fmaxf(m_max, score);
            const float exp_old = expf(m_max - m_new);
            const float exp_new = expf(score - m_new);
            const uint2 vu = __ldg(reinterpret_cast<const uint2*>(v_cache + base) + lane);
            const float v_sc = __half2float(__ldg(v_scale + sc_off));
            const float ev = exp_new * v_sc;
            const float4 v0 = mgtm_unpack_s8x4_f4(vu.x);
            const float4 v1 = mgtm_unpack_s8x4_f4(vu.y);
            a0 = a0 * exp_old + ev * v0.x; a1 = a1 * exp_old + ev * v0.y;
            a2 = a2 * exp_old + ev * v0.z; a3 = a3 * exp_old + ev * v0.w;
            a4 = a4 * exp_old + ev * v1.x; a5 = a5 * exp_old + ev * v1.y;
            a6 = a6 * exp_old + ev * v1.z; a7 = a7 * exp_old + ev * v1.w;
            l_sum = l_sum * exp_old + exp_new;
            m_max = m_new;
        }

        const float inv_l = 1.0f / l_sum;
        const float o0 = a0 * inv_l, o1 = a1 * inv_l, o2 = a2 * inv_l, o3 = a3 * inv_l;
        const float o4 = a4 * inv_l, o5 = a5 * inv_l, o6 = a6 * inv_l, o7 = a7 * inv_l;
        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3))),
            fmaxf(fmaxf(fabsf(o4), fabsf(o5)), fmaxf(fabsf(o6), fabsf(o7)))
        );
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        if (group_size == 128) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        const float sc = fmaxf(amax / 127.0f, 1e-8f);
        if (group_size == 128) {
            if ((lane & 15) == 0) x_s[qh * 2 + (lane >> 4)] = sc;
        } else {
            if ((lane & 7) == 0) x_s[qh * 4 + (lane >> 3)] = sc;
        }
        const float inv_sc = 1.0f / sc;
        char4 c0 = make_char4(
            mgtm_quant_q8_elem(o0, inv_sc), mgtm_quant_q8_elem(o1, inv_sc),
            mgtm_quant_q8_elem(o2, inv_sc), mgtm_quant_q8_elem(o3, inv_sc)
        );
        char4 c1 = make_char4(
            mgtm_quant_q8_elem(o4, inv_sc), mgtm_quant_q8_elem(o5, inv_sc),
            mgtm_quant_q8_elem(o6, inv_sc), mgtm_quant_q8_elem(o7, inv_sc)
        );
        char4* out4 = reinterpret_cast<char4*>(x_q8 + (size_t)qh * 256);
        out4[lane * 2] = c0;
        out4[lane * 2 + 1] = c1;
    }
}

// 1-block top-2 argmax over logits[vocab_n] with optional d2t mapping -> out_top2[0..1].
// Grid: 1 block, Block: 256 threads.
__global__ void eagle3_logits_top2_kernel(
    const float* __restrict__ logits,
    int vocab_n,
    const int32_t* __restrict__ d2t,
    int draft_vocab_size,
    int target_vocab_size,
    int32_t* __restrict__ out_top2,
    int d2t_absolute = 0
) {
    const int tid = threadIdx.x;
    __shared__ float sv1[256];
    __shared__ int32_t si1[256];
    __shared__ float sv2[256];
    __shared__ int32_t si2[256];

    float b1 = -1e30f, b2 = -1e30f;
    int32_t i1 = 0, i2 = 1;
    for (int idx = tid; idx < vocab_n; idx += 256) {
        float v = logits[idx];
        if (v > b1) {
            b2 = b1; i2 = i1;
            b1 = v;  i1 = idx;
        } else if (v > b2) {
            b2 = v;  i2 = idx;
        }
    }
    sv1[tid] = b1; si1[tid] = i1;
    sv2[tid] = b2; si2[tid] = i2;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float av1 = sv1[tid], av2 = sv2[tid];
            int32_t ai1 = si1[tid], ai2 = si2[tid];
            float bv1 = sv1[tid + stride], bv2 = sv2[tid + stride];
            int32_t bi1 = si1[tid + stride], bi2 = si2[tid + stride];
            // Merge (a1, a2) and (b1, b2) into top-2
            if (bv1 > av1) {
                av2 = (av1 > bv2) ? av1 : bv2;
                ai2 = (av1 > bv2) ? ai1 : bi2;
                av1 = bv1; ai1 = bi1;
            } else if (bv1 > av2) {
                av2 = bv1; ai2 = bi1;
            }
            sv1[tid] = av1; si1[tid] = ai1;
            sv2[tid] = av2; si2[tid] = ai2;
        }
        __syncthreads();
    }

    if (tid == 0) {
        int32_t t0 = si1[0];
        int32_t t1 = si2[0];
        if (d2t && draft_vocab_size > 0) {
            if (t0 >= 0 && t0 < draft_vocab_size) {
                int32_t m0 = d2t_absolute ? d2t[t0] : (t0 + d2t[t0]);
                if (m0 >= 0 && m0 < target_vocab_size) t0 = m0;
            }
            if (t1 >= 0 && t1 < draft_vocab_size) {
                int32_t m1 = d2t_absolute ? d2t[t1] : (t1 + d2t[t1]);
                if (m1 >= 0 && m1 < target_vocab_size) t1 = m1;
            }
        }
        out_top2[0] = t0;
        out_top2[1] = t1;
    }
}

// Compact EAGLE-3 KV cache slots after tree commit: [base_kv + src_slot[k]] -> [base_kv + k].
// Grid: num_kv_heads blocks, Block: head_dim threads (128 or 256).
__global__ void eagle3_compact_kv_kernel(
    int8_t* __restrict__ k_cache,
    int8_t* __restrict__ v_cache,
    half* __restrict__ k_scale,
    half* __restrict__ v_scale,
    int num_kv_heads,
    int head_dim,
    int base_kv,
    const int32_t* __restrict__ d_src_slots,
    int num_slots
) {
    const int kh = blockIdx.x;
    const int d  = threadIdx.x;
    const int ng = head_dim >> 6;
    for (int k = 0; k < num_slots; ++k) {
        const int src = base_kv + d_src_slots[k];
        const int dst = base_kv + k;
        if (src != dst) {
            const size_t src_off = ((size_t)src * num_kv_heads + kh) * head_dim + d;
            const size_t dst_off = ((size_t)dst * num_kv_heads + kh) * head_dim + d;
            k_cache[dst_off] = k_cache[src_off];
            v_cache[dst_off] = v_cache[src_off];
            if (d < ng) {
                const size_t src_sc = ((size_t)src * num_kv_heads + kh) * ng + d;
                const size_t dst_sc = ((size_t)dst * num_kv_heads + kh) * ng + d;
                k_scale[dst_sc] = k_scale[src_sc];
                v_scale[dst_sc] = v_scale[src_sc];
            }
        }
        __syncthreads();
    }
}

} // namespace magatama
