#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

// Batched (M in {2, 4, 8, 16}) kernels for fast Prefill and Speculative Verify
// (shared by MTP, DFlash, DSpark, and DFly). Zero-spill verified.

template <int G>
__global__ void rmsnorm_gemma_quant_q8_batch_kernel(
    float* __restrict__ x,               // [M, dim]
    const float* __restrict__ add_y,     // [M, dim] or nullptr
    const half* __restrict__ w,          // [dim]
    float* __restrict__ out_fp32,        // [M, dim] or nullptr
    int8_t* __restrict__ x_q8,           // [M, dim]
    float* __restrict__ x_s,             // [M, dim / G]
    int dim
) {
    const int m     = blockIdx.x;
    const int tid   = threadIdx.x; // 0..255
    const int dim4  = dim >> 2;    // in float4 units (dim / 4; multiple of 64 -> warp-uniform)
    const int off4  = m * dim4;
    const int s_off = m * (dim / G);
    __shared__ float ssum[8];

    float4*       x4 = reinterpret_cast<float4*>(x) + off4;
    const float4* y4 = add_y ? (reinterpret_cast<const float4*>(add_y) + off4) : nullptr;
    float4*       o4 = out_fp32 ? (reinterpret_cast<float4*>(out_fp32) + off4) : nullptr;
    char4*        q4 = reinterpret_cast<char4*>(x_q8) + off4;
    const half2*  w2 = reinterpret_cast<const half2*>(w);

    float4 vals[4];
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx4 = k * 256 + tid;
        if (idx4 < dim4) {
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
    }
    sq = warp_reduce_sum(sq);
    if ((tid & 31) == 0) ssum[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float s = (tid < 8) ? ssum[tid] : 0.0f;
        s = warp_reduce_sum(s);
        if (tid == 0) ssum[0] = rsqrtf(s / (float)dim + 1e-6f);
    }
    __syncthreads();
    const float inv_rms = ssum[0];

    // Barrier-free warp/half-warp Q8 quantization (G=128: 32 threads x 4 = 128; G=64: 16 threads x 4 = 64)
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx4 = k * 256 + tid;
        if (idx4 < dim4) {
            float2 w01 = __half22float2(__ldg(w2 + idx4 * 2 + 0));
            float2 w23 = __half22float2(__ldg(w2 + idx4 * 2 + 1));
            float4 v = vals[k];
            v.x = v.x * inv_rms * (1.0f + w01.x);
            v.y = v.y * inv_rms * (1.0f + w01.y);
            v.z = v.z * inv_rms * (1.0f + w23.x);
            v.w = v.w * inv_rms * (1.0f + w23.y);
            if (o4) o4[idx4] = v;

            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            if constexpr (G == 128) {
                // Full-warp butterfly max (all 32 lanes receive exact group max, 0 syncthreads)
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
                // G == 64: half-warp (16 threads x 4 elems = 64)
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
}

__global__ void swiglu_quant_q8_batch_kernel(
    const float* __restrict__ gate, // [M, inter]
    const float* __restrict__ up,   // [M, inter]
    int8_t* __restrict__ x_q8,      // [M, inter]
    float* __restrict__ x_s,        // [M, inter / G]
    int inter,
    int G
) {
    // Grid: dim3((inter + 1023) / 1024, M), Block: 256 threads (float4 -> 1024 elems/block, 0 smem, 0 syncthreads!)
    const int blk    = blockIdx.x;
    const int m      = blockIdx.y;
    const int tid    = threadIdx.x; // 0..255
    const int inter4 = inter >> 2;  // multiple of 64 -> warp-uniform
    const int local4 = blk * 256 + tid;
    if (local4 >= inter4) return;
    const int idx4   = m * inter4 + local4;

    const float4 g4 = reinterpret_cast<const float4*>(gate)[idx4];
    const float4 u4 = reinterpret_cast<const float4*>(up)[idx4];

    float4 v;
    v.x = (g4.x / (1.0f + expf(-g4.x))) * u4.x;
    v.y = (g4.y / (1.0f + expf(-g4.y))) * u4.y;
    v.z = (g4.z / (1.0f + expf(-g4.z))) * u4.z;
    v.w = (g4.w / (1.0f + expf(-g4.w))) * u4.w;

    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    if (G == 128) {
        // 32 threads x 4 elems = 128 elems = 1 warp (0 syncthreads)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        float sc = fmaxf(amax / 127.0f, 1e-8f);
        if ((tid & 31) == 0) x_s[m * (inter >> 7) + blk * 8 + (tid >> 5)] = sc;
        float inv_sc = 1.0f / sc;
        char4 out_q;
        out_q.x = (signed char)max(-127, min(127, __float2int_rn(v.x * inv_sc)));
        out_q.y = (signed char)max(-127, min(127, __float2int_rn(v.y * inv_sc)));
        out_q.z = (signed char)max(-127, min(127, __float2int_rn(v.z * inv_sc)));
        out_q.w = (signed char)max(-127, min(127, __float2int_rn(v.w * inv_sc)));
        reinterpret_cast<char4*>(x_q8)[idx4] = out_q;
    } else {
        // G == 64: 16 threads x 4 elems = 64 elems = half-warp (0 syncthreads)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        float sc = fmaxf(amax / 127.0f, 1e-8f);
        if ((tid & 15) == 0) x_s[m * (inter >> 6) + blk * 16 + (tid >> 4)] = sc;
        float inv_sc = 1.0f / sc;
        char4 out_q;
        out_q.x = (signed char)max(-127, min(127, __float2int_rn(v.x * inv_sc)));
        out_q.y = (signed char)max(-127, min(127, __float2int_rn(v.y * inv_sc)));
        out_q.z = (signed char)max(-127, min(127, __float2int_rn(v.z * inv_sc)));
        out_q.w = (signed char)max(-127, min(127, __float2int_rn(v.w * inv_sc)));
        reinterpret_cast<char4*>(x_q8)[idx4] = out_q;
    }
}

__global__ void fp16_matvec_ab_batch_kernel(
    const half* __restrict__ Wa,
    const half* __restrict__ Wb,
    const float* __restrict__ x, // [M, K]
    float* __restrict__ ya,      // [M, N]
    float* __restrict__ yb,      // [M, N]
    float* __restrict__ ya_save, // optional [M, N] for fast DeltaNet rollback
    float* __restrict__ yb_save, // optional [M, N] for fast DeltaNet rollback
    int N,
    int K
) {
    const int row = blockIdx.x;
    const int m = blockIdx.y;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const half* wa_row = Wa + (size_t)row * K;
    const half* wb_row = Wb + (size_t)row * K;
    const float* xm = x + (size_t)m * K;
    float acc_a = 0.0f;
    float acc_b = 0.0f;
    #pragma unroll 4
    for (int k = lane; k < K; k += 32) {
        float xv = __ldg(xm + k);
        acc_a = fmaf(__half2float(__ldg(wa_row + k)), xv, acc_a);
        acc_b = fmaf(__half2float(__ldg(wb_row + k)), xv, acc_b);
    }
    acc_a = warp_reduce_sum(acc_a);
    acc_b = warp_reduce_sum(acc_b);
    if (lane == 0) {
        ya[m * N + row] = acc_a;
        yb[m * N + row] = acc_b;
        if (ya_save) ya_save[m * N + row] = acc_a;
        if (yb_save) yb_save[m * N + row] = acc_b;
    }
}

// Issue #178 + Prefill M<=64: Parallelize 4-tap conv1d + SiLU over (channel, t) in tiles of 16.
// Launch with <<<channels/256, 256>>> for M==1, or <<<channels/16, dim3(16, min(M, 16))>>> for 1 < M <= 64.
__global__ void deltanet_conv_silu_batch_kernel(
    float* __restrict__ qkv,           // [M, 8192]
    const half* __restrict__ conv_w,   // [8192, 4]
    float* const* __restrict__ d_dn_ptrs, // [4]: ssm_in, ssm_out, conv_in, conv_out
    int lin_idx,
    float* __restrict__ raw_qkv_save,  // optional [M, 8192] FP32 for bit-exact rollback
    int channels,
    int M
) {
    const int lc = threadIdx.x;
    const int lt = threadIdx.y;
    const int c  = blockIdx.x * blockDim.x + lc;
    if (c >= channels) return;
    const size_t layer_off = (size_t)lin_idx * ((size_t)channels * 4);
    float*       st_in  = d_dn_ptrs[2] + layer_off + (size_t)c * 4;
    float*       st_out = d_dn_ptrs[3] + layer_off + (size_t)c * 4;
    const half* cw = conv_w + c * 4;
    const float w0 = __half2float(__ldg(cw + 0));
    const float w1 = __half2float(__ldg(cw + 1));
    const float w2 = __half2float(__ldg(cw + 2));
    const float w3 = __half2float(__ldg(cw + 3));
    if (M == 1) {
        const float s0 = st_in[1], s1 = st_in[2], s2 = st_in[3];
        const float s3 = qkv[c];
        if (raw_qkv_save) raw_qkv_save[c] = s3;
        const float v = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
        qkv[c] = v / (1.0f + expf(-v));
        st_out[0] = s0; st_out[1] = s1; st_out[2] = s2; st_out[3] = s3;
        return;
    }
    __shared__ float sh_qkv[19][16];
    if (lt == 0) {
        sh_qkv[0][lc] = st_in[1];
        sh_qkv[1][lc] = st_in[2];
        sh_qkv[2][lc] = st_in[3];
    }
    const bool ckpt_m0 = (st_in != st_out);
    for (int t0 = 0; t0 < M; t0 += 16) {
        const int t = t0 + lt;
        const bool active = (t < M);
        float raw_val = 0.0f;
        if (active) {
            raw_val = qkv[(size_t)t * channels + c];
            sh_qkv[3 + lt][lc] = raw_val;
            if (raw_qkv_save) raw_qkv_save[(size_t)t * channels + c] = raw_val;
        }
        __syncthreads();
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        if (active) {
            s0 = sh_qkv[lt + 0][lc];
            s1 = sh_qkv[lt + 1][lc];
            s2 = sh_qkv[lt + 2][lc];
            const float v = s0 * w0 + s1 * w1 + s2 * w2 + raw_val * w3;
            qkv[(size_t)t * channels + c] = v / (1.0f + expf(-v));
        }
        __syncthreads();
        if (t == 0 && ckpt_m0) {
            st_in[0] = s0; st_in[1] = s1; st_in[2] = s2; st_in[3] = raw_val;
        }
        if (t == M - 1) {
            st_out[0] = s0; st_out[1] = s1; st_out[2] = s2; st_out[3] = raw_val;
        }
        if (t0 + 16 < M) {
            if (lt < 3) {
                sh_qkv[lt][lc] = sh_qkv[16 + lt][lc];
            }
            __syncthreads();
        }
    }
}

// Fast DeltaNet-only rollback kernels (bit-exact FP32; reads untouched ping-pong snapshot -> writes active bank)
__global__ void deltanet_conv_silu_replay_kernel(
    const float*   __restrict__ raw_qkv,    // [accepted, 8192]
    float*         __restrict__ qkv_out,    // [accepted, 8192]
    const half*    __restrict__ conv_w,     // [8192, 4]
    float* const*  __restrict__ d_dn_ptrs,  // [4]: ssm_in, ssm_out, conv_in, conv_out
    int lin_idx,
    int channels,
    const int32_t* __restrict__ d_accepted
) {
    const int accepted = *d_accepted;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const size_t layer_off = (size_t)lin_idx * ((size_t)channels * 4);
    const float* st_in  = d_dn_ptrs[2] + layer_off + (size_t)c * 4;
    float*       st_out = d_dn_ptrs[3] + layer_off + (size_t)c * 4;
    float s0 = st_in[0], s1 = st_in[1], s2 = st_in[2], s3 = st_in[3];
    const half* cw = conv_w + c * 4;
    const float w0 = __half2float(__ldg(cw + 0));
    const float w1 = __half2float(__ldg(cw + 1));
    const float w2 = __half2float(__ldg(cw + 2));
    const float w3 = __half2float(__ldg(cw + 3));
    for (int t = 0; t < accepted; ++t) {
        s0 = s1; s1 = s2; s2 = s3;
        s3 = raw_qkv[t * channels + c];
        float v = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
        qkv_out[t * channels + c] = v / (1.0f + expf(-v));
    }
    st_out[0] = s0; st_out[1] = s1; st_out[2] = s2; st_out[3] = s3;
}

__global__ __launch_bounds__(512, 2)
void deltanet_ssm_replay_only_kernel(
    const float*   __restrict__ qkv,       // [accepted, 8192]
    const float*   __restrict__ a,         // [accepted, 32]
    const float*   __restrict__ b,         // [accepted, 32]
    const float*   __restrict__ A_log,     // [32]
    const float*   __restrict__ dt_bias,   // [32]
    float* const*  __restrict__ d_dn_ptrs, // [4]: ssm_in, ssm_out, conv_in, conv_out
    int lin_idx,
    const int32_t* __restrict__ d_accepted
) {
    const int accepted = *d_accepted;
    if (accepted <= 0) return;
    const int h      = blockIdx.x;
    const int tid    = threadIdx.x; // 0..511
    const int j      = tid & 127;   // col 0..127
    const int p      = tid >> 7;    // row-quarter 0..3
    const int i_base = p * 32;

    __shared__ float sk[128];
    __shared__ float s_vpart[4][128];
    __shared__ float sbuf[4];
    __shared__ float s_meta[2]; // [0]=exp_A, [1]=dt_bias (saves 2 regs/thread on sm_61)

    if (tid == 0) {
        s_meta[0] = expf(A_log[h]);
        s_meta[1] = dt_bias[h];
    }

    float sr[32];
    {
        const half* Sh_in = reinterpret_cast<const half*>(d_dn_ptrs[0]) + (size_t)lin_idx * (32ULL * 16384) + (size_t)h * 16384;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            sr[r] = __half2float(Sh_in[(i_base + r) * 128 + j]);
        }
    }
    __syncthreads();

    for (int t = 0; t < accepted; ++t) {
        const float* qkv_t = qkv + (size_t)t * 8192;
        float kv = 0.0f;
        if (p == 0) {
            kv = qkv_t[2048 + (h >> 1) * 128 + j];
            float k2 = warp_reduce_sum(kv * kv);
            if ((j & 31) == 0) sbuf[j >> 5] = k2;
        }
        __syncthreads();
        if (p == 0) {
            float k_inv = rsqrtf((sbuf[0] + sbuf[1]) + (sbuf[2] + sbuf[3]) + 1e-6f);
            sk[j] = kv * k_inv;
        }
        __syncthreads();

        float ab = a[t * 32 + h] + s_meta[1];
        float sp = (ab > 20.0f) ? ab : log1pf(expf(ab));
        float alpha = expf(-s_meta[0] * sp);
        float beta  = 1.0f / (1.0f + expf(-b[t * 32 + h]));

        float v_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            v_part = fmaf(sr[r], sk[i_base + r], v_part);
        }
        s_vpart[p][j] = v_part;
        __syncthreads();

        float v_pred = ((s_vpart[0][j] + s_vpart[1][j]) + (s_vpart[2][j] + s_vpart[3][j])) * alpha;
        float vh     = qkv_t[4096 + h * 128 + j];
        float delta  = beta * (vh - v_pred);

        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            sr[r] = fmaf(sk[i_base + r], delta, alpha * sr[r]);
        }
        __syncthreads();
    }

    {
        half* Sh_out = reinterpret_cast<half*>(d_dn_ptrs[1]) + (size_t)lin_idx * (32ULL * 16384) + (size_t)h * 16384;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            Sh_out[(i_base + r) * 128 + j] = __float2half_rn(sr[r]);
        }
    }
}


__global__ __launch_bounds__(512, 2)
void deltanet_recurrence_gated_norm_batch_kernel(
    const float* __restrict__ qkv,       // [M, 8192]
    const float* __restrict__ z,         // [M, 4096]
    const float* __restrict__ a,         // [M, 32]
    const float* __restrict__ b,         // [M, 32]
    const float* __restrict__ A_log,     // [32]
    const float* __restrict__ dt_bias,   // [32]
    const float* __restrict__ lin_norm,  // [128]
    float* const* __restrict__ d_dn_ptrs, // [4]: ssm_in, ssm_out, conv_in, conv_out
    int lin_idx,
    int8_t* __restrict__ x_q8,           // [M, 4096]
    float* __restrict__ x_s,             // [M, 4096 / group_size]
    int group_size,                      // 64 or 128
    int M
) {
    const int h      = blockIdx.x;
    const int tid    = threadIdx.x; // 0..511
    const int j      = tid & 127;   // col 0..127
    const int p      = tid >> 7;    // row-quarter 0..3
    const int i_base = p * 32;

    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float s_vpart[4][128];
    __shared__ float s_opart[4][128];
    __shared__ float sbuf_q[4];
    __shared__ float sbuf_k[4];
    __shared__ float s_meta[4]; // [0]=exp_A, [1]=dt_bias, [2]=alpha, [3]=beta (0 spill on sm_75)

    if (tid == 0) {
        s_meta[0] = expf(A_log[h]);
        s_meta[1] = dt_bias[h];
    }

    // Load 128x128 FP16 recurrent state ONCE into FP32 registers (32 regs/thread, 0 DRAM traffic inside M loop!)
    float sr[32];
    {
        const half* Sh_in = reinterpret_cast<const half*>(d_dn_ptrs[0]) + (size_t)lin_idx * (32ULL * 16384) + (size_t)h * 16384;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            sr[r] = __half2float(Sh_in[(i_base + r) * 128 + j]);
        }
    }
    __syncthreads();

    for (int t = 0; t < M; ++t) {
        const float* qkv_t = qkv + (size_t)t * 8192;
        // Warp-parallel Q norm (p==0), K norm (p==1), and alpha/beta (p==2, j==0) in 1 barrier!
        float qv = 0.0f, kv = 0.0f;
        if (p == 0) {
            qv = qkv_t[(h >> 1) * 128 + j];
            float q2 = warp_reduce_sum(qv * qv);
            if ((j & 31) == 0) sbuf_q[j >> 5] = q2;
        } else if (p == 1) {
            kv = qkv_t[2048 + (h >> 1) * 128 + j];
            float k2 = warp_reduce_sum(kv * kv);
            if ((j & 31) == 0) sbuf_k[j >> 5] = k2;
        } else if (p == 2 && j == 0) {
            float ab = a[t * 32 + h] + s_meta[1];
            float sp = (ab > 20.0f) ? ab : log1pf(expf(ab));
            s_meta[2] = expf(-s_meta[0] * sp);
            s_meta[3] = 1.0f / (1.0f + expf(-b[t * 32 + h]));
        }
        __syncthreads();
        if (p == 0) {
            float q_inv = rsqrtf((sbuf_q[0] + sbuf_q[1]) + (sbuf_q[2] + sbuf_q[3]) + 1e-6f) * 0.08838834764831845f;
            sq[j] = qv * q_inv;
        } else if (p == 1) {
            float k_inv = rsqrtf((sbuf_k[0] + sbuf_k[1]) + (sbuf_k[2] + sbuf_k[3]) + 1e-6f);
            sk[j] = kv * k_inv;
        }
        __syncthreads();

        float v_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            v_part = fmaf(sr[r], sk[i_base + r], v_part);
        }
        s_vpart[p][j] = v_part;
        __syncthreads();

        const float alpha = s_meta[2];
        float v_pred = ((s_vpart[0][j] + s_vpart[1][j]) + (s_vpart[2][j] + s_vpart[3][j])) * alpha;
        float vh     = qkv_t[4096 + h * 128 + j];
        float delta  = s_meta[3] * (vh - v_pred);

        float o_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            sr[r]  = fmaf(sk[i_base + r], delta, alpha * sr[r]);
            o_part = fmaf(sr[r], sq[i_base + r], o_part);
        }
        if (t == 0 && M > 1 && d_dn_ptrs[0] != d_dn_ptrs[1]) {
            // Issue #70: Zero-replay per-position checkpointing (save post-m0 SSM state into in_bank)
            half* Sh_ckpt = reinterpret_cast<half*>(d_dn_ptrs[0]) + (size_t)lin_idx * (32ULL * 16384) + (size_t)h * 16384;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                Sh_ckpt[(i_base + r) * 128 + j] = __float2half_rn(sr[r]);
            }
        }
        s_opart[p][j] = o_part;
        __syncthreads();

        float out_j = 0.0f;
        if (p == 0) {
            out_j = (s_opart[0][j] + s_opart[1][j]) + (s_opart[2][j] + s_opart[3][j]);
            float o2 = warp_reduce_sum(out_j * out_j);
            if ((j & 31) == 0) sbuf_q[j >> 5] = o2;
        }
        __syncthreads();

        float val = 0.0f;
        if (p == 0) {
            float o_inv = rsqrtf(((sbuf_q[0] + sbuf_q[1]) + (sbuf_q[2] + sbuf_q[3])) / 128.0f + 1e-6f);
            float zv = z[t * 4096 + h * 128 + j];
            float silu_z = zv / (1.0f + expf(-zv));
            val = (out_j * o_inv * lin_norm[j]) * silu_z;

            float amax = warp_reduce_max(fabsf(val));
            if ((j & 31) == 0) sbuf_k[j >> 5] = amax;
        }
        __syncthreads();

        if (p == 0) {
            const int ng = 4096 / group_size;
            float sc;
            if (group_size == 128) {
                float mx = fmaxf(fmaxf(sbuf_k[0], sbuf_k[1]), fmaxf(sbuf_k[2], sbuf_k[3]));
                sc = fmaxf(mx / 127.0f, 1e-8f);
                if (j == 0) x_s[t * ng + h] = sc;
            } else {
                int half_id = j >> 6;
                float mx = fmaxf(sbuf_k[half_id * 2], sbuf_k[half_id * 2 + 1]);
                sc = fmaxf(mx / 127.0f, 1e-8f);
                if ((j & 63) == 0) x_s[t * ng + h * 2 + half_id] = sc;
            }
            int q = __float2int_rn(val / sc);
            q = max(-127, min(127, q));
            x_q8[t * 4096 + h * 128 + j] = (int8_t)q;
        }
        __syncthreads();
    }

    // Store updated 128x128 FP32 recurrent state ONCE back to GDDR6 (target ping-pong bank)
    {
        half* Sh_out = reinterpret_cast<half*>(d_dn_ptrs[1]) + (size_t)lin_idx * (32ULL * 16384) + (size_t)h * 16384;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            Sh_out[(i_base + r) * 128 + j] = __float2half_rn(sr[r]);
        }
    }
}

__global__ void full_attn_qknorm_rope_cache_batch_kernel(
    float* __restrict__ q_and_gate,  // [M, 16, 2, 256]
    float* __restrict__ k_buf,       // [M, 4, 256]
    const float* __restrict__ v_buf, // [M, 4, 256]
    const half* __restrict__ q_norm_w,
    const half* __restrict__ k_norm_w,
    int8_t* __restrict__ k_cache,    // [max_ctx, 4, 256] Q8 (group=64)
    int8_t* __restrict__ v_cache,    // [max_ctx, 4, 256] Q8 (group=64)
    half* __restrict__ k_scale,      // [max_ctx, 4, 4]
    half* __restrict__ v_scale,      // [max_ctx, 4, 4]
    const int32_t* __restrict__ d_pos
) {
    const int b = blockIdx.x;
    const int m = blockIdx.y;
    const int pos = (*d_pos) + m;
    const int d = threadIdx.x; // 0..255
    __shared__ float ssum[8];
    __shared__ float srot[64];

    const bool is_q = (b < 16);
    float* vec = is_q ? (q_and_gate + (size_t)m * 8192 + b * 512)
                      : (k_buf + (size_t)m * 1024 + (b - 16) * 256);
    const half* nw = is_q ? q_norm_w : k_norm_w;

    float v = vec[d];
    float v2 = warp_reduce_sum(v * v);
    if ((d & 31) == 0) ssum[d >> 5] = v2;
    __syncthreads();
    if (d < 32) {
        float s = (d < 8) ? ssum[d] : 0.0f;
        s = warp_reduce_sum(s);
        if (d == 0) ssum[0] = rsqrtf(s / 256.0f + 1e-6f);
    }
    __syncthreads();
    float normed = v * ssum[0] * (1.0f + __half2float(__ldg(nw + d)));

    if (d < 64) srot[d] = normed;
    __syncthreads();
    if (d < 64) {
        int pair = d & 31;
        float freq = expf((-2.0f / 64.0f * 16.11809565095832f) * (float)pair);
        float ang = (float)pos * freq;
        float c = cosf(ang);
        float s = sinf(ang);
        float x0 = srot[pair];
        float x1 = srot[pair + 32];
        normed = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }

    if (is_q) {
        vec[d] = normed;
        return;
    }

    // Per-group (64 dims) symmetric INT8 quantization for K and V
    const int kh = b - 16;
    const float kv = normed;
    const float vv = v_buf[(size_t)m * 1024 + kh * 256 + d];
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
    const size_t off = ((size_t)pos * 4 + kh) * 256 + d;
    int qk = __float2int_rn(kv / k_sc);
    int qv = __float2int_rn(vv / v_sc);
    k_cache[off] = static_cast<int8_t>(max(-127, min(127, qk)));
    v_cache[off] = static_cast<int8_t>(max(-127, min(127, qv)));
    if ((d & 63) == 0) {
        const size_t sc_off = ((size_t)pos * 4 + kh) * 4 + g;
        k_scale[sc_off] = __float2half(k_sc);
        v_scale[sc_off] = __float2half(v_sc);
    }
}

__device__ __forceinline__ float2 mgtm_unpack_half2_u32(uint32_t bits) {
    half2 h2 = __halves2half2(
        __ushort_as_half(static_cast<unsigned short>(bits & 0xFFFFu)),
        __ushort_as_half(static_cast<unsigned short>(bits >> 16))
    );
    return __half22float2(h2);
}

__device__ __forceinline__ float4 mgtm_unpack_s8x4_f4(uint32_t bits) {
    int32_t w = static_cast<int32_t>(bits);
    return make_float4(
        static_cast<float>((w << 24) >> 24),
        static_cast<float>((w << 16) >> 24),
        static_cast<float>((w <<  8) >> 24),
        static_cast<float>( w        >> 24)
    );
}

__device__ __forceinline__ int8_t mgtm_quant_q8_elem(float v, float inv_sc) {
    int q = __float2int_rn(v * inv_sc);
    q = max(-127, min(127, q));
    return static_cast<int8_t>(q);
}

// Vectorized 64-bit (uint2 = 8 int8s/lane) Q8_64 Full Attention batched decode
// Grid: dim3(16, M), Block: 32 threads (1 warp -> 0 __syncthreads() in KV loop)
__global__ void full_attn_decode_batch_kernel(
    const float* __restrict__ q_and_gate, // [M, 16, 2, 256]
    const int8_t* __restrict__ k_cache,   // [max_ctx, 4, 256] Q8 (256B aligned per head)
    const int8_t* __restrict__ v_cache,   // [max_ctx, 4, 256] Q8 (256B aligned per head)
    const half* __restrict__ k_scale,     // [max_ctx, 4, 4]
    const half* __restrict__ v_scale,     // [max_ctx, 4, 4]
    int8_t* __restrict__ x_q8,            // [M, 4096]
    float* __restrict__ x_s,              // [M, 4096 / group_size]
    int group_size,
    const int32_t* __restrict__ d_pos
) {
    const int qh = blockIdx.x;
    const int m = blockIdx.y;
    const int seq_len = (*d_pos) + m + 1;
    const int lane = threadIdx.x; // 0..31 -> 8 contiguous dims per lane
    const int grp = lane >> 3;    // 0..3 (group of 64 dims)
    const int kh = qh >> 2;
    const int ng = 4096 / group_size;

    const float4* qg4 = reinterpret_cast<const float4*>(q_and_gate + (size_t)m * 8192 + qh * 512);
    const float4 qv0 = __ldg(qg4 + lane * 2);
    const float4 qv1 = __ldg(qg4 + lane * 2 + 1);
    const float scale = 0.0625f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        const size_t base = ((size_t)t * 4 + kh) * 256;
        const size_t sc_off = ((size_t)t * 4 + kh) * 4 + grp;
        const uint2 ku = __ldg(reinterpret_cast<const uint2*>(k_cache + base) + lane);
        const float k_sc = __half2float(__ldg(k_scale + sc_off));
        const float4 k0 = mgtm_unpack_s8x4_f4(ku.x);
        const float4 k1 = mgtm_unpack_s8x4_f4(ku.y);

        float dot = (qv0.x * k0.x + qv0.y * k0.y + qv0.z * k0.z + qv0.w * k0.w
                   + qv1.x * k1.x + qv1.y * k1.y + qv1.z * k1.z + qv1.w * k1.w) * k_sc;
        dot = warp_reduce_sum(dot);
        float score = __shfl_sync(0xffffffffu, dot, 0) * scale;

        float m_new = fmaxf(m_max, score);
        float exp_old = expf(m_max - m_new);
        float exp_new = expf(score - m_new);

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
    const float4 gv0 = __ldg(qg4 + 64 + lane * 2);
    const float4 gv1 = __ldg(qg4 + 64 + lane * 2 + 1);
    float o0 = (a0 * inv_l) / (1.0f + expf(-gv0.x));
    float o1 = (a1 * inv_l) / (1.0f + expf(-gv0.y));
    float o2 = (a2 * inv_l) / (1.0f + expf(-gv0.z));
    float o3 = (a3 * inv_l) / (1.0f + expf(-gv0.w));
    float o4 = (a4 * inv_l) / (1.0f + expf(-gv1.x));
    float o5 = (a5 * inv_l) / (1.0f + expf(-gv1.y));
    float o6 = (a6 * inv_l) / (1.0f + expf(-gv1.z));
    float o7 = (a7 * inv_l) / (1.0f + expf(-gv1.w));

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
        if ((lane & 15) == 0) x_s[m * ng + qh * 2 + (lane >> 4)] = sc;
    } else {
        if ((lane & 7) == 0) x_s[m * ng + qh * 4 + (lane >> 3)] = sc;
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
    char4* out4 = reinterpret_cast<char4*>(x_q8 + m * 4096 + qh * 256);
    out4[lane * 2] = c0;
    out4[lane * 2 + 1] = c1;
}

// Issue #177: GQA KV4-Sharing + Dynamic Split-K Batch Full Attention Stage 1
// M_TILE=4 (M>=4): 512 threads = 16 warps (4 Q-heads x 4 tokens), TK=16 -> 8.5 KiB SMEM, 0-byte spill.
// M_TILE=2 (M==2): 256 threads =  8 warps (4 Q-heads x 2 tokens), TK=8  -> 4.25 KiB SMEM, 0-byte spill.
// Grid: dim3(4, M / M_TILE, FA_BATCH_SPLIT_K) where FA_BATCH_SPLIT_K = (M >= 32) ? 2 : 4.
template <int M_TILE>
__global__ __launch_bounds__((M_TILE == 4) ? 512 : 256, 2)
void full_attn_decode_batch_gqa_splitk_kernel(
    const float*  __restrict__ q_and_gate, // [M, 16, 2, 256]
    const int8_t* __restrict__ k_cache,    // [max_ctx, 4, 256] Q8
    const int8_t* __restrict__ v_cache,    // [max_ctx, 4, 256] Q8
    const half*   __restrict__ k_scale,    // [max_ctx, 4, 4]
    const half*   __restrict__ v_scale,    // [max_ctx, 4, 4]
    float*        __restrict__ part_o,     // [M * 16 * num_splits, 256]
    float*        __restrict__ part_ml,    // [M * 16 * num_splits, 2]
    const int32_t* __restrict__ d_pos
) {
    static_assert(M_TILE == 2 || M_TILE == 4, "M_TILE must be 2 or 4");
    constexpr int TK = (M_TILE == 4) ? 16 : 8;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 3;
    const int kh      = blockIdx.x;
    const int m_base  = blockIdx.y * M_TILE;
    const int sp      = blockIdx.z;
    const int nsp     = gridDim.z;

    const int q_local = warp_id & 3;
    const int m_local = warp_id >> 2;
    const int qh      = kh * 4 + q_local;
    const int m       = m_base + m_local;

    const int pos0      = *d_pos;
    const int seq_len_m = pos0 + m + 1;
    const int max_seq   = pos0 + m_base + M_TILE;
    const int slot      = (m * 16 + qh) * nsp + sp;

    // CUDA-Graph-safe dynamic Split-K: for max_seq < 256, sp==0 runs all [0, max_seq) bit-exact
    int t_start, t_end;
    if (max_seq < 256) {
        t_start = (sp == 0) ? 0 : max_seq;
        t_end   = max_seq;
    } else {
        const int chunk = (max_seq + nsp - 1) / nsp;
        t_start = sp * chunk;
        t_end   = min(max_seq, t_start + chunk);
    }

    if (t_start >= t_end) {
        if (lane == 0) {
            part_ml[(size_t)slot * 2]     = -1e30f;
            part_ml[(size_t)slot * 2 + 1] = 0.0f;
        }
        return;
    }

    __shared__ uint2 s_k[TK][32];
    __shared__ uint2 s_v[TK][32];
    __shared__ float s_ks[TK][4];
    __shared__ float s_vs[TK][4];

    const float4* qg4 = reinterpret_cast<const float4*>(q_and_gate + (size_t)m * 8192 + qh * 512);
    const float4 qv0 = __ldg(qg4 + lane * 2);
    const float4 qv1 = __ldg(qg4 + lane * 2 + 1);
    const float scale = 0.0625f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int t_tile = t_start; t_tile < t_end; t_tile += TK) {
        const int t_load = t_tile + warp_id;
        if (t_load < t_end) {
            const size_t base = ((size_t)t_load * 4 + kh) * 256;
            s_k[warp_id][lane] = __ldg(reinterpret_cast<const uint2*>(k_cache + base) + lane);
            s_v[warp_id][lane] = __ldg(reinterpret_cast<const uint2*>(v_cache + base) + lane);
            if (lane < 4) {
                const size_t sc_off = ((size_t)t_load * 4 + kh) * 4 + lane;
                s_ks[warp_id][lane] = __half2float(__ldg(k_scale + sc_off));
                s_vs[warp_id][lane] = __half2float(__ldg(v_scale + sc_off));
            }
        }
        __syncthreads();

        const int tile_len = min(TK, t_end - t_tile);
        for (int k_idx = 0; k_idx < tile_len; ++k_idx) {
            if (t_tile + k_idx >= seq_len_m) break;
            const uint2 ku = s_k[k_idx][lane];
            const float k_sc = s_ks[k_idx][grp];
            const float4 k0 = mgtm_unpack_s8x4_f4(ku.x);
            const float4 k1 = mgtm_unpack_s8x4_f4(ku.y);

            float dot = (qv0.x * k0.x + qv0.y * k0.y + qv0.z * k0.z + qv0.w * k0.w
                       + qv1.x * k1.x + qv1.y * k1.y + qv1.z * k1.z + qv1.w * k1.w) * k_sc;
            dot = warp_reduce_sum(dot);
            const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;

            const float m_new = fmaxf(m_max, score);
            const float exp_old = expf(m_max - m_new);
            const float exp_new = expf(score - m_new);

            const uint2 vu = s_v[k_idx][lane];
            const float v_sc = s_vs[k_idx][grp];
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
        __syncthreads();
    }

    float4* po4 = reinterpret_cast<float4*>(part_o + (size_t)slot * 256);
    po4[lane * 2]     = make_float4(a0, a1, a2, a3);
    po4[lane * 2 + 1] = make_float4(a4, a5, a6, a7);
    if (lane == 0) {
        part_ml[(size_t)slot * 2]     = (l_sum > 0.0f) ? m_max : -1e30f;
        part_ml[(size_t)slot * 2 + 1] = l_sum;
    }
}

// Issue #177: Batch Full Attention Split-K Stage 2 Combine + Sigmoid Gate + Q8 Quant
// Grid: dim3(16, M), Block: 32 threads (0 __syncthreads())
__global__ void full_attn_decode_batch_combine_kernel(
    const float* __restrict__ q_and_gate, // [M, 16, 2, 256]
    const float* __restrict__ part_o,     // [M * 16 * num_splits, 256]
    const float* __restrict__ part_ml,    // [M * 16 * num_splits, 2]
    int num_splits,
    int8_t* __restrict__ x_q8,            // [M, 4096]
    float* __restrict__ x_s,              // [M, 4096 / group_size]
    int group_size
) {
    const int qh   = blockIdx.x;
    const int m    = blockIdx.y;
    const int lane = threadIdx.x;
    const int ng   = 4096 / group_size;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int sp = 0; sp < num_splits; ++sp) {
        const int slot = (m * 16 + qh) * num_splits + sp;
        const float ls = __ldg(part_ml + (size_t)slot * 2 + 1);
        if (ls <= 0.0f) continue;
        const float ms = __ldg(part_ml + (size_t)slot * 2);
        const float4* po4 = reinterpret_cast<const float4*>(part_o + (size_t)slot * 256);
        const float4 p0 = __ldg(po4 + lane * 2);
        const float4 p1 = __ldg(po4 + lane * 2 + 1);

        const float m_new = fmaxf(m_max, ms);
        const float w_old = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        const float w_new = expf(ms - m_new);
        a0 = a0 * w_old + p0.x * w_new;
        a1 = a1 * w_old + p0.y * w_new;
        a2 = a2 * w_old + p0.z * w_new;
        a3 = a3 * w_old + p0.w * w_new;
        a4 = a4 * w_old + p1.x * w_new;
        a5 = a5 * w_old + p1.y * w_new;
        a6 = a6 * w_old + p1.z * w_new;
        a7 = a7 * w_old + p1.w * w_new;
        l_sum = l_sum * w_old + ls * w_new;
        m_max = m_new;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const float4* qg4 = reinterpret_cast<const float4*>(q_and_gate + (size_t)m * 8192 + qh * 512);
    const float4 gv0 = __ldg(qg4 + 64 + lane * 2);
    const float4 gv1 = __ldg(qg4 + 64 + lane * 2 + 1);
    float o0 = (a0 * inv_l) / (1.0f + expf(-gv0.x));
    float o1 = (a1 * inv_l) / (1.0f + expf(-gv0.y));
    float o2 = (a2 * inv_l) / (1.0f + expf(-gv0.z));
    float o3 = (a3 * inv_l) / (1.0f + expf(-gv0.w));
    float o4 = (a4 * inv_l) / (1.0f + expf(-gv1.x));
    float o5 = (a5 * inv_l) / (1.0f + expf(-gv1.y));
    float o6 = (a6 * inv_l) / (1.0f + expf(-gv1.z));
    float o7 = (a7 * inv_l) / (1.0f + expf(-gv1.w));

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
        if ((lane & 15) == 0) x_s[m * ng + qh * 2 + (lane >> 4)] = sc;
    } else {
        if ((lane & 7) == 0) x_s[m * ng + qh * 4 + (lane >> 3)] = sc;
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
    char4* out4 = reinterpret_cast<char4*>(x_q8 + (size_t)m * 4096 + qh * 256);
    out4[lane * 2] = c0;
    out4[lane * 2 + 1] = c1;
}

// ============================================================================
// Model-Agnostic Tree Speculative Verification Kernels (Step 2)
// ============================================================================

__global__ void deltanet_conv_silu_tree_kernel(
    float* __restrict__ qkv,              // [M, 8192]
    const half* __restrict__ conv_w,      // [8192, 4]
    float* const* __restrict__ d_dn_ptrs, // [4]: ssm_in, ssm_out, conv_in, conv_out
    int lin_idx,
    float* __restrict__ raw_qkv_save,     // [M, 8192] FP32 for exact path replay
    float* __restrict__ d_branch_conv,    // [num_slots, 8192, 4] layer-reused branch scratch
    const int32_t* __restrict__ d_branch_load, // [M] (-1 or slot idx)
    const int32_t* __restrict__ d_branch_save, // [M] (-1 or slot idx)
    int channels,
    int M
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const size_t layer_off = (size_t)lin_idx * ((size_t)channels * 4);
    float*       st_in  = d_dn_ptrs[2] + layer_off + (size_t)c * 4;
    float*       st_out = d_dn_ptrs[3] + layer_off + (size_t)c * 4;
    const bool ckpt_m0  = (M > 1 && st_in != st_out);
    float s0 = st_in[0], s1 = st_in[1], s2 = st_in[2], s3 = st_in[3];
    const half* cw = conv_w + c * 4;
    const float w0 = __half2float(__ldg(cw + 0));
    const float w1 = __half2float(__ldg(cw + 1));
    const float w2 = __half2float(__ldg(cw + 2));
    const float w3 = __half2float(__ldg(cw + 3));
    for (int t = 0; t < M; ++t) {
        const int lslot = d_branch_load[t];
        if (lslot >= 0) {
            const float* bs = d_branch_conv + ((size_t)lslot * channels + c) * 4;
            s0 = bs[0]; s1 = bs[1]; s2 = bs[2]; s3 = bs[3];
        }
        s0 = s1; s1 = s2; s2 = s3;
        s3 = qkv[t * channels + c];
        if (raw_qkv_save) raw_qkv_save[t * channels + c] = s3;
        float v = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
        qkv[t * channels + c] = v / (1.0f + expf(-v));
        if (t == 0 && ckpt_m0) {
            st_in[0] = s0; st_in[1] = s1; st_in[2] = s2; st_in[3] = s3;
        }
        const int sslot = d_branch_save[t];
        if (sslot >= 0) {
            float* bs = d_branch_conv + ((size_t)sslot * channels + c) * 4;
            bs[0] = s0; bs[1] = s1; bs[2] = s2; bs[3] = s3;
        }
    }
    st_out[0] = s0; st_out[1] = s1; st_out[2] = s2; st_out[3] = s3;
}

__global__ __launch_bounds__(512, 2)
void deltanet_recurrence_gated_norm_tree_kernel(
    const float* __restrict__ qkv,             // [M, 8192]
    const float* __restrict__ z,               // [M, 4096]
    const float* __restrict__ a,               // [M, 32]
    const float* __restrict__ b,               // [M, 32]
    const float* __restrict__ A_log,           // [32]
    const float* __restrict__ dt_bias,         // [32]
    const float* __restrict__ lin_norm,        // [128]
    float* const* __restrict__ d_dn_ptrs,      // [4]: ssm_in, ssm_out, conv_in, conv_out
    int lin_idx,
    half* __restrict__ d_branch_ssm,           // [num_slots, 32, 16384] FP16 layer-reused branch scratch
    const int32_t* __restrict__ d_branch_load, // [M]
    const int32_t* __restrict__ d_branch_save, // [M]
    int8_t* __restrict__ x_q8,                 // [M, 4096]
    float* __restrict__ x_s,                   // [M, 4096 / group_size]
    int group_size,
    int M
) {
    const int h      = blockIdx.x;
    const int tid    = threadIdx.x; // 0..511
    const int j      = tid & 127;
    const int p      = tid >> 7;
    const int i_base = p * 32;
    const int kh     = h >> 1;

    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float s_vpart[4][128];
    __shared__ float s_opart[4][128];
    __shared__ float sbuf_q[4];
    __shared__ float sbuf_k[4];
    __shared__ float s_meta[2]; // [0]=exp_A, [1]=dt_bias (0 extra regs vs batch kernel)

    if (tid == 0) {
        s_meta[0] = expf(A_log[h]);
        s_meta[1] = dt_bias[h];
    }
    const float ln_j = (p == 0) ? lin_norm[j] : 0.0f;
    const int ng = 4096 / group_size;

    float sr[32];
    {
        const half* Sh_in = reinterpret_cast<const half*>(d_dn_ptrs[0]) + (size_t)lin_idx * (32ULL * 16384) + (size_t)h * 16384;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            sr[r] = __half2float(Sh_in[(i_base + r) * 128 + j]);
        }
    }
    __syncthreads();

    for (int t = 0; t < M; ++t) {
        const int lslot = d_branch_load[t];
        if (lslot >= 0) {
            const half* Sh_b = d_branch_ssm + (size_t)lslot * (32ULL * 16384) + (size_t)h * 16384;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                sr[r] = __half2float(Sh_b[(i_base + r) * 128 + j]);
            }
        }

        const float* qkv_t = qkv + (size_t)t * 8192;
        float qv = 0.0f, kv = 0.0f;
        if (p == 0) {
            qv = qkv_t[kh * 128 + j];
            float q2 = warp_reduce_sum(qv * qv);
            if ((j & 31) == 0) sbuf_q[j >> 5] = q2;
        } else if (p == 1) {
            kv = qkv_t[2048 + kh * 128 + j];
            float k2 = warp_reduce_sum(kv * kv);
            if ((j & 31) == 0) sbuf_k[j >> 5] = k2;
        }
        __syncthreads();
        if (p == 0) {
            float q_inv = rsqrtf((sbuf_q[0] + sbuf_q[1]) + (sbuf_q[2] + sbuf_q[3]) + 1e-6f) * 0.08838834764831845f;
            sq[j] = qv * q_inv;
        } else if (p == 1) {
            float k_inv = rsqrtf((sbuf_k[0] + sbuf_k[1]) + (sbuf_k[2] + sbuf_k[3]) + 1e-6f);
            sk[j] = kv * k_inv;
        }
        __syncthreads();

        float ab = a[t * 32 + h] + s_meta[1];
        float sp = (ab > 20.0f) ? ab : log1pf(expf(ab));
        float alpha = expf(-s_meta[0] * sp);
        float beta  = 1.0f / (1.0f + expf(-b[t * 32 + h]));

        float v_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            v_part = fmaf(sr[r], sk[i_base + r], v_part);
        }
        s_vpart[p][j] = v_part;
        __syncthreads();

        float v_pred = ((s_vpart[0][j] + s_vpart[1][j]) + (s_vpart[2][j] + s_vpart[3][j])) * alpha;
        float vh     = qkv_t[4096 + h * 128 + j];
        float delta  = beta * (vh - v_pred);

        float o_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            sr[r]  = fmaf(sk[i_base + r], delta, alpha * sr[r]);
            o_part = fmaf(sr[r], sq[i_base + r], o_part);
        }
        if (t == 0 && M > 1 && d_dn_ptrs[0] != d_dn_ptrs[1]) {
            half* Sh_ckpt = reinterpret_cast<half*>(d_dn_ptrs[0]) + (size_t)lin_idx * (32ULL * 16384) + (size_t)h * 16384;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                Sh_ckpt[(i_base + r) * 128 + j] = __float2half_rn(sr[r]);
            }
        }
        const int sslot = d_branch_save[t];
        if (sslot >= 0) {
            half* Sh_b = d_branch_ssm + (size_t)sslot * (32ULL * 16384) + (size_t)h * 16384;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                Sh_b[(i_base + r) * 128 + j] = __float2half_rn(sr[r]);
            }
        }
        s_opart[p][j] = o_part;
        __syncthreads();

        float out_j = 0.0f;
        if (p == 0) {
            out_j = (s_opart[0][j] + s_opart[1][j]) + (s_opart[2][j] + s_opart[3][j]);
            float o2 = warp_reduce_sum(out_j * out_j);
            if ((j & 31) == 0) sbuf_q[j >> 5] = o2;
        }
        __syncthreads();

        float val = 0.0f;
        if (p == 0) {
            float o_inv = rsqrtf(((sbuf_q[0] + sbuf_q[1]) + (sbuf_q[2] + sbuf_q[3])) / 128.0f + 1e-6f);
            float zv = z[t * 4096 + h * 128 + j];
            float silu_z = zv / (1.0f + expf(-zv));
            val = (out_j * o_inv * ln_j) * silu_z;

            float amax = warp_reduce_max(fabsf(val));
            if ((j & 31) == 0) sbuf_k[j >> 5] = amax;
        }
        __syncthreads();

        if (p == 0) {
            float sc;
            if (group_size == 128) {
                float mx = fmaxf(fmaxf(sbuf_k[0], sbuf_k[1]), fmaxf(sbuf_k[2], sbuf_k[3]));
                sc = fmaxf(mx / 127.0f, 1e-8f);
                if (j == 0) x_s[t * ng + h] = sc;
            } else {
                int half_id = j >> 6;
                float mx = fmaxf(sbuf_k[half_id * 2], sbuf_k[half_id * 2 + 1]);
                sc = fmaxf(mx / 127.0f, 1e-8f);
                if ((j & 63) == 0) x_s[t * ng + h * 2 + half_id] = sc;
            }
            int q = __float2int_rn(val / sc);
            q = max(-127, min(127, q));
            x_q8[t * 4096 + h * 128 + j] = (int8_t)q;
        }
        __syncthreads();
    }

    {
        half* Sh_out = reinterpret_cast<half*>(d_dn_ptrs[1]) + (size_t)lin_idx * (32ULL * 16384) + (size_t)h * 16384;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            Sh_out[(i_base + r) * 128 + j] = __float2half_rn(sr[r]);
        }
    }
}

__global__ void deltanet_conv_silu_tree_replay_kernel(
    const float*   __restrict__ raw_qkv,    // [M, 8192]
    float*         __restrict__ qkv_out,    // [num_nodes, 8192]
    const half*    __restrict__ conv_w,     // [8192, 4]
    float* const*  __restrict__ d_dn_ptrs,  // [4]: ssm_in, ssm_out, conv_in, conv_out
    int lin_idx,
    int channels,
    const int32_t* __restrict__ d_node_ids, // [num_nodes]
    int num_nodes
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const size_t layer_off = (size_t)lin_idx * ((size_t)channels * 4);
    const float* st_in  = d_dn_ptrs[2] + layer_off + (size_t)c * 4;
    float*       st_out = d_dn_ptrs[3] + layer_off + (size_t)c * 4;
    float s0 = st_in[0], s1 = st_in[1], s2 = st_in[2], s3 = st_in[3];
    const half* cw = conv_w + c * 4;
    const float w0 = __half2float(__ldg(cw + 0));
    const float w1 = __half2float(__ldg(cw + 1));
    const float w2 = __half2float(__ldg(cw + 2));
    const float w3 = __half2float(__ldg(cw + 3));
    for (int t = 0; t < num_nodes; ++t) {
        const int node = d_node_ids[t];
        s0 = s1; s1 = s2; s2 = s3;
        s3 = raw_qkv[node * channels + c];
        float v = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
        qkv_out[t * channels + c] = v / (1.0f + expf(-v));
    }
    st_out[0] = s0; st_out[1] = s1; st_out[2] = s2; st_out[3] = s3;
}

__global__ __launch_bounds__(512, 2)
void deltanet_ssm_tree_replay_only_kernel(
    const float*   __restrict__ qkv,        // [num_nodes, 8192] (already compacted by conv_silu_tree_replay)
    const float*   __restrict__ a,          // [M, 32]
    const float*   __restrict__ b,          // [M, 32]
    const float*   __restrict__ A_log,      // [32]
    const float*   __restrict__ dt_bias,    // [32]
    float* const*  __restrict__ d_dn_ptrs,  // [4]: ssm_in, ssm_out, conv_in, conv_out
    int lin_idx,
    const int32_t* __restrict__ d_node_ids, // [num_nodes]
    int num_nodes
) {
    if (num_nodes <= 0) return;
    const int h      = blockIdx.x;
    const int tid    = threadIdx.x; // 0..511
    const int j      = tid & 127;
    const int p      = tid >> 7;
    const int i_base = p * 32;

    __shared__ float sk[128];
    __shared__ float s_vpart[4][128];
    __shared__ float sbuf[4];
    __shared__ float s_meta[2];

    if (tid == 0) {
        s_meta[0] = expf(A_log[h]);
        s_meta[1] = dt_bias[h];
    }

    float sr[32];
    {
        const half* Sh_in = reinterpret_cast<const half*>(d_dn_ptrs[0]) + (size_t)lin_idx * (32ULL * 16384) + (size_t)h * 16384;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            sr[r] = __half2float(Sh_in[(i_base + r) * 128 + j]);
        }
    }
    __syncthreads();

    for (int t = 0; t < num_nodes; ++t) {
        const int node = d_node_ids[t];
        const float* qkv_t = qkv + (size_t)t * 8192;
        float kv = 0.0f;
        if (p == 0) {
            kv = qkv_t[2048 + (h >> 1) * 128 + j];
            float k2 = warp_reduce_sum(kv * kv);
            if ((j & 31) == 0) sbuf[j >> 5] = k2;
        }
        __syncthreads();
        if (p == 0) {
            float k_inv = rsqrtf((sbuf[0] + sbuf[1]) + (sbuf[2] + sbuf[3]) + 1e-6f);
            sk[j] = kv * k_inv;
        }
        __syncthreads();

        float ab = a[node * 32 + h] + s_meta[1];
        float sp = (ab > 20.0f) ? ab : log1pf(expf(ab));
        float alpha = expf(-s_meta[0] * sp);
        float beta  = 1.0f / (1.0f + expf(-b[node * 32 + h]));

        float v_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            v_part = fmaf(sr[r], sk[i_base + r], v_part);
        }
        s_vpart[p][j] = v_part;
        __syncthreads();

        float v_pred = ((s_vpart[0][j] + s_vpart[1][j]) + (s_vpart[2][j] + s_vpart[3][j])) * alpha;
        float vh     = qkv_t[4096 + h * 128 + j];
        float delta  = beta * (vh - v_pred);

        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            sr[r] = fmaf(sk[i_base + r], delta, alpha * sr[r]);
        }
        __syncthreads();
    }

    {
        half* Sh_out = reinterpret_cast<half*>(d_dn_ptrs[1]) + (size_t)lin_idx * (32ULL * 16384) + (size_t)h * 16384;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            Sh_out[(i_base + r) * 128 + j] = __float2half_rn(sr[r]);
        }
    }
}

__global__ void full_attn_qknorm_rope_cache_tree_kernel(
    float* __restrict__ q_and_gate,  // [M, 16, 2, 256]
    float* __restrict__ k_buf,       // [M, 4, 256]
    const float* __restrict__ v_buf, // [M, 4, 256]
    const half* __restrict__ q_norm_w,
    const half* __restrict__ k_norm_w,
    int8_t* __restrict__ k_cache,    // [max_ctx, 4, 256] Q8 (group=64)
    int8_t* __restrict__ v_cache,    // [max_ctx, 4, 256] Q8 (group=64)
    half* __restrict__ k_scale,      // [max_ctx, 4, 4]
    half* __restrict__ v_scale,      // [max_ctx, 4, 4]
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_depth // [M]
) {
    const int b = blockIdx.x;
    const int m = blockIdx.y;
    const int pos0 = *d_pos;
    const int rope_pos  = pos0 + d_depth[m];
    const int cache_pos = pos0 + m;
    const int d = threadIdx.x; // 0..255
    __shared__ float ssum[8];
    __shared__ float srot[64];

    const bool is_q = (b < 16);
    float* vec = is_q ? (q_and_gate + (size_t)m * 8192 + b * 512)
                      : (k_buf + (size_t)m * 1024 + (b - 16) * 256);
    const half* nw = is_q ? q_norm_w : k_norm_w;

    float v = vec[d];
    float v2 = warp_reduce_sum(v * v);
    if ((d & 31) == 0) ssum[d >> 5] = v2;
    __syncthreads();
    if (d < 32) {
        float s = (d < 8) ? ssum[d] : 0.0f;
        s = warp_reduce_sum(s);
        if (d == 0) ssum[0] = rsqrtf(s / 256.0f + 1e-6f);
    }
    __syncthreads();
    float normed = v * ssum[0] * (1.0f + __half2float(__ldg(nw + d)));

    if (d < 64) srot[d] = normed;
    __syncthreads();
    if (d < 64) {
        int pair = d & 31;
        float freq = expf((-2.0f / 64.0f * 16.11809565095832f) * (float)pair);
        float ang = (float)rope_pos * freq;
        float c = cosf(ang);
        float s = sinf(ang);
        float x0 = srot[pair];
        float x1 = srot[pair + 32];
        normed = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }

    if (is_q) {
        vec[d] = normed;
        return;
    }

    const int kh = b - 16;
    const float kv = normed;
    const float vv = v_buf[(size_t)m * 1024 + kh * 256 + d];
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
    const int g = d >> 6;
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

__global__ void full_attn_decode_tree_kernel(
    const float* __restrict__ q_and_gate, // [M, 16, 2, 256]
    const int8_t* __restrict__ k_cache,   // [max_ctx, 4, 256] Q8
    const int8_t* __restrict__ v_cache,   // [max_ctx, 4, 256] Q8
    const half* __restrict__ k_scale,     // [max_ctx, 4, 4]
    const half* __restrict__ v_scale,     // [max_ctx, 4, 4]
    int8_t* __restrict__ x_q8,            // [M, 4096]
    float* __restrict__ x_s,              // [M, 4096 / group_size]
    int group_size,
    const int32_t* __restrict__ d_pos,
    const uint32_t* __restrict__ d_ancestor_mask, // [M]
    int M
) {
    const int qh = blockIdx.x;
    const int m = blockIdx.y;
    const int pos0 = *d_pos;
    const uint32_t mask = d_ancestor_mask[m];
    const int lane = threadIdx.x; // 0..31
    const int grp = lane >> 3;    // 0..3
    const int kh = qh >> 2;
    const int ng = 4096 / group_size;

    const float4* qg4 = reinterpret_cast<const float4*>(q_and_gate + (size_t)m * 8192 + qh * 512);
    const float4 qv0 = __ldg(qg4 + lane * 2);
    const float4 qv1 = __ldg(qg4 + lane * 2 + 1);
    const float scale = 0.0625f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    // 1. Prefix tokens [0 .. pos0 - 1] (zero branches inside long loop)
    for (int t = 0; t < pos0; ++t) {
        const size_t base = ((size_t)t * 4 + kh) * 256;
        const size_t sc_off = ((size_t)t * 4 + kh) * 4 + grp;
        const uint2 ku = __ldg(reinterpret_cast<const uint2*>(k_cache + base) + lane);
        const float k_sc = __half2float(__ldg(k_scale + sc_off));
        const float4 k0 = mgtm_unpack_s8x4_f4(ku.x);
        const float4 k1 = mgtm_unpack_s8x4_f4(ku.y);

        float dot = (qv0.x * k0.x + qv0.y * k0.y + qv0.z * k0.z + qv0.w * k0.w
                   + qv1.x * k1.x + qv1.y * k1.y + qv1.z * k1.z + qv1.w * k1.w) * k_sc;
        dot = warp_reduce_sum(dot);
        float score = __shfl_sync(0xffffffffu, dot, 0) * scale;

        float m_new = fmaxf(m_max, score);
        float exp_old = expf(m_max - m_new);
        float exp_new = expf(score - m_new);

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

    // 2. Tree ancestor nodes [pos0 .. pos0 + M - 1]
    for (int j = 0; j < M; ++j) {
        if (!((mask >> j) & 1u)) continue;
        const int t = pos0 + j;
        const size_t base = ((size_t)t * 4 + kh) * 256;
        const size_t sc_off = ((size_t)t * 4 + kh) * 4 + grp;
        const uint2 ku = __ldg(reinterpret_cast<const uint2*>(k_cache + base) + lane);
        const float k_sc = __half2float(__ldg(k_scale + sc_off));
        const float4 k0 = mgtm_unpack_s8x4_f4(ku.x);
        const float4 k1 = mgtm_unpack_s8x4_f4(ku.y);

        float dot = (qv0.x * k0.x + qv0.y * k0.y + qv0.z * k0.z + qv0.w * k0.w
                   + qv1.x * k1.x + qv1.y * k1.y + qv1.z * k1.z + qv1.w * k1.w) * k_sc;
        dot = warp_reduce_sum(dot);
        float score = __shfl_sync(0xffffffffu, dot, 0) * scale;

        float m_new = fmaxf(m_max, score);
        float exp_old = expf(m_max - m_new);
        float exp_new = expf(score - m_new);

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
    const float4 gv0 = __ldg(qg4 + 64 + lane * 2);
    const float4 gv1 = __ldg(qg4 + 64 + lane * 2 + 1);
    float o0 = (a0 * inv_l) / (1.0f + expf(-gv0.x));
    float o1 = (a1 * inv_l) / (1.0f + expf(-gv0.y));
    float o2 = (a2 * inv_l) / (1.0f + expf(-gv0.z));
    float o3 = (a3 * inv_l) / (1.0f + expf(-gv0.w));
    float o4 = (a4 * inv_l) / (1.0f + expf(-gv1.x));
    float o5 = (a5 * inv_l) / (1.0f + expf(-gv1.y));
    float o6 = (a6 * inv_l) / (1.0f + expf(-gv1.z));
    float o7 = (a7 * inv_l) / (1.0f + expf(-gv1.w));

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
        if ((lane & 15) == 0) x_s[m * ng + qh * 2 + (lane >> 4)] = sc;
    } else {
        if ((lane & 7) == 0) x_s[m * ng + qh * 4 + (lane >> 3)] = sc;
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
    char4* out4 = reinterpret_cast<char4*>(x_q8 + m * 4096 + qh * 256);
    out4[lane * 2] = c0;
    out4[lane * 2 + 1] = c1;
}

// Compact accepted Full-Attn KV slots in-place: [pos0 + node_ids[k]] -> [pos0 + k]
// Ascending order is safe because node_ids[k] >= k for every accepted tree path.
// Grid: 4 KV heads, Block: 256 threads.
__global__ void full_attn_compact_kv_tree_kernel(
    int8_t* __restrict__ k_cache,   // [max_ctx, 4, 256]
    int8_t* __restrict__ v_cache,   // [max_ctx, 4, 256]
    half* __restrict__ k_scale,     // [max_ctx, 4, 4]
    half* __restrict__ v_scale,     // [max_ctx, 4, 4]
    int pos0,
    const int32_t* __restrict__ d_node_ids,
    int num_nodes
) {
    const int kh = blockIdx.x;
    const int d  = threadIdx.x; // 0..255
    for (int k = 0; k < num_nodes; ++k) {
        const int src_slot = pos0 + d_node_ids[k];
        const int dst_slot = pos0 + k;
        if (src_slot != dst_slot) {
            const size_t src_off = ((size_t)src_slot * 4 + kh) * 256 + d;
            const size_t dst_off = ((size_t)dst_slot * 4 + kh) * 256 + d;
            k_cache[dst_off] = k_cache[src_off];
            v_cache[dst_off] = v_cache[src_off];
            if (d < 4) {
                const size_t src_sc = ((size_t)src_slot * 4 + kh) * 4 + d;
                const size_t dst_sc = ((size_t)dst_slot * 4 + kh) * 4 + d;
                k_scale[dst_sc] = k_scale[src_sc];
                v_scale[dst_sc] = v_scale[src_sc];
            }
        }
        __syncthreads();
    }
}
