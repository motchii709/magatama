// kernels/deltanet_step.cu
// Magatama (sm_61+ / sm_75+) - Qwen3.5-9B Gated DeltaNet Multi-Token Step Kernel (M=1..16)
// Bit-exact M=1 vs M=2..16 width-invariance + zero-VRAM speculative dry-run & rollback.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace magatama {

static constexpr int DN_NUM_K_HEADS = 16;
static constexpr int DN_K_HEAD_DIM  = 128;
static constexpr int DN_NUM_V_HEADS = 32;
static constexpr int DN_V_HEAD_DIM  = 128;
static constexpr int DN_V_PER_K     = DN_NUM_V_HEADS / DN_NUM_K_HEADS;
static constexpr int DN_Q_DIM       = DN_NUM_K_HEADS * DN_K_HEAD_DIM;
static constexpr int DN_K_DIM       = DN_NUM_K_HEADS * DN_K_HEAD_DIM;
static constexpr int DN_V_DIM       = DN_NUM_V_HEADS * DN_V_HEAD_DIM;
static constexpr int DN_QKV_DIM     = DN_Q_DIM + DN_K_DIM + DN_V_DIM;
static constexpr int DN_Z_DIM       = DN_V_DIM;
static constexpr int DN_MAX_M       = 16;

__device__ __forceinline__ float dn_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float dn_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float dn_softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

__device__ __forceinline__ float dn_warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__global__ void deltanet_conv1d_silu_qknorm_kernel(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_weight,
    const float* __restrict__ conv_bias,
    const half*  __restrict__ src_conv_state,
    half*        __restrict__ dst_conv_state,
    float*       __restrict__ qkv_proc,
    int M, int commit_at, float qk_norm_eps)
{
    const int g = blockIdx.x;
    const int d = threadIdx.x;
    const int ch = g * 128 + d;
    const int lane = d & 31;
    const int warp = d >> 5;
    __shared__ float smem_warp_sq[4];

    const float4 w4 = reinterpret_cast<const float4*>(conv_weight)[ch];
    const float bias = (conv_bias != nullptr) ? conv_bias[ch] : 0.0f;

    const uint2 raw_s = reinterpret_cast<const uint2*>(src_conv_state)[ch];
    const half2 sh01 = *reinterpret_cast<const half2*>(&raw_s.x);
    const half2 sh23 = *reinterpret_cast<const half2*>(&raw_s.y);
    float s0 = __low2float(sh01), s1 = __high2float(sh01);
    float s2 = __low2float(sh23), s3 = __high2float(sh23);
    const float q_scale = rsqrtf((float)DN_K_HEAD_DIM);

    #pragma unroll 1
    for (int t = 0; t < M; ++t) {
        const float x_f = __half2float(__float2half(qkv_in[t * DN_QKV_DIM + ch]));
        s0 = s1; s1 = s2; s2 = s3; s3 = x_f;

        float acc = bias;
        acc = fmaf(w4.x, s0, acc);
        acc = fmaf(w4.y, s1, acc);
        acc = fmaf(w4.z, s2, acc);
        acc = fmaf(w4.w, s3, acc);
        float val = dn_silu(acc);

        if (g < 32) {
            float wsum = dn_warp_reduce_sum(val * val);
            if (lane == 0) smem_warp_sq[warp] = wsum;
            __syncthreads();
            float total_sq = (smem_warp_sq[0] + smem_warp_sq[1]) + (smem_warp_sq[2] + smem_warp_sq[3]);
            val *= rsqrtf(total_sq + qk_norm_eps);
            if (g < 16) val *= q_scale;
            __syncthreads();
        }
        qkv_proc[t * DN_QKV_DIM + ch] = val;

        if (dst_conv_state != nullptr && (t + 1) == commit_at) {
            half2 out01 = __floats2half2_rn(s0, s1);
            half2 out23 = __floats2half2_rn(s2, s3);
            uint2 packed;
            packed.x = *reinterpret_cast<const uint32_t*>(&out01);
            packed.y = *reinterpret_cast<const uint32_t*>(&out23);
            reinterpret_cast<uint2*>(dst_conv_state)[ch] = packed;
        }
    }
}

__global__ __launch_bounds__(512, 2)
void deltanet_recurrence_gated_norm_kernel(
    const float* __restrict__ qkv_proc,
    const float* __restrict__ z_in,
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ norm_weight,
    const float* __restrict__ src_recurrent_state,
    float*       __restrict__ dst_recurrent_state,
    float*       __restrict__ y_out,
    int M, int commit_at, float rms_eps)
{
    const int vh = blockIdx.x;
    const int kh = vh / DN_V_PER_K;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int v_base = warp_id * 8;
    const int k_vec = lane_id;

    __shared__ float4 smem_q[32];
    __shared__ float4 smem_k[32];
    __shared__ float  smem_v[128];
    __shared__ float  smem_z[128];
    __shared__ float  smem_o[128];
    __shared__ float  smem_warp_sq[4];
    __shared__ float  smem_decay;
    __shared__ float  smem_beta;

    const float neg_exp_A = -expf(A_log[vh]);
    const float dt_b = dt_bias[vh];

    const size_t head_offset_f4 = (size_t)vh * (DN_V_HEAD_DIM * (DN_K_HEAD_DIM / 4));
    const float4* src_s4 = reinterpret_cast<const float4*>(src_recurrent_state) + head_offset_f4;
    float4* dst_s4 = (dst_recurrent_state != nullptr)
                   ? (reinterpret_cast<float4*>(dst_recurrent_state) + head_offset_f4) : nullptr;

    float4 s_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) s_reg[r] = src_s4[(v_base + r) * 32 + k_vec];

    #pragma unroll 1
    for (int t = 0; t < M; ++t) {
        const float* qkv_t = qkv_proc + (size_t)t * DN_QKV_DIM;
        const float* q_t = qkv_t + kh * DN_K_HEAD_DIM;
        const float* k_t = qkv_t + DN_Q_DIM + kh * DN_K_HEAD_DIM;
        const float* v_t = qkv_t + DN_Q_DIM + DN_K_DIM + vh * DN_V_HEAD_DIM;
        const float* z_t = z_in + (size_t)t * DN_Z_DIM + vh * DN_V_HEAD_DIM;

        if (tid < 32) {
            smem_q[tid] = reinterpret_cast<const float4*>(q_t)[tid];
            smem_k[tid] = reinterpret_cast<const float4*>(k_t)[tid];
        }
        if (tid < 128) { smem_v[tid] = v_t[tid]; smem_z[tid] = z_t[tid]; }
        if (tid == 0) {
            const float g_val = neg_exp_A * dn_softplus(a_in[t * DN_NUM_V_HEADS + vh] + dt_b);
            smem_decay = expf(g_val);
            smem_beta = dn_sigmoid(b_in[t * DN_NUM_V_HEADS + vh]);
        }
        __syncthreads();

        const float4 q4 = smem_q[k_vec];
        const float4 k4 = smem_k[k_vec];
        const float decay = smem_decay;
        const float beta = smem_beta;

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float4 sr = s_reg[r];
            sr.x *= decay; sr.y *= decay; sr.z *= decay; sr.w *= decay;
            float p_kv = fmaf(sr.x, k4.x, fmaf(sr.y, k4.y, fmaf(sr.z, k4.z, sr.w * k4.w)));
            float delta = (smem_v[v_base + r] - dn_warp_reduce_sum(p_kv)) * beta;
            sr.x = fmaf(delta, k4.x, sr.x); sr.y = fmaf(delta, k4.y, sr.y);
            sr.z = fmaf(delta, k4.z, sr.z); sr.w = fmaf(delta, k4.w, sr.w);
            s_reg[r] = sr;

            float p_out = fmaf(sr.x, q4.x, fmaf(sr.y, q4.y, fmaf(sr.z, q4.z, sr.w * q4.w)));
            float out_v = dn_warp_reduce_sum(p_out);
            if (lane_id == 0) smem_o[v_base + r] = out_v;
        }
        __syncthreads();

        if (tid < 128) {
            float wsum = dn_warp_reduce_sum(smem_o[tid] * smem_o[tid]);
            if (lane_id == 0) smem_warp_sq[warp_id] = wsum;
        }
        __syncthreads();

        if (tid < 128) {
            float total_sq = (smem_warp_sq[0] + smem_warp_sq[1]) + (smem_warp_sq[2] + smem_warp_sq[3]);
            float inv_rms = rsqrtf(total_sq * (1.0f / (float)DN_V_HEAD_DIM) + rms_eps);
            y_out[(size_t)t * DN_Z_DIM + vh * DN_V_HEAD_DIM + tid] =
                (smem_o[tid] * inv_rms) * norm_weight[tid] * dn_silu(smem_z[tid]);
        }

        if (dst_s4 != nullptr && (t + 1) == commit_at) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) dst_s4[(v_base + r) * 32 + k_vec] = s_reg[r];
        }
        __syncthreads();
    }
}

} // namespace magatama
