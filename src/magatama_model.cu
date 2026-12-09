#include "magatama_cuda.h"
#include "gemm_dp4a_v4.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace magatama {

#pragma pack(push, 1)
struct MgtmHeaderRaw {
    char     magic[8];
    uint32_t version;
    uint32_t header_size;
    uint32_t flags;
    uint32_t tensor_count;
    uint64_t file_size;
    uint64_t meta_offset;
    uint64_t meta_size;
    uint64_t dir_offset;
    uint64_t dir_size;
    uint64_t strtab_offset;
    uint64_t strtab_size;
    uint64_t vram_offset;
    uint64_t vram_size;
    uint64_t host_offset;
    uint64_t host_size;
    uint8_t  header_sha256[32];
    uint8_t  file_sha256[32];
    uint8_t  reserved[80];
};

struct MgtmTensorDescRaw {
    uint32_t name_offset;
    uint32_t name_len;
    uint16_t dtype;
    uint8_t  ndim;
    uint8_t  location;
    uint16_t role;
    uint16_t group_size;
    uint32_t flags;
    int32_t  layer_index;
    uint64_t shape[4];
    uint64_t data_offset;
    uint64_t data_bytes;
    uint64_t padded_bytes;
    uint8_t  sha256[32];
    uint8_t  reserved[16];
};
#pragma pack(pop)

static_assert(sizeof(MgtmHeaderRaw) == 256, "MgtmHeaderRaw must be 256B");
static_assert(sizeof(MgtmTensorDescRaw) == 128, "MgtmTensorDescRaw must be 128B");

struct QuantLinear {
    int        dtype = 0; // 10=Q2, 11=Q3, 12=Q4
    int        N = 0;
    int        K = 0;
    WeightView view{nullptr, nullptr, nullptr, nullptr};
};

struct Qwen35Layer {
    bool is_full_attn = false;
    const half* input_layernorm = nullptr;
    const half* post_attn_layernorm = nullptr;

    // Linear attention (Gated DeltaNet)
    QuantLinear in_proj_qkv;
    QuantLinear in_proj_z;
    QuantLinear out_proj;
    const half* in_proj_a = nullptr; // [32, 4096]
    const half* in_proj_b = nullptr; // [32, 4096]
    const half* conv1d_w  = nullptr; // [8192, 4]
    const float* A_log    = nullptr; // [32]
    const float* dt_bias  = nullptr; // [32]
    const float* lin_norm = nullptr; // [128]

    // Full attention (Gated GQA)
    QuantLinear q_proj;
    QuantLinear k_proj;
    QuantLinear v_proj;
    QuantLinear o_proj;
    const half* q_norm = nullptr; // [256]
    const half* k_norm = nullptr; // [256]

    // MLP
    QuantLinear gate_proj;
    QuantLinear up_proj;
    QuantLinear down_proj;

    // Runtime states (GPU)
    float* ssm_state  = nullptr; // [32 * 128 * 128] FP32
    float* conv_state = nullptr; // [8192 * 4] FP32
    half*  k_cache    = nullptr; // [max_ctx * 4 * 256] FP16
    half*  v_cache    = nullptr; // [max_ctx * 4 * 256] FP16
};

struct Qwen35Model {
    static constexpr int NUM_LAYERS = 32;
    static constexpr int HIDDEN = 4096;
    static constexpr int INTER = 12288;
    static constexpr int VOCAB = 248320;
    static constexpr int HEAD_DIM = 256;
    static constexpr int Q_HEADS = 16;
    static constexpr int KV_HEADS = 4;
    static constexpr int ROTARY_DIM = 64;
    static constexpr float ROPE_THETA = 10000000.0f;
    static constexpr float RMS_EPS = 1e-6f;

    int max_ctx = 4096;
    cudaStream_t stream = nullptr;

    uint8_t* d_vram_slab = nullptr;
    uint64_t vram_slab_bytes = 0;
    uint8_t* h_host_slab = nullptr;
    uint64_t host_slab_bytes = 0;

    const int8_t* h_embed_q = nullptr;
    const uint16_t* h_embed_s = nullptr;
    const half* d_final_norm = nullptr;
    QuantLinear lm_head;
    Qwen35Layer layers[NUM_LAYERS];

    // Runtime state slabs
    float* d_ssm_slab = nullptr;
    float* d_conv_slab = nullptr;
    half*  d_kv_slab = nullptr;
    uint64_t vram_state_kv_bytes = 0;

    // Activation scratch buffers
    float* h_embed_pinned = nullptr; // [4096]
    int32_t* h_tok_pinned = nullptr; // [1]
    float* d_x = nullptr;            // [4096]
    float* d_norm = nullptr;         // [4096]
    float* d_qkv = nullptr;          // [8192]
    float* d_z = nullptr;            // [4096]
    float* d_k = nullptr;            // [1024]
    float* d_v = nullptr;            // [1024]
    float* d_a = nullptr;            // [32]
    float* d_b = nullptr;            // [32]
    float* d_attn_out = nullptr;     // [4096]
    float* d_proj = nullptr;         // [4096]
    float* d_mlp_gate = nullptr;     // [12288]
    float* d_mlp_up = nullptr;       // [12288]
    float* d_logits = nullptr;       // [248320]
    int4*  d_x_q8 = nullptr;         // [12288 / 16]
    float* d_x_s = nullptr;          // [12288 / 64]
    int32_t* d_next_tok = nullptr;   // [1]
};


__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    return v;
}

// Quantize FP32 vector [K] -> int4 [K/16] + float scales [K/G] (G=64 or 128)
// 1 block per group of G elements (G threads/block)
__global__ void quantize_act_q8_kernel(
    const float* __restrict__ x,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_s,
    int G
) {
    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int base = g * G;
    float v = x[base + tid];
    float amax = fabsf(v);

    __shared__ float smax[4];
    amax = warp_reduce_max(amax);
    if ((tid & 31) == 0) smax[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32) {
        int nwarps = G >> 5;
        float m = (tid < nwarps) ? smax[tid] : 0.0f;
        m = warp_reduce_max(m);
        if (tid == 0) smax[0] = fmaxf(m / 127.0f, 1e-8f);
    }
    __syncthreads();
    float s = smax[0];
    if (tid == 0) x_s[g] = s;
    int q = __float2int_rn(v / s);
    q = max(-127, min(127, q));
    x_q8[base + tid] = (int8_t)q;
}

// Gemma-style RMSNorm: y[i] = x[i] * rsqrt(mean(x^2) + eps) * (1.0f + w[i])
__global__ void rmsnorm_gemma_kernel(
    const float* __restrict__ x,
    const half* __restrict__ w,
    float* __restrict__ y,
    int dim,
    float eps
) {
    __shared__ float ssum[8];
    const int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = x[i];
        sum += v * v;
    }
    sum = warp_reduce_sum(sum);
    if ((tid & 31) == 0) ssum[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float t = (tid < (blockDim.x >> 5)) ? ssum[tid] : 0.0f;
        t = warp_reduce_sum(t);
        if (tid == 0) ssum[0] = rsqrtf(t / (float)dim + eps);
    }
    __syncthreads();
    float inv_rms = ssum[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        y[i] = x[i] * inv_rms * (1.0f + __half2float(__ldg(w + i)));
    }
}

// Small FP16 matvec: y[N] = W_fp16[N, K] * x[K] (1 warp per output row)
__global__ void fp16_matvec_kernel(
    const half* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const half* wrow = W + (size_t)row * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf(__half2float(__ldg(wrow + k)), x[k], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Causal depthwise conv1d (kernel=4) + SiLU + state shift
__global__ void deltanet_conv_silu_kernel(
    float* __restrict__ qkv,
    const half* __restrict__ conv_w,
    float* __restrict__ conv_state,
    int channels
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* st = conv_state + c * 4;
    float s0 = st[1];
    float s1 = st[2];
    float s2 = st[3];
    float s3 = qkv[c];
    st[0] = s0; st[1] = s1; st[2] = s2; st[3] = s3;
    const half* cw = conv_w + c * 4;
    float v = s0 * __half2float(__ldg(cw + 0))
            + s1 * __half2float(__ldg(cw + 1))
            + s2 * __half2float(__ldg(cw + 2))
            + s3 * __half2float(__ldg(cw + 3));
    qkv[c] = v / (1.0f + expf(-v));
}

// Gated DeltaNet recurrence + fused RMSNormGated(o, norm_w, z)
// Grid: 32 blocks (one per V-head), Block: 128 threads (j = 0..127)
__global__ void deltanet_recurrence_gated_norm_kernel(
    const float* __restrict__ qkv,       // [8192]: Q[2048], K[2048], V[4096]
    const float* __restrict__ z,         // [4096]
    const float* __restrict__ a,         // [32]
    const float* __restrict__ b,         // [32]
    const float* __restrict__ A_log,     // [32]
    const float* __restrict__ dt_bias,   // [32]
    const float* __restrict__ lin_norm,  // [128] (NOT +1)
    float* __restrict__ ssm_state,       // [32 * 128 * 128]
    float* __restrict__ attn_out         // [4096]
) {
    const int h = blockIdx.x;
    const int j = threadIdx.x; // 0..127
    const int kh = h >> 1;     // 16 K/Q heads -> 32 V heads (repeat_interleave 2)

    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float sbuf[4];

    float qv = qkv[kh * 128 + j];
    float kv = qkv[2048 + kh * 128 + j];

    // L2 normalize Q (with 1/sqrt(128)) and K
    float q2 = warp_reduce_sum(qv * qv);
    if ((j & 31) == 0) sbuf[j >> 5] = q2;
    __syncthreads();
    if (j < 32) {
        float t = (j < 4) ? sbuf[j] : 0.0f;
        t = warp_reduce_sum(t);
        if (j == 0) sbuf[0] = rsqrtf(t + 1e-6f) * 0.08838834764831845f;
    }
    __syncthreads();
    sq[j] = qv * sbuf[0];
    __syncthreads();

    float k2 = warp_reduce_sum(kv * kv);
    if ((j & 31) == 0) sbuf[j >> 5] = k2;
    __syncthreads();
    if (j < 32) {
        float t = (j < 4) ? sbuf[j] : 0.0f;
        t = warp_reduce_sum(t);
        if (j == 0) sbuf[0] = rsqrtf(t + 1e-6f);
    }
    __syncthreads();
    sk[j] = kv * sbuf[0];
    __syncthreads();

    float ab = a[h] + dt_bias[h];
    float sp = (ab > 20.0f) ? ab : log1pf(expf(ab));
    float alpha = expf(-expf(A_log[h]) * sp);
    float beta  = 1.0f / (1.0f + expf(-b[h]));

    float* Sh = ssm_state + h * 16384; // 128 * 128
    float v_pred = 0.0f;
    for (int i = 0; i < 128; ++i) {
        v_pred = fmaf(Sh[i * 128 + j], sk[i], v_pred);
    }
    v_pred *= alpha;

    float vh = qkv[4096 + h * 128 + j];
    float delta = beta * (vh - v_pred);

    float out_j = 0.0f;
    for (int i = 0; i < 128; ++i) {
        float s_new = fmaf(sk[i], delta, alpha * Sh[i * 128 + j]);
        Sh[i * 128 + j] = s_new;
        out_j = fmaf(s_new, sq[i], out_j);
    }

    // Fused RMSNormGated: rms_norm(out, lin_norm) * silu(z)
    float o2 = warp_reduce_sum(out_j * out_j);
    if ((j & 31) == 0) sbuf[j >> 5] = o2;
    __syncthreads();
    if (j < 32) {
        float t = (j < 4) ? sbuf[j] : 0.0f;
        t = warp_reduce_sum(t);
        if (j == 0) sbuf[0] = rsqrtf(t / 128.0f + 1e-6f);
    }
    __syncthreads();
    float zv = z[h * 128 + j];
    float silu_z = zv / (1.0f + expf(-zv));
    attn_out[h * 128 + j] = (out_j * sbuf[0] * lin_norm[j]) * silu_z;
}

// Full Attention Q/K Gemma RMSNorm + Partial RoPE (rotary_dim=64, theta=1e7) + KV cache store
// Grid: 20 blocks (0..15 = Q heads, 16..19 = K/V heads), Block: 256 threads
__global__ void full_attn_qknorm_rope_cache_kernel(
    float* __restrict__ q_and_gate,  // [16, 2, 256]
    float* __restrict__ k_buf,       // [4, 256]
    const float* __restrict__ v_buf, // [4, 256]
    const half* __restrict__ q_norm_w,
    const half* __restrict__ k_norm_w,
    half* __restrict__ k_cache,      // [max_ctx, 4, 256]
    half* __restrict__ v_cache,      // [max_ctx, 4, 256]
    int pos
) {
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
        float inv_freq = powf(10000000.0f, -2.0f * (float)pair / 64.0f);
        float ang = (float)pos * inv_freq;
        float c = cosf(ang);
        float s = sinf(ang);
        float x0 = srot[pair];
        float x1 = srot[pair + 32];
        normed = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }

    if (is_q) {
        vec[d] = normed;
    } else {
        int kh = b - 16;
        size_t off = ((size_t)pos * 4 + kh) * 256 + d;
        k_cache[off] = __float2half(normed);
        v_cache[off] = __float2half(v_buf[kh * 256 + d]);
    }
}

// Full Attention online-softmax decode (GQA 16:4) + sigmoid(gate)
// Grid: 16 blocks (qh = 0..15), Block: 256 threads (d = 0..255)
__global__ void full_attn_decode_kernel(
    const float* __restrict__ q_and_gate, // [16, 2, 256]
    const half* __restrict__ k_cache,     // [max_ctx, 4, 256]
    const half* __restrict__ v_cache,     // [max_ctx, 4, 256]
    float* __restrict__ attn_out,         // [16, 256]
    int seq_len
) {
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
    attn_out[qh * 256 + d] = out_val;
}

__global__ void swiglu_kernel(float* __restrict__ gate, const float* __restrict__ up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__global__ void residual_add_kernel(float* __restrict__ x, const float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

// Single-block argmax over vocab logits [VOCAB] (256 threads)
__global__ void argmax_kernel(const float* __restrict__ logits, int n, int32_t* __restrict__ out_idx) {
    __shared__ float sval[256];
    __shared__ int32_t sidx[256];
    int tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    sval[tid] = best_v;
    sidx[tid] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (sval[tid + stride] > sval[tid]) {
                sval[tid] = sval[tid + stride];
                sidx[tid] = sidx[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) *out_idx = sidx[0];
}


static float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

static QuantLinear make_quant_linear(const uint8_t* ptr, int dtype, int N, int K) {
    QuantLinear ql;
    ql.dtype = dtype;
    ql.N = N;
    ql.K = K;
    size_t numel = (size_t)N * (size_t)K;
    if (dtype == 10) { // Q2_DP4A
        size_t n_words = numel / 16;
        ql.view.w_q2_or_lo2 = reinterpret_cast<const uint32_t*>(ptr);
        ql.view.scales      = reinterpret_cast<const half*>(ptr + n_words * 4);
    } else if (dtype == 11) { // Q3_DP4A
        size_t n_words = numel / 16;
        ql.view.w_q2_or_lo2 = reinterpret_cast<const uint32_t*>(ptr);
        ql.view.w_q3_hi1    = reinterpret_cast<const uint16_t*>(ptr + n_words * 4);
        ql.view.scales      = reinterpret_cast<const half*>(ptr + n_words * 6);
    } else if (dtype == 12) { // Q4_DP4A
        size_t n_words = numel / 8;
        ql.view.w_q4   = reinterpret_cast<const uint2*>(ptr);
        ql.view.scales = reinterpret_cast<const half*>(ptr + n_words * 4);
    }
    return ql;
}

static inline void quantize_x(Qwen35Model* m, const float* d_in, int K, int G) {
    quantize_act_q8_kernel<<<K / G, G, 0, m->stream>>>(
        d_in, reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s, G
    );
}

static inline void launch_linear_prequant(Qwen35Model* m, const QuantLinear& ql, float* d_out) {
    if (ql.dtype == 10) {
        launch_gemm_dp4a_v4<QuantFmt::Q2_SM75>(ql.view, m->d_x_q8, m->d_x_s, d_out, 1, ql.N, ql.K, m->stream);
    } else if (ql.dtype == 11) {
        launch_gemm_dp4a_v4<QuantFmt::Q3_SM75>(ql.view, m->d_x_q8, m->d_x_s, d_out, 1, ql.N, ql.K, m->stream);
    } else if (ql.dtype == 12) {
        launch_gemm_dp4a_v4<QuantFmt::Q4_SM75>(ql.view, m->d_x_q8, m->d_x_s, d_out, 1, ql.N, ql.K, m->stream);
    }
}

} // namespace magatama

extern "C" {

MGTM_API int32_t magatama_model_load(
    const char* mgtm_path,
    int32_t max_ctx,
    void** out_handle,
    MgtmModelInfo* out_info
) {
    using namespace magatama;
    if (!mgtm_path || !out_handle) return -1;
    if (max_ctx < 64) max_ctx = 64;
    if (max_ctx > 65536) max_ctx = 65536;

    FILE* fp = std::fopen(mgtm_path, "rb");
    if (!fp) return -2;

    MgtmHeaderRaw hdr;
    if (std::fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) { std::fclose(fp); return -3; }
    if (std::memcmp(hdr.magic, "MGTM\0\0\0\0", 8) != 0 || hdr.version != 1) { std::fclose(fp); return -4; }

    std::vector<MgtmTensorDescRaw> descs(hdr.tensor_count);
    _fseeki64(fp, (long long)hdr.dir_offset, SEEK_SET);
    if (std::fread(descs.data(), sizeof(MgtmTensorDescRaw), hdr.tensor_count, fp) != hdr.tensor_count) {
        std::fclose(fp); return -5;
    }

    std::vector<char> strtab(hdr.strtab_size);
    _fseeki64(fp, (long long)hdr.strtab_offset, SEEK_SET);
    if (std::fread(strtab.data(), 1, hdr.strtab_size, fp) != hdr.strtab_size) {
        std::fclose(fp); return -6;
    }

    auto* m = new Qwen35Model();
    m->max_ctx = max_ctx;
    m->vram_slab_bytes = hdr.vram_size;
    m->host_slab_bytes = hdr.host_size;

    if (cudaSetDevice(0) != cudaSuccess || cudaStreamCreate(&m->stream) != cudaSuccess) {
        delete m; std::fclose(fp); return -7;
    }

    // Allocate single contiguous VRAM slab for all 441 GPU tensors (~2.66 GiB)
    if (cudaMalloc(&m->d_vram_slab, (size_t)hdr.vram_size) != cudaSuccess) {
        delete m; std::fclose(fp); return -8;
    }

    // Stream VRAM slab from disk via 32 MiB pinned staging buffer
    const size_t chunk_sz = 32 * 1024 * 1024;
    uint8_t* stage = nullptr;
    if (cudaMallocHost(&stage, chunk_sz) != cudaSuccess) {
        cudaFree(m->d_vram_slab); delete m; std::fclose(fp); return -9;
    }
    _fseeki64(fp, (long long)hdr.vram_offset, SEEK_SET);
    uint64_t copied = 0;
    while (copied < hdr.vram_size) {
        size_t to_read = (size_t)std::min<uint64_t>(chunk_sz, hdr.vram_size - copied);
        if (std::fread(stage, 1, to_read, fp) != to_read) {
            cudaFreeHost(stage); cudaFree(m->d_vram_slab); delete m; std::fclose(fp); return -10;
        }
        if (cudaMemcpy(m->d_vram_slab + copied, stage, to_read, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFreeHost(stage); cudaFree(m->d_vram_slab); delete m; std::fclose(fp); return -11;
        }
        copied += to_read;
    }
    cudaFreeHost(stage);

    // Load HOST_PINNED slab (embed_tokens Q8_0 ~1.006 GiB) into host RAM
    m->h_host_slab = (uint8_t*)std::malloc((size_t)hdr.host_size);
    if (!m->h_host_slab) {
        cudaFree(m->d_vram_slab); delete m; std::fclose(fp); return -12;
    }
    _fseeki64(fp, (long long)hdr.host_offset, SEEK_SET);
    if (std::fread(m->h_host_slab, 1, (size_t)hdr.host_size, fp) != (size_t)hdr.host_size) {
        std::free(m->h_host_slab); cudaFree(m->d_vram_slab); delete m; std::fclose(fp); return -13;
    }
    std::fclose(fp);

    // Resolve all tensor pointers
    for (int l = 0; l < Qwen35Model::NUM_LAYERS; ++l) {
        m->layers[l].is_full_attn = ((l % 4) == 3);
    }

    for (const auto& d : descs) {
        std::string name(strtab.data() + d.name_offset, d.name_len);
        const uint8_t* ptr = (d.location == 0)
            ? (m->d_vram_slab + (d.data_offset - hdr.vram_offset))
            : (m->h_host_slab + (d.data_offset - hdr.host_offset));
        int N = (int)d.shape[0];
        int K = (d.ndim >= 2) ? (int)d.shape[1] : 1;

        if (name == "model.language_model.embed_tokens.weight") {
            m->h_embed_q = reinterpret_cast<const int8_t*>(ptr);
            m->h_embed_s = reinterpret_cast<const uint16_t*>(ptr + (size_t)N * (size_t)K);
        } else if (name == "model.language_model.norm.weight") {
            m->d_final_norm = reinterpret_cast<const half*>(ptr);
        } else if (name == "lm_head.weight") {
            m->lm_head = make_quant_linear(ptr, d.dtype, N, K);
        } else if (name.rfind("model.language_model.layers.", 0) == 0) {
            const char* p = name.c_str() + 28;
            char* endp = nullptr;
            int l = (int)std::strtol(p, &endp, 10);
            if (l < 0 || l >= Qwen35Model::NUM_LAYERS || !endp || *endp != '.') continue;
            std::string sub(endp + 1);
            auto& L = m->layers[l];
            if (sub == "input_layernorm.weight") L.input_layernorm = reinterpret_cast<const half*>(ptr);
            else if (sub == "post_attention_layernorm.weight") L.post_attn_layernorm = reinterpret_cast<const half*>(ptr);
            else if (sub == "linear_attn.in_proj_qkv.weight") L.in_proj_qkv = make_quant_linear(ptr, d.dtype, N, K);
            else if (sub == "linear_attn.in_proj_z.weight")   L.in_proj_z   = make_quant_linear(ptr, d.dtype, N, K);
            else if (sub == "linear_attn.out_proj.weight")    L.out_proj    = make_quant_linear(ptr, d.dtype, N, K);
            else if (sub == "linear_attn.in_proj_a.weight")   L.in_proj_a   = reinterpret_cast<const half*>(ptr);
            else if (sub == "linear_attn.in_proj_b.weight")   L.in_proj_b   = reinterpret_cast<const half*>(ptr);
            else if (sub == "linear_attn.conv1d.weight")      L.conv1d_w    = reinterpret_cast<const half*>(ptr);
            else if (sub == "linear_attn.A_log")              L.A_log       = reinterpret_cast<const float*>(ptr);
            else if (sub == "linear_attn.dt_bias")            L.dt_bias     = reinterpret_cast<const float*>(ptr);
            else if (sub == "linear_attn.norm.weight")        L.lin_norm    = reinterpret_cast<const float*>(ptr);
            else if (sub == "self_attn.q_proj.weight")        L.q_proj      = make_quant_linear(ptr, d.dtype, N, K);
            else if (sub == "self_attn.k_proj.weight")        L.k_proj      = make_quant_linear(ptr, d.dtype, N, K);
            else if (sub == "self_attn.v_proj.weight")        L.v_proj      = make_quant_linear(ptr, d.dtype, N, K);
            else if (sub == "self_attn.o_proj.weight")        L.o_proj      = make_quant_linear(ptr, d.dtype, N, K);
            else if (sub == "self_attn.q_norm.weight")        L.q_norm      = reinterpret_cast<const half*>(ptr);
            else if (sub == "self_attn.k_norm.weight")        L.k_norm      = reinterpret_cast<const half*>(ptr);
            else if (sub == "mlp.gate_proj.weight")           L.gate_proj   = make_quant_linear(ptr, d.dtype, N, K);
            else if (sub == "mlp.up_proj.weight")             L.up_proj     = make_quant_linear(ptr, d.dtype, N, K);
            else if (sub == "mlp.down_proj.weight")           L.down_proj   = make_quant_linear(ptr, d.dtype, N, K);
        }
    }

    // Allocate runtime states (24 DeltaNet layers + 8 FullAttn KV caches)
    size_t ssm_elems = 24ULL * 32 * 128 * 128;
    size_t conv_elems = 24ULL * 8192 * 4;
    size_t kv_elems = 8ULL * 2 * (size_t)max_ctx * 4 * 256;
    if (cudaMalloc(&m->d_ssm_slab, ssm_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&m->d_conv_slab, conv_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&m->d_kv_slab, kv_elems * sizeof(half)) != cudaSuccess) {
        magatama_model_free(m); return -14;
    }
    m->vram_state_kv_bytes = ssm_elems * sizeof(float) + conv_elems * sizeof(float) + kv_elems * sizeof(half);

    int lin_idx = 0, full_idx = 0;
    size_t kv_per_layer = (size_t)max_ctx * 4 * 256;
    for (int l = 0; l < Qwen35Model::NUM_LAYERS; ++l) {
        if (m->layers[l].is_full_attn) {
            m->layers[l].k_cache = m->d_kv_slab + (size_t)(full_idx * 2) * kv_per_layer;
            m->layers[l].v_cache = m->d_kv_slab + (size_t)(full_idx * 2 + 1) * kv_per_layer;
            full_idx++;
        } else {
            m->layers[l].ssm_state  = m->d_ssm_slab  + (size_t)lin_idx * 32 * 128 * 128;
            m->layers[l].conv_state = m->d_conv_slab + (size_t)lin_idx * 8192 * 4;
            lin_idx++;
        }
    }

    // Allocate scratch buffers
    cudaMallocHost(&m->h_embed_pinned, Qwen35Model::HIDDEN * sizeof(float));
    cudaMallocHost(&m->h_tok_pinned, sizeof(int32_t));
    cudaMalloc(&m->d_x, Qwen35Model::HIDDEN * sizeof(float));
    cudaMalloc(&m->d_norm, Qwen35Model::HIDDEN * sizeof(float));
    cudaMalloc(&m->d_qkv, 8192 * sizeof(float));
    cudaMalloc(&m->d_z, 4096 * sizeof(float));
    cudaMalloc(&m->d_k, 1024 * sizeof(float));
    cudaMalloc(&m->d_v, 1024 * sizeof(float));
    cudaMalloc(&m->d_a, 32 * sizeof(float));
    cudaMalloc(&m->d_b, 32 * sizeof(float));
    cudaMalloc(&m->d_attn_out, 4096 * sizeof(float));
    cudaMalloc(&m->d_proj, 4096 * sizeof(float));
    cudaMalloc(&m->d_mlp_gate, Qwen35Model::INTER * sizeof(float));
    cudaMalloc(&m->d_mlp_up, Qwen35Model::INTER * sizeof(float));
    cudaMalloc(&m->d_logits, Qwen35Model::VOCAB * sizeof(float));
    cudaMalloc(&m->d_x_q8, (Qwen35Model::INTER / 16) * sizeof(int4));
    cudaMalloc(&m->d_x_s, (Qwen35Model::INTER / 64) * sizeof(float));
    cudaMalloc(&m->d_next_tok, sizeof(int32_t));

    magatama_model_reset(m);

    if (out_info) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        out_info->num_layers = Qwen35Model::NUM_LAYERS;
        out_info->hidden_size = Qwen35Model::HIDDEN;
        out_info->vocab_size = Qwen35Model::VOCAB;
        out_info->max_ctx = max_ctx;
        out_info->vram_weights_bytes = m->vram_slab_bytes;
        out_info->vram_state_kv_bytes = m->vram_state_kv_bytes;
        out_info->host_embed_bytes = m->host_slab_bytes;
        out_info->free_vram_after_load = (uint64_t)free_b;
    }
    *out_handle = m;
    return 0;
}

MGTM_API int32_t magatama_model_reset(void* handle) {
    using namespace magatama;
    if (!handle) return -1;
    auto* m = static_cast<Qwen35Model*>(handle);
    cudaMemsetAsync(m->d_ssm_slab, 0, 24ULL * 32 * 128 * 128 * sizeof(float), m->stream);
    cudaMemsetAsync(m->d_conv_slab, 0, 24ULL * 8192 * 4 * sizeof(float), m->stream);
    cudaStreamSynchronize(m->stream);
    return 0;
}

MGTM_API void magatama_model_free(void* handle) {
    using namespace magatama;
    if (!handle) return;
    auto* m = static_cast<Qwen35Model*>(handle);
    if (m->d_vram_slab) cudaFree(m->d_vram_slab);
    if (m->h_host_slab) std::free(m->h_host_slab);
    if (m->d_ssm_slab) cudaFree(m->d_ssm_slab);
    if (m->d_conv_slab) cudaFree(m->d_conv_slab);
    if (m->d_kv_slab) cudaFree(m->d_kv_slab);
    if (m->h_embed_pinned) cudaFreeHost(m->h_embed_pinned);
    if (m->h_tok_pinned) cudaFreeHost(m->h_tok_pinned);
    if (m->d_x) cudaFree(m->d_x);
    if (m->d_norm) cudaFree(m->d_norm);
    if (m->d_qkv) cudaFree(m->d_qkv);
    if (m->d_z) cudaFree(m->d_z);
    if (m->d_k) cudaFree(m->d_k);
    if (m->d_v) cudaFree(m->d_v);
    if (m->d_a) cudaFree(m->d_a);
    if (m->d_b) cudaFree(m->d_b);
    if (m->d_attn_out) cudaFree(m->d_attn_out);
    if (m->d_proj) cudaFree(m->d_proj);
    if (m->d_mlp_gate) cudaFree(m->d_mlp_gate);
    if (m->d_mlp_up) cudaFree(m->d_mlp_up);
    if (m->d_logits) cudaFree(m->d_logits);
    if (m->d_x_q8) cudaFree(m->d_x_q8);
    if (m->d_x_s) cudaFree(m->d_x_s);
    if (m->d_next_tok) cudaFree(m->d_next_tok);
    if (m->stream) cudaStreamDestroy(m->stream);
    delete m;
}

MGTM_API int32_t magatama_model_step(
    void* handle,
    int32_t token_id,
    int32_t pos,
    int32_t compute_logits,
    int32_t* out_next_token,
    float* out_step_ms
) {
    using namespace magatama;
    if (!handle || token_id < 0 || token_id >= Qwen35Model::VOCAB) return -1;
    auto* m = static_cast<Qwen35Model*>(handle);
    if (pos < 0 || pos >= m->max_ctx) return -2;

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0, m->stream);

    // 1. Dequantize Q8_0 embedding row on CPU -> H2D async
    const int8_t* qrow = m->h_embed_q + (size_t)token_id * Qwen35Model::HIDDEN;
    const uint16_t* srow = m->h_embed_s + (size_t)token_id * (Qwen35Model::HIDDEN / 32);
    for (int g = 0; g < Qwen35Model::HIDDEN / 32; ++g) {
        float sc = fp16_bits_to_f32(srow[g]);
        const int base = g * 32;
        for (int i = 0; i < 32; ++i) {
            m->h_embed_pinned[base + i] = (float)qrow[base + i] * sc;
        }
    }
    cudaMemcpyAsync(m->d_x, m->h_embed_pinned, Qwen35Model::HIDDEN * sizeof(float), cudaMemcpyHostToDevice, m->stream);

    // 2. 32 Hybrid Layers
    for (int l = 0; l < Qwen35Model::NUM_LAYERS; ++l) {
        const auto& L = m->layers[l];
        rmsnorm_gemma_kernel<<<1, 256, 0, m->stream>>>(m->d_x, L.input_layernorm, m->d_norm, Qwen35Model::HIDDEN, Qwen35Model::RMS_EPS);

        if (!L.is_full_attn) {
            // Gated DeltaNet
            quantize_x(m, m->d_norm, Qwen35Model::HIDDEN, (L.in_proj_qkv.dtype == 10) ? 64 : 128);
            launch_linear_prequant(m, L.in_proj_qkv, m->d_qkv);
            if (L.in_proj_z.dtype != L.in_proj_qkv.dtype) {
                quantize_x(m, m->d_norm, Qwen35Model::HIDDEN, (L.in_proj_z.dtype == 10) ? 64 : 128);
            }
            launch_linear_prequant(m, L.in_proj_z, m->d_z);
            fp16_matvec_kernel<<<32, 32, 0, m->stream>>>(L.in_proj_a, m->d_norm, m->d_a, 32, Qwen35Model::HIDDEN);
            fp16_matvec_kernel<<<32, 32, 0, m->stream>>>(L.in_proj_b, m->d_norm, m->d_b, 32, Qwen35Model::HIDDEN);

            deltanet_conv_silu_kernel<<<8192 / 256, 256, 0, m->stream>>>(m->d_qkv, L.conv1d_w, L.conv_state, 8192);
            deltanet_recurrence_gated_norm_kernel<<<32, 128, 0, m->stream>>>(
                m->d_qkv, m->d_z, m->d_a, m->d_b, L.A_log, L.dt_bias, L.lin_norm, L.ssm_state, m->d_attn_out
            );
            quantize_x(m, m->d_attn_out, Qwen35Model::HIDDEN, (L.out_proj.dtype == 10) ? 64 : 128);
            launch_linear_prequant(m, L.out_proj, m->d_proj);
        } else {
            // Gated Full Attention (GQA 16:4 + Partial RoPE 64)
            quantize_x(m, m->d_norm, Qwen35Model::HIDDEN, (L.q_proj.dtype == 10) ? 64 : 128);
            launch_linear_prequant(m, L.q_proj, m->d_qkv);
            launch_linear_prequant(m, L.k_proj, m->d_k);
            launch_linear_prequant(m, L.v_proj, m->d_v);

            full_attn_qknorm_rope_cache_kernel<<<20, 256, 0, m->stream>>>(
                m->d_qkv, m->d_k, m->d_v, L.q_norm, L.k_norm, L.k_cache, L.v_cache, pos
            );
            full_attn_decode_kernel<<<16, 256, 0, m->stream>>>(
                m->d_qkv, L.k_cache, L.v_cache, m->d_attn_out, pos + 1
            );
            quantize_x(m, m->d_attn_out, Qwen35Model::HIDDEN, (L.o_proj.dtype == 10) ? 64 : 128);
            launch_linear_prequant(m, L.o_proj, m->d_proj);
        }
        residual_add_kernel<<<Qwen35Model::HIDDEN / 256, 256, 0, m->stream>>>(m->d_x, m->d_proj, Qwen35Model::HIDDEN);

        // MLP (SwiGLU)
        rmsnorm_gemma_kernel<<<1, 256, 0, m->stream>>>(m->d_x, L.post_attn_layernorm, m->d_norm, Qwen35Model::HIDDEN, Qwen35Model::RMS_EPS);
        quantize_x(m, m->d_norm, Qwen35Model::HIDDEN, (L.gate_proj.dtype == 10) ? 64 : 128);
        launch_linear_prequant(m, L.gate_proj, m->d_mlp_gate);
        launch_linear_prequant(m, L.up_proj, m->d_mlp_up);
        swiglu_kernel<<<Qwen35Model::INTER / 256, 256, 0, m->stream>>>(m->d_mlp_gate, m->d_mlp_up, Qwen35Model::INTER);
        quantize_x(m, m->d_mlp_gate, Qwen35Model::INTER, (L.down_proj.dtype == 10) ? 64 : 128);
        launch_linear_prequant(m, L.down_proj, m->d_proj);
        residual_add_kernel<<<Qwen35Model::HIDDEN / 256, 256, 0, m->stream>>>(m->d_x, m->d_proj, Qwen35Model::HIDDEN);
    }

    // 3. Final Norm + LM Head (only when requested)
    if (compute_logits) {
        rmsnorm_gemma_kernel<<<1, 256, 0, m->stream>>>(m->d_x, m->d_final_norm, m->d_norm, Qwen35Model::HIDDEN, Qwen35Model::RMS_EPS);
        quantize_x(m, m->d_norm, Qwen35Model::HIDDEN, (m->lm_head.dtype == 10) ? 64 : 128);
        launch_linear_prequant(m, m->lm_head, m->d_logits);
        argmax_kernel<<<1, 256, 0, m->stream>>>(m->d_logits, Qwen35Model::VOCAB, m->d_next_tok);
        cudaMemcpyAsync(m->h_tok_pinned, m->d_next_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, m->stream);
    }

    cudaEventRecord(ev1, m->stream);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);

    if (out_step_ms) *out_step_ms = ms;
    if (out_next_token) *out_next_token = compute_logits ? *(m->h_tok_pinned) : -1;
    return 0;
}

} // extern "C"
