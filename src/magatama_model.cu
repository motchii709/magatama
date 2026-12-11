#include "magatama_cuda.h"
#include "mgtm_mmap.hpp"
#include "gemm_dp4a_v4.cuh"

#ifndef _WIN32
#define _fseeki64 fseeko
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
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
    static constexpr int MAX_BATCH = 16;
    static constexpr int LM_CHUNK = 4;
    static constexpr int MAX_TAPS = 9;

    int max_ctx = 4096;
    cudaStream_t stream = nullptr;

    uint8_t* d_vram_slab = nullptr;
    uint64_t vram_slab_bytes = 0;
    const uint8_t* h_host_slab = nullptr;
    uint64_t host_slab_bytes = 0;
    MappedFile host_mmap;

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

    // Lazy speculative rollback snapshots (allocated on first snapshot_state or warmup)
    // When resident in VRAM (!backup_on_host), d_ssm_backup / d_conv_backup serve as
    // Ping-Pong Bank 1 for 0ms pointer-flip rollback (Issue #24).
    float* d_ssm_backup = nullptr;
    float* d_conv_backup = nullptr;
    bool   backup_on_host = false;
    bool   dn_pingpong_active = false;
    int32_t dn_active_bank    = 0;
    int32_t dn_snapshot_bank  = 0;
    bool   dn_spec_armed      = false;
    bool   dn_has_shadow      = false;
    float** d_dn_ptrs         = nullptr; // [4]: ssm_in, ssm_out, conv_in, conv_out
    float** h_dn_ptrs_pin     = nullptr; // [4] pinned staging
    // Bit-exact FP32 DeltaNet raw (qkv, a, b) capture for fast DeltaNet-only partial rollback
    float* d_dn_qkv_save = nullptr; // [24, MAX_BATCH, 8192] FP32 (12 MiB)
    float* d_dn_ab_save  = nullptr; // [24, 2, MAX_BATCH, 32] FP32 (96 KiB)
    bool   dn_save_on_host = false;

    // Hidden-state tap configuration & buffer ([MAX_TAPS, MAX_BATCH, HIDDEN])
    int32_t tap_layers[MAX_TAPS] = {};
    int32_t tap_layer_to_slot[NUM_LAYERS] = {};
    int32_t num_taps = 0;
    float*  d_tap_buf = nullptr;

    // Activation scratch buffers
    float* h_embed_pinned = nullptr; // [4096]
    int32_t* h_tok_pinned = nullptr; // [1]
    int32_t* h_pos_pinned = nullptr; // [1]
    int32_t* d_pos = nullptr;        // [1]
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
    float* d_arg_v = nullptr;        // [16 * 112]
    int32_t* d_arg_i = nullptr;      // [16 * 112]
    int32_t* d_next_tok = nullptr;   // [16]

    // GPU Temperature / Top-k / Top-p sampling state (Issue #27)
    static constexpr int SAMPLE_TOPK_BLOCKS = 32;
    static constexpr int SAMPLE_TOPK_CAP    = 64;
    MgtmSamplingParams sampling{0.0f, 1.0f, 0, 0x9E3779B97F4A7C15ULL};
    uint64_t  sample_step = 0;
    float*    d_sample_v = nullptr;          // [SAMPLE_TOPK_BLOCKS * SAMPLE_TOPK_CAP]
    int32_t*  d_sample_i = nullptr;          // [SAMPLE_TOPK_BLOCKS * SAMPLE_TOPK_CAP]
    uint64_t* d_sample_step = nullptr;       // [1]
    uint64_t* h_sample_step_pin = nullptr;   // [1]

    // Persistent timing events & CUDA Graphs
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    cudaGraphExec_t graph_logits_exec = nullptr;
    cudaGraphExec_t graph_nologits_exec = nullptr;
    // Cached CUDA Graphs for step_batch: [m_idx(0..4)][want_logits][has_taps][save_dn]
    cudaGraphExec_t batch_graph_exec[5][2][2][2] = {};

    // Per-layer contiguous VRAM spans (byte offsets into d_vram_slab) for VRAM Shared Ping-Pong
    uint64_t layer_vram_begin[NUM_LAYERS] = {};
    uint64_t layer_vram_end[NUM_LAYERS] = {};
    bool     layer_vram_exclusive[NUM_LAYERS] = {};

    // VRAM Shared Ping-Pong state (Target layers swap_base..swap_base+swap_k-1 <-> DFlash overflow layers 0..swap_k-1)
    static constexpr int MAX_SWAP_LAYERS = 6;
    int          swap_k = 0;
    int          swap_base = 0;
    uint8_t*     swap_vram[MAX_SWAP_LAYERS] = {};
    size_t       swap_target_bytes[MAX_SWAP_LAYERS] = {};
    uint8_t*     h_target_swap_src[MAX_SWAP_LAYERS] = {};
    uint8_t*     h_dflash_swap_src[MAX_SWAP_LAYERS] = {}; // owned by DFlashDrafter
    size_t       swap_dflash_bytes[MAX_SWAP_LAYERS] = {};
    uint8_t*     d_swap_dn_tiny = nullptr; // tiny (~321 KiB) resident copy of conv1d_w/A_log/dt_bias for rollback_deltanet
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t  ev_target_layer_done[MAX_SWAP_LAYERS] = {};
    cudaEvent_t  ev_dflash_layer_ready[MAX_SWAP_LAYERS] = {};
    cudaEvent_t  ev_dflash_layer_done[MAX_SWAP_LAYERS] = {};
    cudaEvent_t  ev_target_layer_ready[MAX_SWAP_LAYERS] = {};
    bool         dflash_owns_swap = false;
    bool         dflash_prefetch_inflight = false;
    bool         target_restore_inflight = false;

    // Split prefix + per-layer + suffix CUDA Graphs for step_batch when swap_k > 0
    cudaGraphExec_t batch_swap_prefix_graph[5][2][2] = {};                // [m_idx][has_taps][save_dn]
    cudaGraphExec_t batch_swap_layer_graph[5][MAX_SWAP_LAYERS][2][2] = {}; // [m_idx][s][has_taps][save_dn]
    cudaGraphExec_t batch_swap_suffix_graph[5][2][2][2] = {};              // [m_idx][want_logits][has_taps][save_dn]

    // Async full-duplex snapshot stream & CUDA Graph for 48-kernel DeltaNet rollback
    cudaStream_t    snap_stream       = nullptr;
    cudaEvent_t     ev_snapshot_start = nullptr;
    cudaEvent_t     ev_snapshot_done  = nullptr;
    bool            snapshot_inflight = false;
    int32_t*        d_replay_n        = nullptr;
    int32_t*        h_replay_n_pin    = nullptr;
    cudaGraphExec_t rollback_graph_exec = nullptr;

    std::atomic<bool> embed_preload_stop{false};
    std::thread       embed_preload_thread;
};

static inline void swap_destroy_batch_graphs(Qwen35Model* m) {
    for (int mi = 0; mi < 5; ++mi) {
        for (int wl = 0; wl < 2; ++wl) {
            for (int ht = 0; ht < 2; ++ht) {
                for (int sd = 0; sd < 2; ++sd) {
                    if (m->batch_graph_exec[mi][wl][ht][sd]) {
                        cudaGraphExecDestroy(m->batch_graph_exec[mi][wl][ht][sd]);
                        m->batch_graph_exec[mi][wl][ht][sd] = nullptr;
                    }
                    if (m->batch_swap_suffix_graph[mi][wl][ht][sd]) {
                        cudaGraphExecDestroy(m->batch_swap_suffix_graph[mi][wl][ht][sd]);
                        m->batch_swap_suffix_graph[mi][wl][ht][sd] = nullptr;
                    }
                }
            }
        }
        for (int ht = 0; ht < 2; ++ht) {
            for (int sd = 0; sd < 2; ++sd) {
                if (m->batch_swap_prefix_graph[mi][ht][sd]) {
                    cudaGraphExecDestroy(m->batch_swap_prefix_graph[mi][ht][sd]);
                    m->batch_swap_prefix_graph[mi][ht][sd] = nullptr;
                }
            }
        }
        for (int s = 0; s < Qwen35Model::MAX_SWAP_LAYERS; ++s) {
            for (int ht = 0; ht < 2; ++ht) {
                for (int sd = 0; sd < 2; ++sd) {
                    if (m->batch_swap_layer_graph[mi][s][ht][sd]) {
                        cudaGraphExecDestroy(m->batch_swap_layer_graph[mi][s][ht][sd]);
                        m->batch_swap_layer_graph[mi][s][ht][sd] = nullptr;
                    }
                }
            }
        }
    }
}

static inline void swap_ensure_target_all(Qwen35Model* m) {
    if (m->swap_k <= 0) return;
    if (m->target_restore_inflight) {
        cudaStreamWaitEvent(m->stream, m->ev_target_layer_ready[m->swap_k - 1], 0);
        m->target_restore_inflight = false;
        m->dflash_owns_swap = false;
        return;
    }
    if (m->dflash_owns_swap) {
        if (m->dflash_prefetch_inflight) {
            cudaStreamWaitEvent(m->copy_stream, m->ev_dflash_layer_ready[m->swap_k - 1], 0);
            m->dflash_prefetch_inflight = false;
        }
        cudaEventRecord(m->ev_dflash_layer_done[0], m->stream);
        cudaStreamWaitEvent(m->copy_stream, m->ev_dflash_layer_done[0], 0);
        for (int s = 0; s < m->swap_k; ++s) {
            cudaMemcpyAsync(
                m->swap_vram[s], m->h_target_swap_src[s],
                m->swap_target_bytes[s], cudaMemcpyHostToDevice, m->copy_stream
            );
            cudaEventRecord(m->ev_target_layer_ready[s], m->copy_stream);
        }
        cudaStreamWaitEvent(m->stream, m->ev_target_layer_ready[m->swap_k - 1], 0);
        m->dflash_owns_swap = false;
    }
}

static inline void swap_ensure_dflash_all(Qwen35Model* m) {
    if (m->swap_k <= 0) return;
    if (m->dflash_prefetch_inflight) {
        cudaStreamWaitEvent(m->stream, m->ev_dflash_layer_ready[m->swap_k - 1], 0);
        m->dflash_prefetch_inflight = false;
        m->dflash_owns_swap = true;
        return;
    }
    if (!m->dflash_owns_swap || m->target_restore_inflight) {
        if (m->target_restore_inflight) {
            cudaStreamWaitEvent(m->copy_stream, m->ev_target_layer_ready[m->swap_k - 1], 0);
            m->target_restore_inflight = false;
        }
        cudaEventRecord(m->ev_target_layer_done[0], m->stream);
        cudaStreamWaitEvent(m->copy_stream, m->ev_target_layer_done[0], 0);
        for (int s = 0; s < m->swap_k; ++s) {
            cudaMemcpyAsync(
                m->swap_vram[s], m->h_dflash_swap_src[s],
                m->swap_dflash_bytes[s], cudaMemcpyHostToDevice, m->copy_stream
            );
            cudaEventRecord(m->ev_dflash_layer_ready[s], m->copy_stream);
        }
        cudaStreamWaitEvent(m->stream, m->ev_dflash_layer_ready[m->swap_k - 1], 0);
        m->dflash_owns_swap = true;
    }
}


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

#include "../kernels/spec_batch_kernels.cuh"

__global__ void quantize_act_q8_batch_kernel(
    const float* __restrict__ x,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_s,
    int K,
    int G
) {
    const int g = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int base = m * K + g * G;
    float v = x[base + tid];
    float amax = fabsf(v);

    __shared__ float smax[4];
    amax = warp_reduce_max(amax);
    if ((tid & 31) == 0) smax[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32) {
        int nwarps = G >> 5;
        float mx = (tid < nwarps) ? smax[tid] : 0.0f;
        mx = warp_reduce_max(mx);
        if (tid == 0) smax[0] = fmaxf(mx / 127.0f, 1e-8f);
    }
    __syncthreads();
    float s = smax[0];
    if (tid == 0) x_s[m * (K / G) + g] = s;
    int q = __float2int_rn(v / s);
    q = max(-127, min(127, q));
    x_q8[base + tid] = (int8_t)q;
}

__global__ void add_and_tap_batch_kernel(
    float* __restrict__ x,
    const float* __restrict__ add_y,
    float* __restrict__ tap_dst,
    int dim
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t off = (size_t)m * dim;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = x[off + i] + add_y[off + i];
        x[off + i] = v;
        if (tap_dst) tap_dst[off + i] = v;
    }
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

// Fused [optional residual_add] + Gemma RMSNorm + Q8 quantization (+ optional FP32 norm write)
// Single block of 256 threads; G is 64 or 128.
template <int G>
__global__ void rmsnorm_gemma_quant_q8_kernel(
    float* __restrict__ x,
    const float* __restrict__ add_src, // nullable
    const half* __restrict__ w,
    float* __restrict__ y_fp32,        // nullable
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_s,
    int dim,
    float eps
) {
    __shared__ float ssum[8];
    __shared__ float smax[4][4];
    const int tid = threadIdx.x;

    float sum = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        float v = x[i];
        if (add_src) {
            v += add_src[i];
            x[i] = v;
        }
        sum += v * v;
    }
    sum = warp_reduce_sum(sum);
    if ((tid & 31) == 0) ssum[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float t = (tid < 8) ? ssum[tid] : 0.0f;
        t = warp_reduce_sum(t);
        if (tid == 0) ssum[0] = rsqrtf(t / (float)dim + eps);
    }
    __syncthreads();
    const float inv_rms = ssum[0];

    constexpr int GROUPS_PER_ITER = 256 / G;
    constexpr int WARPS_PER_GRP   = G / 32;
    const int grp_in_blk  = tid / G;
    const int lane_in_grp = tid % G;
    const int warp_in_grp = lane_in_grp >> 5;

    for (int base = 0; base < dim; base += 256) {
        int i = base + tid;
        float val = x[i] * inv_rms * (1.0f + __half2float(__ldg(w + i)));
        if (y_fp32) y_fp32[i] = val;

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
}

// Fused SwiGLU + Q8 group quantization (zero intermediate global write)
// Grid: INTER / G blocks, Block: G threads (64 or 128)
__global__ void swiglu_quant_q8_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_s,
    int G
) {
    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int idx = g * G + tid;
    float gv = gate[idx];
    float v = (gv / (1.0f + expf(-gv))) * up[idx];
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
    x_q8[idx] = (int8_t)q;
}

// Fused small FP16 matvec for DeltaNet in_proj_a & in_proj_b (reads x once)
__global__ void fp16_matvec_ab_kernel(
    const half* __restrict__ Wa,
    const half* __restrict__ Wb,
    const float* __restrict__ x,
    float* __restrict__ ya,
    float* __restrict__ yb,
    int N,
    int K
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const half* wa_row = Wa + (size_t)row * K;
    const half* wb_row = Wb + (size_t)row * K;
    float acc_a = 0.0f;
    float acc_b = 0.0f;
    #pragma unroll 4
    for (int k = lane; k < K; k += 32) {
        float xv = __ldg(x + k);
        acc_a = fmaf(__half2float(__ldg(wa_row + k)), xv, acc_a);
        acc_b = fmaf(__half2float(__ldg(wb_row + k)), xv, acc_b);
    }
    acc_a = warp_reduce_sum(acc_a);
    acc_b = warp_reduce_sum(acc_b);
    if (lane == 0) {
        ya[row] = acc_a;
        yb[row] = acc_b;
    }
}

// Causal depthwise conv1d (kernel=4) + SiLU + state shift (ping-pong aware via d_dn_ptrs)
__global__ void deltanet_conv_silu_kernel(
    float* __restrict__ qkv,
    const half* __restrict__ conv_w,
    float* const* __restrict__ d_dn_ptrs,
    int lin_idx,
    int channels
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const size_t layer_off = (size_t)lin_idx * ((size_t)channels * 4);
    const float* st_in  = d_dn_ptrs[2] + layer_off + (size_t)c * 4;
    float*       st_out = d_dn_ptrs[3] + layer_off + (size_t)c * 4;
    float s0 = st_in[1];
    float s1 = st_in[2];
    float s2 = st_in[3];
    float s3 = qkv[c];
    st_out[0] = s0; st_out[1] = s1; st_out[2] = s2; st_out[3] = s3;
    const half* cw = conv_w + c * 4;
    float v = s0 * __half2float(__ldg(cw + 0))
            + s1 * __half2float(__ldg(cw + 1))
            + s2 * __half2float(__ldg(cw + 2))
            + s3 * __half2float(__ldg(cw + 3));
    qkv[c] = v / (1.0f + expf(-v));
}

// Gated DeltaNet recurrence + fused RMSNormGated(o, norm_w, z) + fused Q8 quant
// Grid: 32 blocks (one per V-head), Block: 128 threads (j = 0..127)
__global__ void deltanet_recurrence_gated_norm_kernel(
    const float* __restrict__ qkv,       // [8192]: Q[2048], K[2048], V[4096]
    const float* __restrict__ z,         // [4096]
    const float* __restrict__ a,         // [32]
    const float* __restrict__ b,         // [32]
    const float* __restrict__ A_log,     // [32]
    const float* __restrict__ dt_bias,   // [32]
    const float* __restrict__ lin_norm,  // [128] (NOT +1)
    float* const* __restrict__ d_dn_ptrs,// [4]: ssm_in, ssm_out, conv_in, conv_out
    int lin_idx,
    int8_t* __restrict__ x_q8,           // [4096]
    float* __restrict__ x_s,             // [4096 / group_size]
    int group_size                       // 64 or 128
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

    const size_t head_off = (size_t)lin_idx * (32ULL * 16384) + (size_t)h * 16384;
    const float* Sh_in  = d_dn_ptrs[0] + head_off;
    float*       Sh_out = d_dn_ptrs[1] + head_off;
    float v_pred = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 128; ++i) {
        v_pred = fmaf(Sh_in[i * 128 + j], sk[i], v_pred);
    }
    v_pred *= alpha;

    float vh = qkv[4096 + h * 128 + j];
    float delta = beta * (vh - v_pred);

    float out_j = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 128; ++i) {
        float s_new = fmaf(sk[i], delta, alpha * Sh_in[i * 128 + j]);
        Sh_out[i * 128 + j] = s_new;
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
    float val = (out_j * sbuf[0] * lin_norm[j]) * silu_z;

    // Fused Q8 quantization (group_size = 128 or 64)
    float amax = warp_reduce_max(fabsf(val));
    if ((j & 31) == 0) sbuf[j >> 5] = amax;
    __syncthreads();
    float sc;
    if (group_size == 128) {
        float m = fmaxf(fmaxf(sbuf[0], sbuf[1]), fmaxf(sbuf[2], sbuf[3]));
        sc = fmaxf(m / 127.0f, 1e-8f);
        if (j == 0) x_s[h] = sc;
    } else {
        int half_id = j >> 6;
        float m = fmaxf(sbuf[half_id * 2], sbuf[half_id * 2 + 1]);
        sc = fmaxf(m / 127.0f, 1e-8f);
        if ((j & 63) == 0) x_s[h * 2 + half_id] = sc;
    }
    int q = __float2int_rn(val / sc);
    q = max(-127, min(127, q));
    x_q8[h * 128 + j] = (int8_t)q;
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
    const int32_t* __restrict__ d_pos
) {
    const int pos = *d_pos;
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

// Vectorized 128-bit (float4/uint4 = 8 halfs/lane) Full Attention online-softmax decode (GQA 16:4) + sigmoid(gate)
// Grid: 16 blocks (qh = 0..15), Block: 32 threads (1 warp -> 0 __syncthreads() in KV loop)
__global__ void full_attn_decode_kernel(
    const float* __restrict__ q_and_gate, // [16, 2, 256]
    const half* __restrict__ k_cache,     // [max_ctx, 4, 256] (512B aligned per head)
    const half* __restrict__ v_cache,     // [max_ctx, 4, 256] (512B aligned per head)
    int8_t* __restrict__ x_q8,            // [4096]
    float* __restrict__ x_s,              // [4096 / group_size]
    int group_size,                       // 64 or 128
    const int32_t* __restrict__ d_pos
) {
    const int seq_len = (*d_pos) + 1;
    const int qh = blockIdx.x;
    const int lane = threadIdx.x; // 0..31 -> 8 contiguous dims per lane
    const int kh = qh >> 2;       // GQA 16:4

    const float4* qg4 = reinterpret_cast<const float4*>(q_and_gate + qh * 512);
    const float4 qv0 = __ldg(qg4 + lane * 2);
    const float4 qv1 = __ldg(qg4 + lane * 2 + 1);
    const float scale = 0.0625f; // 1 / sqrt(256)

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        const size_t base = ((size_t)t * 4 + kh) * 256;
        const uint4 ku = __ldg(reinterpret_cast<const uint4*>(k_cache + base) + lane);
        const float2 k0 = mgtm_unpack_half2_u32(ku.x);
        const float2 k1 = mgtm_unpack_half2_u32(ku.y);
        const float2 k2 = mgtm_unpack_half2_u32(ku.z);
        const float2 k3 = mgtm_unpack_half2_u32(ku.w);

        float dot = qv0.x * k0.x + qv0.y * k0.y + qv0.z * k1.x + qv0.w * k1.y
                  + qv1.x * k2.x + qv1.y * k2.y + qv1.z * k3.x + qv1.w * k3.y;
        dot = warp_reduce_sum(dot);
        float score = __shfl_sync(0xffffffffu, dot, 0) * scale;

        float m_new = fmaxf(m_max, score);
        float exp_old = expf(m_max - m_new);
        float exp_new = expf(score - m_new);

        const uint4 vu = __ldg(reinterpret_cast<const uint4*>(v_cache + base) + lane);
        const float2 v0 = mgtm_unpack_half2_u32(vu.x);
        const float2 v1 = mgtm_unpack_half2_u32(vu.y);
        const float2 v2 = mgtm_unpack_half2_u32(vu.z);
        const float2 v3 = mgtm_unpack_half2_u32(vu.w);

        a0 = a0 * exp_old + exp_new * v0.x;
        a1 = a1 * exp_old + exp_new * v0.y;
        a2 = a2 * exp_old + exp_new * v1.x;
        a3 = a3 * exp_old + exp_new * v1.y;
        a4 = a4 * exp_old + exp_new * v2.x;
        a5 = a5 * exp_old + exp_new * v2.y;
        a6 = a6 * exp_old + exp_new * v3.x;
        a7 = a7 * exp_old + exp_new * v3.y;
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

    // Fused Q8 quantization (group_size = 128 or 64) via warp shuffles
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
    char4* out4 = reinterpret_cast<char4*>(x_q8 + qh * 256);
    out4[lane * 2] = c0;
    out4[lane * 2 + 1] = c1;
}

__global__ void residual_add_kernel(float* __restrict__ x, const float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

// 2-stage multi-block argmax over vocab logits [VOCAB] (28 blocks x 256 threads -> 1 block x 32 threads)
__global__ void argmax_stage1_kernel(
    const float* __restrict__ logits,
    int n,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs
) {
    __shared__ float sval[256];
    __shared__ int32_t sidx[256];
    const int tid = threadIdx.x;
    const int stride_g = gridDim.x * blockDim.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride_g) {
        float v = __ldg(logits + i);
        if (v > best_v) { best_v = v; best_i = i; }
    }
    sval[tid] = best_v;
    sidx[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sval[tid + s] > sval[tid]) {
            sval[tid] = sval[tid + s];
            sidx[tid] = sidx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_vals[blockIdx.x] = sval[0];
        block_idxs[blockIdx.x] = sidx[0];
    }
}

__global__ void argmax_stage2_kernel(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs,
    int num_blocks,
    int32_t* __restrict__ out_idx
) {
    const int lane = threadIdx.x;
    float v = (lane < num_blocks) ? block_vals[lane] : -1e30f;
    int32_t idx = (lane < num_blocks) ? block_idxs[lane] : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, v, off);
        int32_t oi = __shfl_down_sync(0xffffffffu, idx, off);
        if (ov > v) { v = ov; idx = oi; }
    }
    if (lane == 0) *out_idx = idx;
}

// Stateless SplitMix64 -> uniform float in (1e-7f, 1.0f - 1e-7f)
__device__ __forceinline__ float mgtm_splitmix64_u01(uint64_t z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    uint32_t u24 = static_cast<uint32_t>(z >> 40); // 24-bit mantissa
    float u = (static_cast<float>(u24) + 0.5f) * (1.0f / 16777216.0f);
    return fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
}

// Stage 1 Gumbel-Max sampling for pure temperature (top_k == 0, top_p >= 1.0f)
// Grid: 28 blocks x 256 threads -> feeds directly into argmax_stage2_kernel
__global__ void sample_gumbel_stage1_kernel(
    const float* __restrict__ logits,
    int n,
    float inv_temp,
    uint64_t seed,
    const uint64_t* __restrict__ d_step,
    uint64_t row_offset,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs
) {
    __shared__ float sval[256];
    __shared__ int32_t sidx[256];
    const int tid = threadIdx.x;
    const int stride_g = gridDim.x * blockDim.x;
    const uint64_t step_mix = (seed ^ ((*d_step + row_offset) * 0x9E3779B97F4A7C15ULL));

    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride_g) {
        float u = mgtm_splitmix64_u01(step_mix ^ (static_cast<uint64_t>(i) * 0xD1B54A32D192ED03ULL));
        float gumbel = -logf(-logf(u));
        float v = __ldg(logits + i) * inv_temp + gumbel;
        if (v > best_v) { best_v = v; best_i = i; }
    }
    sval[tid] = best_v;
    sidx[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sval[tid + s] > sval[tid]) {
            sval[tid] = sval[tid + s];
            sidx[tid] = sidx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_vals[blockIdx.x] = sval[0];
        block_idxs[blockIdx.x] = sidx[0];
    }
}

// Stage 1 Exact Per-Block Top-K extraction (K <= 64) in shared memory (0 stack bytes)
// Grid: 32 blocks x 256 threads
__global__ void sample_block_topk_kernel(
    const float* __restrict__ logits,
    int n,
    int K,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_idxs
) {
    __shared__ float s_top_v[64];
    __shared__ int32_t s_top_i[64];
    __shared__ float s_rv[256];
    __shared__ int32_t s_ri[256];

    const int tid = threadIdx.x;
    const int stride_g = gridDim.x * blockDim.x;
    if (tid < K) {
        s_top_v[tid] = -1e30f;
        s_top_i[tid] = 0;
    }
    __syncthreads();

    for (int base = blockIdx.x * blockDim.x; base < n; base += stride_g) {
        int idx = base + tid;
        float val = (idx < n) ? __ldg(logits + idx) : -1e30f;
        // Repeatedly peel any element in this 256-wide chunk exceeding current K-th threshold
        for (;;) {
            float thresh = s_top_v[K - 1];
            float cand_v = (val > thresh) ? val : -1e30f;
            s_rv[tid] = cand_v;
            s_ri[tid] = tid;
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s && s_rv[tid + s] > s_rv[tid]) {
                    s_rv[tid] = s_rv[tid + s];
                    s_ri[tid] = s_ri[tid + s];
                }
                __syncthreads();
            }
            float best_v = s_rv[0];
            if (best_v <= thresh) break;
            int win_tid = s_ri[0];
            if (tid == win_tid) val = -1e30f;
            if (tid == 0) {
                int win_idx = base + win_tid;
                int pos = K - 1;
                while (pos > 0 && best_v > s_top_v[pos - 1]) {
                    s_top_v[pos] = s_top_v[pos - 1];
                    s_top_i[pos] = s_top_i[pos - 1];
                    --pos;
                }
                s_top_v[pos] = best_v;
                s_top_i[pos] = win_idx;
            }
            __syncthreads();
        }
    }

    if (tid < K) {
        out_vals[blockIdx.x * K + tid] = s_top_v[tid];
        out_idxs[blockIdx.x * K + tid] = s_top_i[tid];
    }
}

// Stage 2 Merge 32*K candidates -> exact global Top-K (<=64) + Temperature Softmax + Top-p Nucleus sample
// Grid: 1 block x 256 threads
__global__ void sample_merge_topkp_kernel(
    const float* __restrict__ in_vals,
    const int32_t* __restrict__ in_idxs,
    int total_cands,
    int K,
    float inv_temp,
    float top_p,
    uint64_t seed,
    const uint64_t* __restrict__ d_step,
    uint64_t row_offset,
    int32_t* __restrict__ out_tok
) {
    __shared__ float s_top_v[64];
    __shared__ int32_t s_top_i[64];
    __shared__ float s_rv[256];
    __shared__ int32_t s_ri[256];

    const int tid = threadIdx.x;
    if (tid < K) {
        s_top_v[tid] = -1e30f;
        s_top_i[tid] = 0;
    }
    __syncthreads();

    for (int base = 0; base < total_cands; base += 256) {
        int idx = base + tid;
        float val = (idx < total_cands) ? in_vals[idx] : -1e30f;
        int32_t tok = (idx < total_cands) ? in_idxs[idx] : 0;
        for (;;) {
            float thresh = s_top_v[K - 1];
            s_rv[tid] = (val > thresh) ? val : -1e30f;
            s_ri[tid] = tid;
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s && s_rv[tid + s] > s_rv[tid]) {
                    s_rv[tid] = s_rv[tid + s];
                    s_ri[tid] = s_ri[tid + s];
                }
                __syncthreads();
            }
            float best_v = s_rv[0];
            if (best_v <= thresh) break;
            int win_tid = s_ri[0];
            if (tid == win_tid) {
                val = -1e30f;
                s_ri[0] = tok; // pass winning vocab id to tid 0
            }
            __syncthreads();
            if (tid == 0) {
                int32_t win_tok = s_ri[0];
                int pos = K - 1;
                while (pos > 0 && best_v > s_top_v[pos - 1]) {
                    s_top_v[pos] = s_top_v[pos - 1];
                    s_top_i[pos] = s_top_i[pos - 1];
                    --pos;
                }
                s_top_v[pos] = best_v;
                s_top_i[pos] = win_tok;
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        float max_v = s_top_v[0];
        float sum_p = 0.0f;
        for (int i = 0; i < K; ++i) {
            float p = (s_top_v[i] > -1e29f) ? expf((s_top_v[i] - max_v) * inv_temp) : 0.0f;
            s_top_v[i] = p;
            sum_p += p;
        }
        if (sum_p <= 0.0f) {
            *out_tok = s_top_i[0];
            return;
        }
        float inv_sum = 1.0f / sum_p;
        int eff_k = K;
        float nuc_sum = 0.0f;
        if (top_p > 0.0f && top_p < 1.0f) {
            for (int i = 0; i < K; ++i) {
                nuc_sum += s_top_v[i] * inv_sum;
                if (nuc_sum >= top_p) {
                    eff_k = i + 1;
                    break;
                }
            }
        } else {
            nuc_sum = 1.0f;
        }
        float u = mgtm_splitmix64_u01(seed ^ ((*d_step + row_offset) * 0x9E3779B97F4A7C15ULL)) * nuc_sum;
        float cdf = 0.0f;
        int32_t chosen = s_top_i[0];
        for (int i = 0; i < eff_k; ++i) {
            cdf += s_top_v[i] * inv_sum;
            if (u <= cdf) {
                chosen = s_top_i[i];
                break;
            }
        }
        *out_tok = chosen;
    }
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

static inline void quantize_x_batch(Qwen35Model* m, const float* d_in, int M, int K, int G) {
    dim3 grid(K / G, M);
    quantize_act_q8_batch_kernel<<<grid, G, 0, m->stream>>>(
        d_in, reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s, K, G
    );
}

static inline void launch_linear_prequant_m(
    Qwen35Model* m,
    const QuantLinear& ql,
    const int4* x_q8_ptr,
    const float* x_s_ptr,
    float* d_out,
    int M
) {
    if (ql.dtype == 10) {
        launch_gemm_dp4a_v4<QuantFmt::Q2_SM75>(ql.view, x_q8_ptr, x_s_ptr, d_out, M, ql.N, ql.K, m->stream);
    } else if (ql.dtype == 11) {
        launch_gemm_dp4a_v4<QuantFmt::Q3_SM75>(ql.view, x_q8_ptr, x_s_ptr, d_out, M, ql.N, ql.K, m->stream);
    } else if (ql.dtype == 12) {
        launch_gemm_dp4a_v4<QuantFmt::Q4_SM75>(ql.view, x_q8_ptr, x_s_ptr, d_out, M, ql.N, ql.K, m->stream);
    }
}

} // namespace magatama

static std::atomic<int32_t> g_vram_margin_mb{-1};

static inline int32_t resolve_vram_margin_mb() {
    int32_t v = g_vram_margin_mb.load(std::memory_order_relaxed);
    if (v >= 0) return v;
    if (const char* env_m = std::getenv("MAGATAMA_VRAM_MARGIN_MB")) {
        int parsed = std::atoi(env_m);
        if (parsed < 0) parsed = 0;
        if (parsed > 4096) parsed = 4096;
        return static_cast<int32_t>(parsed);
    }
#ifdef _WIN32
    return 256; // Reserve 256 MiB for Windows WDDM/DWM to prevent PCIe paging thrashing
#else
    return 128;
#endif
}

extern "C" {

MGTM_API int32_t magatama_set_vram_margin_mb(int32_t margin_mb) {
    if (margin_mb < 0 || margin_mb > 4096) return -1;
    g_vram_margin_mb.store(margin_mb, std::memory_order_relaxed);
    return 0;
}

MGTM_API int32_t magatama_get_vram_margin_mb(void) {
    return resolve_vram_margin_mb();
}

MGTM_API int32_t magatama_model_load(
    const char* mgtm_path,
    int32_t max_ctx,
    void** out_handle,
    MgtmModelInfo* out_info
) {
    using namespace magatama;
    if (!mgtm_path || !out_handle) return -1;
    if (max_ctx < 64 || max_ctx > 262144) return -1;

    FILE* fp = std::fopen(mgtm_path, "rb");
    if (!fp) return -2;

    MgtmHeaderRaw hdr;
    if (std::fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) { std::fclose(fp); return -3; }
    if (std::memcmp(hdr.magic, "MGTM\0\0\0\0", 8) != 0 || hdr.version != 1) { std::fclose(fp); return -4; }

    std::vector<MgtmTensorDescRaw> descs(hdr.tensor_count);
    mgtm_fseek64(fp, (int64_t)hdr.dir_offset, SEEK_SET);
    if (std::fread(descs.data(), sizeof(MgtmTensorDescRaw), hdr.tensor_count, fp) != hdr.tensor_count) {
        std::fclose(fp); return -5;
    }

    std::vector<char> strtab(hdr.strtab_size);
    mgtm_fseek64(fp, (int64_t)hdr.strtab_offset, SEEK_SET);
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

    // Proactive VRAM budget guard (Issue #28): check free GDDR6 before allocating weights + state/KV
    {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const uint64_t ssm_b  = 24ULL * 32 * 128 * 128 * sizeof(float);
            const uint64_t conv_b = 24ULL * 8192 * 4 * sizeof(float);
            const uint64_t kv_b   = 8ULL * 2 * (uint64_t)max_ctx * 4 * 256 * sizeof(half);
            const uint64_t scratch_est = 32ULL << 20;
            const uint64_t req_b = hdr.vram_size + ssm_b + conv_b + kv_b + scratch_est;
            const int32_t margin_mb = resolve_vram_margin_mb();
            const uint64_t margin_b = (uint64_t)margin_mb << 20;
            if (free_b < req_b + margin_b) {
                std::fprintf(stderr,
                    "[VRAM-GUARD] Headroom warning: required=%.1f MiB + margin=%d MiB exceeds free=%.1f MiB (total=%.1f MiB)\n",
                    (double)req_b / (1024.0 * 1024.0), margin_mb,
                    (double)free_b / (1024.0 * 1024.0), (double)total_b / (1024.0 * 1024.0));
                const char* strict_env = std::getenv("MAGATAMA_VRAM_GUARD_STRICT");
                const bool strict = (strict_env && strict_env[0] == '1') || (free_b < hdr.vram_size + margin_b && g_vram_margin_mb.load(std::memory_order_relaxed) > 0);
                if (strict) {
                    cudaStreamDestroy(m->stream);
                    delete m; std::fclose(fp); return -15;
                }
            }
        }
    }

    // Allocate single contiguous VRAM slab for all 441 GPU tensors (~2.66 GiB)
    if (cudaMalloc(&m->d_vram_slab, (size_t)hdr.vram_size) != cudaSuccess) {
        cudaStreamDestroy(m->stream); delete m; std::fclose(fp); return -8;
    }

    // Stream VRAM slab from disk via 32 MiB pinned staging buffer
    const size_t chunk_sz = 32 * 1024 * 1024;
    uint8_t* stage = nullptr;
    if (cudaMallocHost(&stage, chunk_sz) != cudaSuccess) {
        cudaFree(m->d_vram_slab); cudaStreamDestroy(m->stream); delete m; std::fclose(fp); return -9;
    }
    mgtm_fseek64(fp, (int64_t)hdr.vram_offset, SEEK_SET);
    uint64_t copied = 0;
    while (copied < hdr.vram_size) {
        size_t to_read = (size_t)std::min<uint64_t>(chunk_sz, hdr.vram_size - copied);
        if (std::fread(stage, 1, to_read, fp) != to_read) {
            cudaFreeHost(stage); cudaFree(m->d_vram_slab); cudaStreamDestroy(m->stream); delete m; std::fclose(fp); return -10;
        }
        if (cudaMemcpy(m->d_vram_slab + copied, stage, to_read, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFreeHost(stage); cudaFree(m->d_vram_slab); cudaStreamDestroy(m->stream); delete m; std::fclose(fp); return -11;
        }
        copied += to_read;
    }
    cudaFreeHost(stage);

    // Map HOST_PINNED slab (embed_tokens Q8_0 ~1.006 GiB) read-only via unified OS mmap (Issue #31)
    std::fclose(fp);
    fp = nullptr;
    if (hdr.host_size > 0) {
        if (!m->host_mmap.open_slice(mgtm_path, hdr.host_offset, hdr.host_size, true)) {
            cudaFree(m->d_vram_slab); cudaStreamDestroy(m->stream); delete m; return -12;
        }
        m->h_host_slab = m->host_mmap.data();
    }

    // Resolve all tensor pointers & record per-layer VRAM spans
    for (int l = 0; l < Qwen35Model::NUM_LAYERS; ++l) {
        m->layers[l].is_full_attn = ((l % 4) == 3);
        m->layer_vram_begin[l] = UINT64_MAX;
        m->layer_vram_end[l] = 0;
        m->layer_vram_exclusive[l] = false;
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
            if (d.location == 0) {
                uint64_t rel = d.data_offset - hdr.vram_offset;
                uint64_t end = rel + (d.padded_bytes ? d.padded_bytes : d.data_bytes);
                if (rel < m->layer_vram_begin[l]) m->layer_vram_begin[l] = rel;
                if (end > m->layer_vram_end[l]) m->layer_vram_end[l] = end;
            }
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

    // Verify per-layer VRAM spans are exclusive (no non-layer or other-layer tensor overlaps)
    for (int l = 0; l < Qwen35Model::NUM_LAYERS; ++l) {
        if (m->layer_vram_begin[l] < m->layer_vram_end[l]) {
            m->layer_vram_exclusive[l] = true;
        }
    }
    for (const auto& d : descs) {
        if (d.location != 0) continue;
        std::string name(strtab.data() + d.name_offset, d.name_len);
        int owner_l = -1;
        if (name.rfind("model.language_model.layers.", 0) == 0) {
            const char* p = name.c_str() + 28;
            char* endp = nullptr;
            int l = (int)std::strtol(p, &endp, 10);
            if (l >= 0 && l < Qwen35Model::NUM_LAYERS && endp && *endp == '.') owner_l = l;
        }
        uint64_t rel = d.data_offset - hdr.vram_offset;
        uint64_t end = rel + (d.padded_bytes ? d.padded_bytes : d.data_bytes);
        for (int l = 0; l < Qwen35Model::NUM_LAYERS; ++l) {
            if (l == owner_l || !m->layer_vram_exclusive[l]) continue;
            if (rel < m->layer_vram_end[l] && end > m->layer_vram_begin[l]) {
                m->layer_vram_exclusive[l] = false;
            }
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

    // Initialize tap_layer_to_slot to -1
    for (int l = 0; l < Qwen35Model::NUM_LAYERS; ++l) m->tap_layer_to_slot[l] = -1;

    // Allocate scratch buffers (sized for MAX_BATCH=16, lm_head chunked by LM_CHUNK=4)
    constexpr size_t MB = Qwen35Model::MAX_BATCH;
    constexpr size_t LC = Qwen35Model::LM_CHUNK;
    cudaMallocHost(&m->h_embed_pinned, MB * Qwen35Model::HIDDEN * sizeof(float));
    cudaMallocHost(&m->h_tok_pinned, MB * sizeof(int32_t));
    cudaMallocHost(&m->h_pos_pinned, sizeof(int32_t));
    cudaMalloc(&m->d_pos, sizeof(int32_t));
    cudaMalloc(&m->d_x, MB * Qwen35Model::HIDDEN * sizeof(float));
    cudaMalloc(&m->d_norm, MB * Qwen35Model::HIDDEN * sizeof(float));
    cudaMalloc(&m->d_qkv, MB * 8192 * sizeof(float));
    cudaMalloc(&m->d_z, MB * 4096 * sizeof(float));
    cudaMalloc(&m->d_k, MB * 1024 * sizeof(float));
    cudaMalloc(&m->d_v, MB * 1024 * sizeof(float));
    cudaMalloc(&m->d_a, MB * 32 * sizeof(float));
    cudaMalloc(&m->d_b, MB * 32 * sizeof(float));
    cudaMalloc(&m->d_attn_out, MB * 4096 * sizeof(float));
    cudaMalloc(&m->d_proj, MB * 4096 * sizeof(float));
    cudaMalloc(&m->d_mlp_gate, MB * Qwen35Model::INTER * sizeof(float));
    cudaMalloc(&m->d_mlp_up, MB * Qwen35Model::INTER * sizeof(float));
    cudaMalloc(&m->d_logits, LC * Qwen35Model::VOCAB * sizeof(float));
    cudaMalloc(&m->d_x_q8, MB * (Qwen35Model::INTER / 16) * sizeof(int4));
    cudaMalloc(&m->d_x_s, MB * (Qwen35Model::INTER / 64) * sizeof(float));
    cudaMalloc(&m->d_arg_v, MB * 112 * sizeof(float));
    cudaMalloc(&m->d_arg_i, MB * 112 * sizeof(int32_t));
    cudaMalloc(&m->d_next_tok, MB * sizeof(int32_t));
    cudaMalloc(&m->d_sample_v, (size_t)Qwen35Model::SAMPLE_TOPK_BLOCKS * Qwen35Model::SAMPLE_TOPK_CAP * sizeof(float));
    cudaMalloc(&m->d_sample_i, (size_t)Qwen35Model::SAMPLE_TOPK_BLOCKS * Qwen35Model::SAMPLE_TOPK_CAP * sizeof(int32_t));
    cudaMalloc(&m->d_sample_step, sizeof(uint64_t));
    cudaMallocHost(&m->h_sample_step_pin, sizeof(uint64_t));
    *(m->h_sample_step_pin) = 0;
    cudaMemsetAsync(m->d_sample_step, 0, sizeof(uint64_t), m->stream);
    cudaEventCreate(&m->ev0);
    cudaEventCreate(&m->ev1);
    cudaStreamCreateWithFlags(&m->copy_stream, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&m->snap_stream, cudaStreamNonBlocking);
    cudaEventCreateWithFlags(&m->ev_snapshot_start, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&m->ev_snapshot_done, cudaEventDisableTiming);
    cudaMalloc(&m->d_replay_n, sizeof(int32_t));
    cudaMallocHost(&m->h_replay_n_pin, sizeof(int32_t));
    cudaMalloc(&m->d_dn_ptrs, 4 * sizeof(float*));
    cudaMallocHost(&m->h_dn_ptrs_pin, 4 * sizeof(float*));
    for (int s = 0; s < Qwen35Model::MAX_SWAP_LAYERS; ++s) {
        cudaEventCreateWithFlags(&m->ev_target_layer_done[s], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&m->ev_dflash_layer_ready[s], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&m->ev_dflash_layer_done[s], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&m->ev_target_layer_ready[s], cudaEventDisableTiming);
    }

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
#ifdef _WIN32
    {
        const char* pe = std::getenv("MAGATAMA_PRELOAD_EMBED");
        if (!pe || pe[0] != '0') {
            const size_t host_sz = (size_t)hdr.host_size;
            m->embed_preload_thread = std::thread([m, host_sz]() {
                volatile uint8_t acc = 0;
                const uint8_t* p = m->h_host_slab;
                for (size_t off = 0; off < host_sz; off += 4096) {
                    if (m->embed_preload_stop.load(std::memory_order_relaxed)) break;
                    acc ^= p[off];
                }
                (void)acc;
            });
        }
    }
#endif
    *out_handle = m;
    return 0;
}

static inline void sync_dn_ptrs_async(magatama::Qwen35Model* m, int in_bank, int out_bank) {
    if (!m->dn_pingpong_active) {
        in_bank = 0;
        out_bank = 0;
    }
    m->h_dn_ptrs_pin[0] = (in_bank  == 0) ? m->d_ssm_slab  : m->d_ssm_backup;
    m->h_dn_ptrs_pin[1] = (out_bank == 0) ? m->d_ssm_slab  : m->d_ssm_backup;
    m->h_dn_ptrs_pin[2] = (in_bank  == 0) ? m->d_conv_slab : m->d_conv_backup;
    m->h_dn_ptrs_pin[3] = (out_bank == 0) ? m->d_conv_slab : m->d_conv_backup;
    cudaMemcpyAsync(m->d_dn_ptrs, m->h_dn_ptrs_pin, 4 * sizeof(float*), cudaMemcpyHostToDevice, m->stream);
}

MGTM_API int32_t magatama_model_reset(void* handle) {
    using namespace magatama;
    if (!handle) return -1;
    auto* m = static_cast<Qwen35Model*>(handle);
    const size_t ssm_bytes = 24ULL * 32 * 128 * 128 * sizeof(float);
    const size_t conv_bytes = 24ULL * 8192 * 4 * sizeof(float);
    cudaMemsetAsync(m->d_ssm_slab, 0, ssm_bytes, m->stream);
    cudaMemsetAsync(m->d_conv_slab, 0, conv_bytes, m->stream);
    if (m->dn_pingpong_active && m->d_ssm_backup && m->d_conv_backup) {
        cudaMemsetAsync(m->d_ssm_backup, 0, ssm_bytes, m->stream);
        cudaMemsetAsync(m->d_conv_backup, 0, conv_bytes, m->stream);
    }
    m->dn_active_bank = 0;
    m->dn_snapshot_bank = 0;
    m->dn_spec_armed = false;
    m->dn_has_shadow = false;
    m->sample_step = 0;
    sync_dn_ptrs_async(m, 0, 0);
    cudaStreamSynchronize(m->stream);
    return 0;
}

MGTM_API int32_t magatama_model_set_sampling(
    void* handle,
    const MgtmSamplingParams* params
) {
    using namespace magatama;
    if (!handle) return -1;
    auto* m = static_cast<Qwen35Model*>(handle);
    MgtmSamplingParams next{};
    if (params) {
        next.temperature = (params->temperature > 0.0f) ? params->temperature : 0.0f;
        next.top_p = (params->top_p > 0.0f && params->top_p < 1.0f) ? params->top_p : 1.0f;
        next.top_k = (params->top_k > 0) ? params->top_k : 0;
        next.seed  = (params->seed != 0) ? params->seed : 0x9E3779B97F4A7C15ULL;
    } else {
        next.temperature = 0.0f;
        next.top_p = 1.0f;
        next.top_k = 0;
        next.seed  = 0x9E3779B97F4A7C15ULL;
    }
    const bool changed =
        (next.temperature != m->sampling.temperature) ||
        (next.top_p != m->sampling.top_p) ||
        (next.top_k != m->sampling.top_k) ||
        (next.seed != m->sampling.seed);
    m->sampling = next;
    m->sample_step = 0;
    if (changed) {
        // Invalidate logits CUDA Graphs so the next call captures greedy vs sampling cleanly
        if (m->graph_logits_exec) {
            cudaGraphExecDestroy(m->graph_logits_exec);
            m->graph_logits_exec = nullptr;
        }
        swap_destroy_batch_graphs(m);
    }
    return 0;
}

MGTM_API void magatama_model_free(void* handle) {
    using namespace magatama;
    if (!handle) return;
    auto* m = static_cast<Qwen35Model*>(handle);
    m->embed_preload_stop.store(true, std::memory_order_relaxed);
    if (m->embed_preload_thread.joinable()) m->embed_preload_thread.join();
    if (m->graph_logits_exec) cudaGraphExecDestroy(m->graph_logits_exec);
    if (m->graph_nologits_exec) cudaGraphExecDestroy(m->graph_nologits_exec);
    swap_destroy_batch_graphs(m);
    for (int s = 0; s < Qwen35Model::MAX_SWAP_LAYERS; ++s) {
        if (m->h_target_swap_src[s]) cudaFreeHost(m->h_target_swap_src[s]);
        if (m->ev_target_layer_done[s]) cudaEventDestroy(m->ev_target_layer_done[s]);
        if (m->ev_dflash_layer_ready[s]) cudaEventDestroy(m->ev_dflash_layer_ready[s]);
        if (m->ev_dflash_layer_done[s]) cudaEventDestroy(m->ev_dflash_layer_done[s]);
        if (m->ev_target_layer_ready[s]) cudaEventDestroy(m->ev_target_layer_ready[s]);
    }
    if (m->copy_stream) cudaStreamDestroy(m->copy_stream);
    if (m->snap_stream) cudaStreamDestroy(m->snap_stream);
    if (m->ev_snapshot_start) cudaEventDestroy(m->ev_snapshot_start);
    if (m->ev_snapshot_done) cudaEventDestroy(m->ev_snapshot_done);
    if (m->d_replay_n) cudaFree(m->d_replay_n);
    if (m->h_replay_n_pin) cudaFreeHost(m->h_replay_n_pin);
    if (m->d_dn_ptrs) cudaFree(m->d_dn_ptrs);
    if (m->h_dn_ptrs_pin) cudaFreeHost(m->h_dn_ptrs_pin);
    if (m->rollback_graph_exec) cudaGraphExecDestroy(m->rollback_graph_exec);
    if (m->d_swap_dn_tiny) cudaFree(m->d_swap_dn_tiny);
    if (m->ev0) cudaEventDestroy(m->ev0);
    if (m->ev1) cudaEventDestroy(m->ev1);
    if (m->d_vram_slab) cudaFree(m->d_vram_slab);
    m->host_mmap.close();
    m->h_host_slab = nullptr;
    if (m->d_ssm_slab) cudaFree(m->d_ssm_slab);
    if (m->d_conv_slab) cudaFree(m->d_conv_slab);
    if (m->d_kv_slab) cudaFree(m->d_kv_slab);
    if (m->d_ssm_backup) {
        if (m->backup_on_host) cudaFreeHost(m->d_ssm_backup);
        else cudaFree(m->d_ssm_backup);
    }
    if (m->d_conv_backup) {
        if (m->backup_on_host) cudaFreeHost(m->d_conv_backup);
        else cudaFree(m->d_conv_backup);
    }
    if (m->d_dn_qkv_save) {
        if (m->dn_save_on_host) cudaFreeHost(m->d_dn_qkv_save);
        else cudaFree(m->d_dn_qkv_save);
    }
    if (m->d_dn_ab_save) {
        if (m->dn_save_on_host) cudaFreeHost(m->d_dn_ab_save);
        else cudaFree(m->d_dn_ab_save);
    }
    if (m->d_tap_buf) cudaFree(m->d_tap_buf);
    if (m->h_embed_pinned) cudaFreeHost(m->h_embed_pinned);
    if (m->h_tok_pinned) cudaFreeHost(m->h_tok_pinned);
    if (m->h_pos_pinned) cudaFreeHost(m->h_pos_pinned);
    if (m->d_pos) cudaFree(m->d_pos);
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
    if (m->d_arg_v) cudaFree(m->d_arg_v);
    if (m->d_arg_i) cudaFree(m->d_arg_i);
    if (m->d_next_tok) cudaFree(m->d_next_tok);
    if (m->d_sample_v) cudaFree(m->d_sample_v);
    if (m->d_sample_i) cudaFree(m->d_sample_i);
    if (m->d_sample_step) cudaFree(m->d_sample_step);
    if (m->h_sample_step_pin) cudaFreeHost(m->h_sample_step_pin);
    if (m->stream) cudaStreamDestroy(m->stream);
    delete m;
}

static inline void launch_rmsnorm_quant(
    magatama::Qwen35Model* m,
    const float* add_src,
    const half* w,
    float* y_fp32,
    int G
) {
    using namespace magatama;
    if (G == 64) {
        rmsnorm_gemma_quant_q8_kernel<64><<<1, 256, 0, m->stream>>>(
            m->d_x, add_src, w, y_fp32, reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s,
            Qwen35Model::HIDDEN, Qwen35Model::RMS_EPS
        );
    } else {
        rmsnorm_gemma_quant_q8_kernel<128><<<1, 256, 0, m->stream>>>(
            m->d_x, add_src, w, y_fp32, reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s,
            Qwen35Model::HIDDEN, Qwen35Model::RMS_EPS
        );
    }
}

static inline void launch_linear_prequant_m_argmax(
    magatama::Qwen35Model* m,
    const magatama::QuantLinear& ql,
    const int4* x_q8,
    const float* x_s,
    int32_t* out_tok,
    int M
);

static inline void launch_lm_head_select_tokens(
    magatama::Qwen35Model* m,
    const int4* x_q8,
    const float* x_s,
    int32_t* out_tok,
    int M
) {
    using namespace magatama;
    if (m->sampling.temperature <= 0.0f) {
        // Greedy fast path: fused lm_head + argmax (0 d_logits writes, zero overhead)
        launch_linear_prequant_m_argmax(m, m->lm_head, x_q8, x_s, out_tok, M);
        return;
    }
    const float inv_temp = 1.0f / m->sampling.temperature;
    const bool use_topkp = (m->sampling.top_k > 0) || (m->sampling.top_p > 0.0f && m->sampling.top_p < 1.0f);
    int K_eff = (m->sampling.top_k > 0) ? m->sampling.top_k : Qwen35Model::SAMPLE_TOPK_CAP;
    if (K_eff > Qwen35Model::SAMPLE_TOPK_CAP) K_eff = Qwen35Model::SAMPLE_TOPK_CAP;
    if (K_eff < 1) K_eff = 1;

    const int g_lm = (m->lm_head.dtype == 10) ? 64 : 128;
    const size_t xq_stride = (size_t)(m->lm_head.K / 16);
    const size_t xs_stride = (size_t)(m->lm_head.K / g_lm);

    for (int off = 0; off < M; off += Qwen35Model::LM_CHUNK) {
        const int cur_m = (M - off < Qwen35Model::LM_CHUNK) ? (M - off) : Qwen35Model::LM_CHUNK;
        launch_linear_prequant_m(
            m, m->lm_head,
            x_q8 + (size_t)off * xq_stride,
            x_s + (size_t)off * xs_stride,
            m->d_logits, cur_m
        );
        for (int r = 0; r < cur_m; ++r) {
            const float* row_logits = m->d_logits + (size_t)r * Qwen35Model::VOCAB;
            const uint64_t row_off = static_cast<uint64_t>(off + r);
            if (!use_topkp) {
                sample_gumbel_stage1_kernel<<<28, 256, 0, m->stream>>>(
                    row_logits, Qwen35Model::VOCAB, inv_temp,
                    m->sampling.seed, m->d_sample_step, row_off,
                    m->d_arg_v, m->d_arg_i
                );
                argmax_stage2_kernel<<<1, 32, 0, m->stream>>>(
                    m->d_arg_v, m->d_arg_i, 28, out_tok + off + r
                );
            } else {
                sample_block_topk_kernel<<<Qwen35Model::SAMPLE_TOPK_BLOCKS, 256, 0, m->stream>>>(
                    row_logits, Qwen35Model::VOCAB, K_eff,
                    m->d_sample_v, m->d_sample_i
                );
                sample_merge_topkp_kernel<<<1, 256, 0, m->stream>>>(
                    m->d_sample_v, m->d_sample_i,
                    Qwen35Model::SAMPLE_TOPK_BLOCKS * K_eff, K_eff,
                    inv_temp, m->sampling.top_p,
                    m->sampling.seed, m->d_sample_step, row_off,
                    out_tok + off + r
                );
            }
        }
    }
}

static void record_forward_kernels(magatama::Qwen35Model* m, bool compute_logits) {
    using namespace magatama;
    int lin_idx = 0;
    for (int l = 0; l < Qwen35Model::NUM_LAYERS; ++l) {
        const auto& L = m->layers[l];
        const float* prev_proj = (l == 0) ? nullptr : m->d_proj;

        if (!L.is_full_attn) {
            int g_qkv = (L.in_proj_qkv.dtype == 10) ? 64 : 128;
            launch_rmsnorm_quant(m, prev_proj, L.input_layernorm, m->d_norm, g_qkv);
            launch_linear_prequant(m, L.in_proj_qkv, m->d_qkv);
            if (L.in_proj_z.dtype != L.in_proj_qkv.dtype) {
                quantize_x(m, m->d_norm, Qwen35Model::HIDDEN, (L.in_proj_z.dtype == 10) ? 64 : 128);
            }
            launch_linear_prequant(m, L.in_proj_z, m->d_z);
            fp16_matvec_ab_kernel<<<32, 32, 0, m->stream>>>(
                L.in_proj_a, L.in_proj_b, m->d_norm, m->d_a, m->d_b, 32, Qwen35Model::HIDDEN
            );

            deltanet_conv_silu_kernel<<<8192 / 256, 256, 0, m->stream>>>(
                m->d_qkv, L.conv1d_w, m->d_dn_ptrs, lin_idx, 8192
            );
            int g_out = (L.out_proj.dtype == 10) ? 64 : 128;
            deltanet_recurrence_gated_norm_kernel<<<32, 128, 0, m->stream>>>(
                m->d_qkv, m->d_z, m->d_a, m->d_b, L.A_log, L.dt_bias, L.lin_norm, m->d_dn_ptrs, lin_idx,
                reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s, g_out
            );
            launch_linear_prequant(m, L.out_proj, m->d_proj);
            lin_idx++;
        } else {
            int g_q = (L.q_proj.dtype == 10) ? 64 : 128;
            launch_rmsnorm_quant(m, prev_proj, L.input_layernorm, nullptr, g_q);
            launch_linear_prequant(m, L.q_proj, m->d_qkv);
            launch_linear_prequant(m, L.k_proj, m->d_k);
            launch_linear_prequant(m, L.v_proj, m->d_v);

            full_attn_qknorm_rope_cache_kernel<<<20, 256, 0, m->stream>>>(
                m->d_qkv, m->d_k, m->d_v, L.q_norm, L.k_norm, L.k_cache, L.v_cache, m->d_pos
            );
            int g_o = (L.o_proj.dtype == 10) ? 64 : 128;
            full_attn_decode_kernel<<<16, 32, 0, m->stream>>>(
                m->d_qkv, L.k_cache, L.v_cache,
                reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s, g_o, m->d_pos
            );
            launch_linear_prequant(m, L.o_proj, m->d_proj);
        }

        // Fused residual_add + post_attn_layernorm + Q8 quant -> MLP (SwiGLU)
        int g_mlp = (L.gate_proj.dtype == 10) ? 64 : 128;
        launch_rmsnorm_quant(m, m->d_proj, L.post_attn_layernorm, nullptr, g_mlp);
        launch_linear_prequant(m, L.gate_proj, m->d_mlp_gate);
        launch_linear_prequant(m, L.up_proj, m->d_mlp_up);

        int g_dn = (L.down_proj.dtype == 10) ? 64 : 128;
        swiglu_quant_q8_kernel<<<Qwen35Model::INTER / g_dn, g_dn, 0, m->stream>>>(
            m->d_mlp_gate, m->d_mlp_up, reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s, g_dn
        );
        launch_linear_prequant(m, L.down_proj, m->d_proj);
    }

    if (compute_logits) {
        int g_lm = (m->lm_head.dtype == 10) ? 64 : 128;
        launch_rmsnorm_quant(m, m->d_proj, m->d_final_norm, nullptr, g_lm);
        launch_lm_head_select_tokens(m, m->d_x_q8, m->d_x_s, m->d_next_tok, 1);
        cudaMemcpyAsync(m->h_tok_pinned, m->d_next_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, m->stream);
    }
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

    const bool want_logits = (compute_logits != 0);
    cudaGraphExec_t& exec_ref = want_logits ? m->graph_logits_exec : m->graph_nologits_exec;

    // Lazy-capture CUDA Graph on first use (eliminates ~300 WDDM launches/tok)
    if (!exec_ref) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(m->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            record_forward_kernels(m, want_logits);
            if (cudaStreamEndCapture(m->stream, &graph) == cudaSuccess && graph) {
                cudaGraphInstantiate(&exec_ref, graph, nullptr, nullptr, 0);
                cudaGraphDestroy(graph);
            }
        }
    }

    // 1. Dequantize Q8_0 embedding row on CPU -> H2D async + pos H2D async
    const int8_t* qrow = m->h_embed_q + (size_t)token_id * Qwen35Model::HIDDEN;
    const uint16_t* srow = m->h_embed_s + (size_t)token_id * (Qwen35Model::HIDDEN / 32);
    for (int g = 0; g < Qwen35Model::HIDDEN / 32; ++g) {
        float sc = fp16_bits_to_f32(srow[g]);
        const int base = g * 32;
        for (int i = 0; i < 32; ++i) {
            m->h_embed_pinned[base + i] = (float)qrow[base + i] * sc;
        }
    }
    *(m->h_pos_pinned) = pos;

    swap_ensure_target_all(m);

    int in_bank = m->dn_active_bank;
    int out_bank = m->dn_active_bank;
    if (m->dn_pingpong_active && m->dn_spec_armed) {
        in_bank = m->dn_snapshot_bank;
        out_bank = 1 - in_bank;
    }

    cudaEventRecord(m->ev0, m->stream);
    sync_dn_ptrs_async(m, in_bank, out_bank);
    if (want_logits && m->sampling.temperature > 0.0f) {
        *(m->h_sample_step_pin) = m->sample_step++;
        cudaMemcpyAsync(m->d_sample_step, m->h_sample_step_pin, sizeof(uint64_t), cudaMemcpyHostToDevice, m->stream);
    }
    cudaMemcpyAsync(m->d_x, m->h_embed_pinned, Qwen35Model::HIDDEN * sizeof(float), cudaMemcpyHostToDevice, m->stream);
    cudaMemcpyAsync(m->d_pos, m->h_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, m->stream);

    if (exec_ref) {
        cudaGraphLaunch(exec_ref, m->stream);
    } else {
        record_forward_kernels(m, want_logits);
    }

    if (m->dn_pingpong_active) {
        if (m->dn_spec_armed) {
            m->dn_active_bank = out_bank;
            m->dn_spec_armed = false;
            m->dn_has_shadow = true;
        } else {
            m->dn_has_shadow = false;
        }
    }

    cudaEventRecord(m->ev1, m->stream);
    cudaEventSynchronize(m->ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, m->ev0, m->ev1);

    if (out_step_ms) *out_step_ms = ms;
    if (out_next_token) *out_next_token = want_logits ? *(m->h_tok_pinned) : -1;
    return 0;
}

static int32_t ensure_dn_backup_allocated(magatama::Qwen35Model* m) {
    using namespace magatama;
    if (!m) return -1;
    const size_t ssm_bytes = 24ULL * 32 * 128 * 128 * sizeof(float);
    const size_t conv_bytes = 24ULL * 8192 * 4 * sizeof(float);

    if (!m->d_ssm_backup) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const char* pp_env = std::getenv("MAGATAMA_DN_PINGPONG");
        const bool force_off = (pp_env && pp_env[0] == '0');
        const bool force_on  = (pp_env && pp_env[0] == '1');
        // Enable 0ms VRAM Ping-Pong on any GPU (including 4GB GTX 1650) when >= 96 MiB VRAM headroom remains
        const bool keep_in_vram = !force_off && (force_on || (free_b >= ssm_bytes + conv_bytes + (96ULL << 20)));
        if (keep_in_vram &&
            cudaMalloc(&m->d_ssm_backup, ssm_bytes) == cudaSuccess &&
            cudaMalloc(&m->d_conv_backup, conv_bytes) == cudaSuccess) {
            m->backup_on_host = false;
            m->dn_pingpong_active = true;
            cudaMemsetAsync(m->d_ssm_backup, 0, ssm_bytes, m->stream);
            cudaMemsetAsync(m->d_conv_backup, 0, conv_bytes, m->stream);
        } else {
            if (m->d_ssm_backup) { cudaFree(m->d_ssm_backup); m->d_ssm_backup = nullptr; }
            if (m->d_conv_backup) { cudaFree(m->d_conv_backup); m->d_conv_backup = nullptr; }
            if (cudaMallocHost(&m->d_ssm_backup, ssm_bytes) != cudaSuccess ||
                cudaMallocHost(&m->d_conv_backup, conv_bytes) != cudaSuccess) {
                if (m->d_ssm_backup) { cudaFreeHost(m->d_ssm_backup); m->d_ssm_backup = nullptr; }
                if (m->d_conv_backup) { cudaFreeHost(m->d_conv_backup); m->d_conv_backup = nullptr; }
                m->backup_on_host = false;
                m->dn_pingpong_active = false;
                return -2;
            }
            m->backup_on_host = true;
            m->dn_pingpong_active = false;
        }
    }
    if (!m->d_dn_qkv_save) {
        const size_t qkv_save_bytes = 24ULL * Qwen35Model::MAX_BATCH * 8192 * sizeof(float); // 12 MiB
        const size_t ab_save_bytes  = 24ULL * 2 * Qwen35Model::MAX_BATCH * 32 * sizeof(float); // 96 KiB
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const bool keep_in_vram = (free_b >= qkv_save_bytes + ab_save_bytes + (96ULL << 20));
        if (keep_in_vram &&
            cudaMalloc(&m->d_dn_qkv_save, qkv_save_bytes) == cudaSuccess &&
            cudaMalloc(&m->d_dn_ab_save, ab_save_bytes) == cudaSuccess) {
            m->dn_save_on_host = false;
        } else {
            if (m->d_dn_qkv_save) { cudaFree(m->d_dn_qkv_save); m->d_dn_qkv_save = nullptr; }
            if (m->d_dn_ab_save) { cudaFree(m->d_dn_ab_save); m->d_dn_ab_save = nullptr; }
            if (cudaMallocHost(&m->d_dn_qkv_save, qkv_save_bytes) == cudaSuccess &&
                cudaMallocHost(&m->d_dn_ab_save, ab_save_bytes) == cudaSuccess) {
                m->dn_save_on_host = true;
            } else {
                if (m->d_dn_qkv_save) { cudaFreeHost(m->d_dn_qkv_save); m->d_dn_qkv_save = nullptr; }
                if (m->d_dn_ab_save) { cudaFreeHost(m->d_dn_ab_save); m->d_dn_ab_save = nullptr; }
                m->dn_save_on_host = false;
            }
        }
    }
    return 0;
}

static void emit_deltanet_replay_body(magatama::Qwen35Model* m) {
    using namespace magatama;
    int lin_idx = 0;
    for (int l = 0; l < Qwen35Model::NUM_LAYERS; ++l) {
        const auto& L = m->layers[l];
        if (L.is_full_attn) continue;
        const float* raw_qkv = m->d_dn_qkv_save + (size_t)lin_idx * Qwen35Model::MAX_BATCH * 8192;
        const float* a_save  = m->d_dn_ab_save  + (size_t)(lin_idx * 2)     * Qwen35Model::MAX_BATCH * 32;
        const float* b_save  = m->d_dn_ab_save  + (size_t)(lin_idx * 2 + 1) * Qwen35Model::MAX_BATCH * 32;
        deltanet_conv_silu_replay_kernel<<<8192 / 256, 256, 0, m->stream>>>(
            raw_qkv, m->d_qkv, L.conv1d_w, m->d_dn_ptrs, lin_idx, 8192, m->d_replay_n
        );
        deltanet_ssm_replay_only_kernel<<<32, 512, 0, m->stream>>>(
            m->d_qkv, a_save, b_save, L.A_log, L.dt_bias, m->d_dn_ptrs, lin_idx, m->d_replay_n
        );
        lin_idx++;
    }
}

static void ensure_rollback_graph_captured(magatama::Qwen35Model* m) {
    if (!m || m->rollback_graph_exec || !m->d_dn_qkv_save || !m->d_dn_ab_save) return;
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(m->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
        emit_deltanet_replay_body(m);
        if (cudaStreamEndCapture(m->stream, &graph) == cudaSuccess && graph) {
            cudaGraphInstantiate(&m->rollback_graph_exec, graph, nullptr, nullptr, 0);
            cudaGraphDestroy(graph);
        }
    }
}

static int32_t snapshot_kick_async(magatama::Qwen35Model* m) {
    using namespace magatama;
    if (!m) return -1;
    int32_t rc = ensure_dn_backup_allocated(m);
    if (rc != 0) return rc;

    // Zero-copy Ping-Pong mode (Issue #24): arm next step to write into the shadow bank (0ms!)
    if (m->dn_pingpong_active) {
        m->dn_snapshot_bank = m->dn_active_bank;
        m->dn_spec_armed = true;
        m->dn_has_shadow = false;
        m->snapshot_inflight = false;
        return 0;
    }

    if (m->snapshot_inflight) return 0;
    const size_t ssm_bytes = 24ULL * 32 * 128 * 128 * sizeof(float);
    const size_t conv_bytes = 24ULL * 8192 * 4 * sizeof(float);
    auto kind = m->backup_on_host ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice;
    cudaEventRecord(m->ev_snapshot_start, m->stream);
    cudaStreamWaitEvent(m->snap_stream, m->ev_snapshot_start, 0);
    cudaMemcpyAsync(m->d_ssm_backup, m->d_ssm_slab, ssm_bytes, kind, m->snap_stream);
    cudaMemcpyAsync(m->d_conv_backup, m->d_conv_slab, conv_bytes, kind, m->snap_stream);
    cudaEventRecord(m->ev_snapshot_done, m->snap_stream);
    m->snapshot_inflight = true;
    return 0;
}

MGTM_API int32_t magatama_model_snapshot_state(void* handle) {
    using namespace magatama;
    if (!handle) return -1;
    auto* m = static_cast<Qwen35Model*>(handle);
    if (!m->snapshot_inflight) {
        int32_t rc = snapshot_kick_async(m);
        if (rc != 0) return rc;
    }
    if (m->dn_pingpong_active) {
        // Ping-Pong snapshot is already armed with 0 bytes copied!
        return 0;
    }
    // Stream-level dependency only (ZERO host cudaStreamSynchronize stall!)
    cudaStreamWaitEvent(m->stream, m->ev_snapshot_done, 0);
    m->snapshot_inflight = false;
    return 0;
}

MGTM_API int32_t magatama_model_restore_state(void* handle) {
    using namespace magatama;
    if (!handle) return -1;
    auto* m = static_cast<Qwen35Model*>(handle);
    if (!m->d_ssm_backup || !m->d_conv_backup) return -2;
    if (m->dn_pingpong_active) {
        // 0ms pointer-flip rollback: switch active bank back to the untouched pre-verify snapshot!
        if (m->dn_has_shadow) {
            m->dn_active_bank = m->dn_snapshot_bank;
            m->dn_has_shadow = false;
        }
        m->dn_spec_armed = false;
        return 0;
    }
    const size_t ssm_bytes = 24ULL * 32 * 128 * 128 * sizeof(float);
    const size_t conv_bytes = 24ULL * 8192 * 4 * sizeof(float);
    auto kind = m->backup_on_host ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice;
    cudaMemcpyAsync(m->d_ssm_slab, m->d_ssm_backup, ssm_bytes, kind, m->stream);
    cudaMemcpyAsync(m->d_conv_slab, m->d_conv_backup, conv_bytes, kind, m->stream);
    return 0;
}

MGTM_API int32_t magatama_model_rollback_deltanet(void* handle, int32_t accepted_tokens) {
    using namespace magatama;
    if (!handle) return -1;
    auto* m = static_cast<Qwen35Model*>(handle);
    if (!m->d_ssm_backup || !m->d_conv_backup || !m->d_dn_qkv_save || !m->d_dn_ab_save) return -2;
    if (accepted_tokens < 0 || accepted_tokens > Qwen35Model::MAX_BATCH) return -3;

    if (m->dn_pingpong_active) {
        if (accepted_tokens == 0) {
            // 0ms full rollback via bank pointer flip (zero memcpy, zero kernel launch!)
            if (m->dn_has_shadow) {
                m->dn_active_bank = m->dn_snapshot_bank;
                m->dn_has_shadow = false;
            }
            m->dn_spec_armed = false;
            return 0;
        }
        // Partial acceptance (1 <= accepted_tokens < M):
        // Replay ONLY accepted_tokens directly from untouched dn_snapshot_bank -> out_bank (ZERO 51 MiB memcpy!)
        ensure_rollback_graph_captured(m);
        int in_bank = m->dn_snapshot_bank;
        int out_bank = m->dn_has_shadow ? m->dn_active_bank : (1 - in_bank);
        sync_dn_ptrs_async(m, in_bank, out_bank);
        *(m->h_replay_n_pin) = accepted_tokens;
        cudaMemcpyAsync(m->d_replay_n, m->h_replay_n_pin, sizeof(int32_t), cudaMemcpyHostToDevice, m->stream);
        if (m->rollback_graph_exec) {
            cudaGraphLaunch(m->rollback_graph_exec, m->stream);
        } else {
            emit_deltanet_replay_body(m);
        }
        m->dn_active_bank = out_bank;
        m->dn_has_shadow = false;
        m->dn_spec_armed = false;
        return 0;
    }

    if (accepted_tokens > 0) {
        ensure_rollback_graph_captured(m);
    }

    const size_t ssm_bytes = 24ULL * 32 * 128 * 128 * sizeof(float);
    const size_t conv_bytes = 24ULL * 8192 * 4 * sizeof(float);
    auto kind = m->backup_on_host ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice;
    cudaMemcpyAsync(m->d_ssm_slab, m->d_ssm_backup, ssm_bytes, kind, m->stream);
    cudaMemcpyAsync(m->d_conv_slab, m->d_conv_backup, conv_bytes, kind, m->stream);

    if (accepted_tokens > 0) {
        sync_dn_ptrs_async(m, 0, 0);
        *(m->h_replay_n_pin) = accepted_tokens;
        cudaMemcpyAsync(m->d_replay_n, m->h_replay_n_pin, sizeof(int32_t), cudaMemcpyHostToDevice, m->stream);
        if (m->rollback_graph_exec) {
            cudaGraphLaunch(m->rollback_graph_exec, m->stream);
        } else {
            emit_deltanet_replay_body(m);
        }
    }
    // No cudaStreamSynchronize: next draft/verify runs on m->stream and snapshot_kick_async waits via ev_snapshot_start!
    return 0;
}

MGTM_API int32_t magatama_model_is_deltanet_pingpong(void* handle) {
    using namespace magatama;
    if (!handle) return -1;
    auto* m = static_cast<Qwen35Model*>(handle);
    return m->dn_pingpong_active ? 1 : 0;
}

MGTM_API int32_t magatama_model_set_tap_layers(
    void* handle,
    const int32_t* layer_ids,
    int32_t num_taps
) {
    using namespace magatama;
    if (!handle) return -1;
    auto* m = static_cast<Qwen35Model*>(handle);
    if (num_taps < 0 || num_taps > Qwen35Model::MAX_TAPS) return -2;
    for (int l = 0; l < Qwen35Model::NUM_LAYERS; ++l) m->tap_layer_to_slot[l] = -1;
    m->num_taps = num_taps;
    for (int i = 0; i < num_taps; ++i) {
        int lid = layer_ids[i];
        if (lid < 0 || lid >= Qwen35Model::NUM_LAYERS) return -3;
        m->tap_layers[i] = lid;
        m->tap_layer_to_slot[lid] = i;
    }
    if (num_taps > 0 && !m->d_tap_buf) {
        size_t bytes = (size_t)Qwen35Model::MAX_TAPS * Qwen35Model::MAX_BATCH * Qwen35Model::HIDDEN * sizeof(float);
        if (cudaMalloc(&m->d_tap_buf, bytes) != cudaSuccess) return -4;
    }
    // Invalidate cached batch CUDA Graphs since tap layer mapping changed
    swap_destroy_batch_graphs(m);
    return 0;
}

MGTM_API int32_t magatama_model_get_tapped_hidden(
    void* handle,
    float* out_host_f32,
    int32_t M
) {
    using namespace magatama;
    if (!handle || !out_host_f32) return -1;
    auto* m = static_cast<Qwen35Model*>(handle);
    if (m->num_taps <= 0 || !m->d_tap_buf || M < 1 || M > Qwen35Model::MAX_BATCH) return -2;
    for (int s = 0; s < m->num_taps; ++s) {
        const float* src = m->d_tap_buf + (size_t)s * Qwen35Model::MAX_BATCH * Qwen35Model::HIDDEN;
        float* dst = out_host_f32 + (size_t)s * M * Qwen35Model::HIDDEN;
        cudaMemcpyAsync(dst, src, (size_t)M * Qwen35Model::HIDDEN * sizeof(float), cudaMemcpyDeviceToHost, m->stream);
    }
    cudaStreamSynchronize(m->stream);
    return 0;
}

static inline void launch_rmsnorm_quant_batch(
    magatama::Qwen35Model* m,
    const float* add_src,
    const half* w,
    float* y_fp32,
    int M,
    int G
) {
    using namespace magatama;
    if (G == 64) {
        rmsnorm_gemma_quant_q8_batch_kernel<64><<<M, 256, 0, m->stream>>>(
            m->d_x, add_src, w, y_fp32, reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s
        );
    } else {
        rmsnorm_gemma_quant_q8_batch_kernel<128><<<M, 256, 0, m->stream>>>(
            m->d_x, add_src, w, y_fp32, reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s
        );
    }
}

static inline void launch_linear_prequant_m_argmax(
    magatama::Qwen35Model* m,
    const magatama::QuantLinear& ql,
    const int4* x_q8,
    const float* x_s,
    int32_t* out_tok,
    int M
) {
    using namespace magatama;
    if (ql.dtype == 10) {
        launch_gemm_dp4a_v4_argmax<QuantFmt::Q2_DP4A>(ql.view, x_q8, x_s, m->d_arg_v, m->d_arg_i, out_tok, M, ql.N, ql.K, m->stream);
    } else if (ql.dtype == 11) {
        launch_gemm_dp4a_v4_argmax<QuantFmt::Q3_DP4A>(ql.view, x_q8, x_s, m->d_arg_v, m->d_arg_i, out_tok, M, ql.N, ql.K, m->stream);
    } else {
        launch_gemm_dp4a_v4_argmax<QuantFmt::Q4_DP4A>(ql.view, x_q8, x_s, m->d_arg_v, m->d_arg_i, out_tok, M, ql.N, ql.K, m->stream);
    }
}

static void record_forward_batch_range(
    magatama::Qwen35Model* m,
    int l_begin,
    int l_end,
    int M,
    bool want_logits,
    bool save_dn
) {
    using namespace magatama;
    bool has_pending_proj = (l_begin > 0) && !(m->tap_layer_to_slot[l_begin - 1] >= 0 && m->d_tap_buf != nullptr);
    int lin_idx = l_begin - (l_begin / 4);
    for (int l = l_begin; l < l_end; ++l) {
        const auto& L = m->layers[l];
        const float* prev_proj = has_pending_proj ? m->d_proj : nullptr;

        if (!L.is_full_attn) {
            int g_qkv = (L.in_proj_qkv.dtype == 10) ? 64 : 128;
            launch_rmsnorm_quant_batch(m, prev_proj, L.input_layernorm, m->d_norm, M, g_qkv);
            launch_linear_prequant_m(m, L.in_proj_qkv, m->d_x_q8, m->d_x_s, m->d_qkv, M);
            if (L.in_proj_z.dtype != L.in_proj_qkv.dtype) {
                quantize_x_batch(m, m->d_norm, M, Qwen35Model::HIDDEN, (L.in_proj_z.dtype == 10) ? 64 : 128);
            }
            launch_linear_prequant_m(m, L.in_proj_z, m->d_x_q8, m->d_x_s, m->d_z, M);

            float* raw_qkv_save = save_dn
                ? (m->d_dn_qkv_save + (size_t)lin_idx * Qwen35Model::MAX_BATCH * 8192)
                : nullptr;
            float* a_save = save_dn
                ? (m->d_dn_ab_save + (size_t)(lin_idx * 2) * Qwen35Model::MAX_BATCH * 32)
                : nullptr;
            float* b_save = save_dn
                ? (m->d_dn_ab_save + (size_t)(lin_idx * 2 + 1) * Qwen35Model::MAX_BATCH * 32)
                : nullptr;

            fp16_matvec_ab_batch_kernel<<<dim3(32, M), 32, 0, m->stream>>>(
                L.in_proj_a, L.in_proj_b, m->d_norm, m->d_a, m->d_b, a_save, b_save, 32, Qwen35Model::HIDDEN
            );
            deltanet_conv_silu_batch_kernel<<<8192 / 256, 256, 0, m->stream>>>(
                m->d_qkv, L.conv1d_w, m->d_dn_ptrs, lin_idx, raw_qkv_save, 8192, M
            );
            int g_out = (L.out_proj.dtype == 10) ? 64 : 128;
            deltanet_recurrence_gated_norm_batch_kernel<<<32, 512, 0, m->stream>>>(
                m->d_qkv, m->d_z, m->d_a, m->d_b, L.A_log, L.dt_bias, L.lin_norm, m->d_dn_ptrs, lin_idx,
                reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s, g_out, M
            );
            launch_linear_prequant_m(m, L.out_proj, m->d_x_q8, m->d_x_s, m->d_proj, M);
            lin_idx++;
        } else {
            int g_q = (L.q_proj.dtype == 10) ? 64 : 128;
            launch_rmsnorm_quant_batch(m, prev_proj, L.input_layernorm, nullptr, M, g_q);
            launch_linear_prequant_m(m, L.q_proj, m->d_x_q8, m->d_x_s, m->d_qkv, M);
            launch_linear_prequant_m(m, L.k_proj, m->d_x_q8, m->d_x_s, m->d_k, M);
            launch_linear_prequant_m(m, L.v_proj, m->d_x_q8, m->d_x_s, m->d_v, M);
            full_attn_qknorm_rope_cache_batch_kernel<<<dim3(20, M), 256, 0, m->stream>>>(
                m->d_qkv, m->d_k, m->d_v, L.q_norm, L.k_norm, L.k_cache, L.v_cache, m->d_pos
            );
            int g_o = (L.o_proj.dtype == 10) ? 64 : 128;
            full_attn_decode_batch_kernel<<<dim3(16, M), 32, 0, m->stream>>>(
                m->d_qkv, L.k_cache, L.v_cache,
                reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s, g_o, m->d_pos
            );
            launch_linear_prequant_m(m, L.o_proj, m->d_x_q8, m->d_x_s, m->d_proj, M);
        }

        int g_mlp = (L.gate_proj.dtype == 10) ? 64 : 128;
        launch_rmsnorm_quant_batch(m, m->d_proj, L.post_attn_layernorm, nullptr, M, g_mlp);
        launch_linear_prequant_m(m, L.gate_proj, m->d_x_q8, m->d_x_s, m->d_mlp_gate, M);
        launch_linear_prequant_m(m, L.up_proj, m->d_x_q8, m->d_x_s, m->d_mlp_up, M);

        int g_dn = (L.down_proj.dtype == 10) ? 64 : 128;
        swiglu_quant_q8_batch_kernel<<<dim3(Qwen35Model::INTER / 1024, M), 256, 0, m->stream>>>(
            m->d_mlp_gate, m->d_mlp_up, reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s, g_dn
        );
        launch_linear_prequant_m(m, L.down_proj, m->d_x_q8, m->d_x_s, m->d_proj, M);

        int tap_slot = m->tap_layer_to_slot[l];
        if (tap_slot >= 0 && m->d_tap_buf) {
            float* tap_dst = m->d_tap_buf + (size_t)tap_slot * Qwen35Model::MAX_BATCH * Qwen35Model::HIDDEN;
            add_and_tap_batch_kernel<<<M, 256, 0, m->stream>>>(m->d_x, m->d_proj, tap_dst, Qwen35Model::HIDDEN);
            has_pending_proj = false;
        } else {
            has_pending_proj = true;
        }
    }

    if (want_logits) {
        int g_lm = (m->lm_head.dtype == 10) ? 64 : 128;
        launch_rmsnorm_quant_batch(m, has_pending_proj ? m->d_proj : nullptr, m->d_final_norm, nullptr, M, g_lm);
        launch_lm_head_select_tokens(m, m->d_x_q8, m->d_x_s, m->d_next_tok, M);
        cudaMemcpyAsync(m->h_tok_pinned, m->d_next_tok, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost, m->stream);
    }
}

static void ensure_batch_graph_captured(
    magatama::Qwen35Model* m,
    int m_idx,
    int M,
    bool want_logits,
    bool has_taps,
    bool save_dn
) {
    using namespace magatama;
    const int ht_i = has_taps ? 1 : 0;
    const int sd_i = save_dn ? 1 : 0;
    const int wl_i = want_logits ? 1 : 0;

    if (m->swap_k <= 0) {
        cudaGraphExec_t& exec_ref = m->batch_graph_exec[m_idx][wl_i][ht_i][sd_i];
        if (!exec_ref) {
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(m->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                record_forward_batch_range(m, 0, Qwen35Model::NUM_LAYERS, M, want_logits, save_dn);
                if (cudaStreamEndCapture(m->stream, &graph) == cudaSuccess && graph) {
                    cudaGraphInstantiate(&exec_ref, graph, nullptr, nullptr, 0);
                    cudaGraphDestroy(graph);
                }
            }
        }
    } else {
        const int sb = m->swap_base;
        const int se = sb + m->swap_k;
        if (sb > 0) {
            cudaGraphExec_t& pg = m->batch_swap_prefix_graph[m_idx][ht_i][sd_i];
            if (!pg) {
                cudaGraph_t graph = nullptr;
                if (cudaStreamBeginCapture(m->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    record_forward_batch_range(m, 0, sb, M, false, save_dn);
                    if (cudaStreamEndCapture(m->stream, &graph) == cudaSuccess && graph) {
                        cudaGraphInstantiate(&pg, graph, nullptr, nullptr, 0);
                        cudaGraphDestroy(graph);
                    }
                }
            }
        }
        for (int s = 0; s < m->swap_k; ++s) {
            cudaGraphExec_t& lg = m->batch_swap_layer_graph[m_idx][s][ht_i][sd_i];
            if (!lg) {
                cudaGraph_t graph = nullptr;
                if (cudaStreamBeginCapture(m->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    record_forward_batch_range(m, sb + s, sb + s + 1, M, false, save_dn);
                    if (cudaStreamEndCapture(m->stream, &graph) == cudaSuccess && graph) {
                        cudaGraphInstantiate(&lg, graph, nullptr, nullptr, 0);
                        cudaGraphDestroy(graph);
                    }
                }
            }
        }
        cudaGraphExec_t& sg = m->batch_swap_suffix_graph[m_idx][wl_i][ht_i][sd_i];
        if (!sg) {
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(m->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                record_forward_batch_range(m, se, Qwen35Model::NUM_LAYERS, M, want_logits, save_dn);
                if (cudaStreamEndCapture(m->stream, &graph) == cudaSuccess && graph) {
                    cudaGraphInstantiate(&sg, graph, nullptr, nullptr, 0);
                    cudaGraphDestroy(graph);
                }
            }
        }
    }
}

MGTM_API int32_t magatama_model_warmup_graphs(
    void* handle,
    int32_t m_mask,
    int32_t logits_mask,
    int32_t prepare_spec_buffers
) {
    using namespace magatama;
    if (!handle) return -1;
    auto* m = static_cast<Qwen35Model*>(handle);

    if (prepare_spec_buffers != 0) {
        int32_t rc = ensure_dn_backup_allocated(m);
        if (rc != 0) return rc;
        ensure_rollback_graph_captured(m);
    }

    const int32_t eff_m_mask = (m_mask == 0) ? 0x1E : (m_mask & 0x1F); // default {2, 4, 8, 16}
    const int32_t eff_l_mask = (logits_mask == 0) ? 0x1 : (logits_mask & 0x3); // default want_logits=1
    const bool has_taps = (m->num_taps > 0 && m->d_tap_buf != nullptr);
    const bool save_dn  = (m->d_dn_qkv_save != nullptr && m->d_dn_ab_save != nullptr);
    static const int kWidths[5] = {1, 2, 4, 8, 16};

    for (int mi = 0; mi < 5; ++mi) {
        if ((eff_m_mask & (1 << mi)) == 0) continue;
        const int M = kWidths[mi];
        for (int wl = 1; wl >= 0; --wl) {
            const int bit = (wl == 1) ? 0x1 : 0x2;
            if ((eff_l_mask & bit) == 0) continue;
            if (M == 1 && !has_taps && !save_dn && m->swap_k <= 0) {
                cudaGraphExec_t& exec_ref = (wl == 1) ? m->graph_logits_exec : m->graph_nologits_exec;
                if (!exec_ref) {
                    cudaGraph_t graph = nullptr;
                    if (cudaStreamBeginCapture(m->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        record_forward_kernels(m, wl == 1);
                        if (cudaStreamEndCapture(m->stream, &graph) == cudaSuccess && graph) {
                            cudaGraphInstantiate(&exec_ref, graph, nullptr, nullptr, 0);
                            cudaGraphDestroy(graph);
                        }
                    }
                }
            } else {
                ensure_batch_graph_captured(m, mi, M, wl == 1, has_taps, save_dn);
            }
        }
    }
    return 0;
}

MGTM_API int32_t magatama_model_step_batch(
    void* handle,
    const int32_t* token_ids,
    int32_t M,
    int32_t pos0,
    int32_t compute_logits,
    int32_t* out_next_tokens,
    float* out_step_ms
) {
    using namespace magatama;
    if (!handle || !token_ids) return -1;
    int m_idx = -1;
    if (M == 1) m_idx = 0;
    else if (M == 2) m_idx = 1;
    else if (M == 4) m_idx = 2;
    else if (M == 8) m_idx = 3;
    else if (M == 16) m_idx = 4;
    else return -2;

    auto* m = static_cast<Qwen35Model*>(handle);
    if (pos0 < 0 || pos0 + M > m->max_ctx) return -3;

    // Fast-path: M==1 with no hidden-state taps and no DeltaNet rollback capture uses M=1 graph
    if (M == 1 && m->num_taps == 0 && !m->d_dn_qkv_save) {
        return magatama_model_step(handle, token_ids[0], pos0, compute_logits, out_next_tokens, out_step_ms);
    }

    for (int t = 0; t < M; ++t) {
        int32_t tid = token_ids[t];
        if (tid < 0 || tid >= Qwen35Model::VOCAB) return -4;
        const int8_t* qrow = m->h_embed_q + (size_t)tid * Qwen35Model::HIDDEN;
        const uint16_t* srow = m->h_embed_s + (size_t)tid * (Qwen35Model::HIDDEN / 32);
        float* dst = m->h_embed_pinned + (size_t)t * Qwen35Model::HIDDEN;
        for (int g = 0; g < Qwen35Model::HIDDEN / 32; ++g) {
            float sc = fp16_bits_to_f32(srow[g]);
            const int base = g * 32;
            for (int i = 0; i < 32; ++i) dst[base + i] = (float)qrow[base + i] * sc;
        }
    }
    *(m->h_pos_pinned) = pos0;

    const bool want_logits = (compute_logits != 0);
    const bool has_taps    = (m->num_taps > 0 && m->d_tap_buf != nullptr);
    const bool save_dn     = (m->d_dn_qkv_save != nullptr && m->d_dn_ab_save != nullptr);
    const int  ht_i        = has_taps ? 1 : 0;
    const int  sd_i        = save_dn ? 1 : 0;
    const int  wl_i        = want_logits ? 1 : 0;

    ensure_batch_graph_captured(m, m_idx, M, want_logits, has_taps, save_dn);

    int in_bank = m->dn_active_bank;
    int out_bank = m->dn_active_bank;
    if (m->dn_pingpong_active && m->dn_spec_armed) {
        in_bank = m->dn_snapshot_bank;
        out_bank = 1 - in_bank;
    }

    if (want_logits && m->sampling.temperature > 0.0f) {
        *(m->h_sample_step_pin) = m->sample_step;
        m->sample_step += static_cast<uint64_t>(M);
        cudaMemcpyAsync(m->d_sample_step, m->h_sample_step_pin, sizeof(uint64_t), cudaMemcpyHostToDevice, m->stream);
    }

    if (m->swap_k <= 0) {
        cudaGraphExec_t exec_ref = m->batch_graph_exec[m_idx][wl_i][ht_i][sd_i];

        cudaEventRecord(m->ev0, m->stream);
        sync_dn_ptrs_async(m, in_bank, out_bank);
        cudaMemcpyAsync(
            m->d_x, m->h_embed_pinned,
            (size_t)M * Qwen35Model::HIDDEN * sizeof(float),
            cudaMemcpyHostToDevice, m->stream
        );
        cudaMemcpyAsync(m->d_pos, m->h_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, m->stream);

        if (exec_ref) {
            cudaGraphLaunch(exec_ref, m->stream);
        } else {
            record_forward_batch_range(m, 0, Qwen35Model::NUM_LAYERS, M, want_logits, save_dn);
        }
    } else {
        const int sb = m->swap_base;
        const int se = sb + m->swap_k;
        cudaGraphExec_t sg = m->batch_swap_suffix_graph[m_idx][wl_i][ht_i][sd_i];

        // If DFlash owns swap and restore wasn't already kicked during draft, kick Target restore now
        if (!m->target_restore_inflight && m->dflash_owns_swap) {
            if (m->dflash_prefetch_inflight) {
                cudaStreamWaitEvent(m->copy_stream, m->ev_dflash_layer_ready[m->swap_k - 1], 0);
                m->dflash_prefetch_inflight = false;
            }
            cudaEventRecord(m->ev_dflash_layer_done[0], m->stream);
            cudaStreamWaitEvent(m->copy_stream, m->ev_dflash_layer_done[0], 0);
            for (int s = 0; s < m->swap_k; ++s) {
                cudaMemcpyAsync(
                    m->swap_vram[s], m->h_target_swap_src[s],
                    m->swap_target_bytes[s], cudaMemcpyHostToDevice, m->copy_stream
                );
                cudaEventRecord(m->ev_target_layer_ready[s], m->copy_stream);
            }
            m->target_restore_inflight = true;
        }

        cudaEventRecord(m->ev0, m->stream);
        sync_dn_ptrs_async(m, in_bank, out_bank);
        cudaMemcpyAsync(
            m->d_x, m->h_embed_pinned,
            (size_t)M * Qwen35Model::HIDDEN * sizeof(float),
            cudaMemcpyHostToDevice, m->stream
        );
        cudaMemcpyAsync(m->d_pos, m->h_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, m->stream);

        // Run resident Target prefix layers 0..sb-1 (overlaps with Target restore on copy_stream!)
        if (sb > 0) {
            cudaGraphExec_t pg = m->batch_swap_prefix_graph[m_idx][ht_i][sd_i];
            if (pg) {
                cudaGraphLaunch(pg, m->stream);
            } else {
                record_forward_batch_range(m, 0, sb, M, false, save_dn);
            }
        }

        // Run swapped Target layers sb..se-1; pipeline DFlash H2D prefetch only on decode/verify (want_logits)
        for (int s = 0; s < m->swap_k; ++s) {
            if (m->target_restore_inflight) {
                cudaStreamWaitEvent(m->stream, m->ev_target_layer_ready[s], 0);
            }
            cudaGraphExec_t lg = m->batch_swap_layer_graph[m_idx][s][ht_i][sd_i];
            if (lg) {
                cudaGraphLaunch(lg, m->stream);
            } else {
                record_forward_batch_range(m, sb + s, sb + s + 1, M, false, save_dn);
            }
            if (want_logits) {
                cudaEventRecord(m->ev_target_layer_done[s], m->stream);
                cudaStreamWaitEvent(m->copy_stream, m->ev_target_layer_done[s], 0);
                cudaMemcpyAsync(
                    m->swap_vram[s], m->h_dflash_swap_src[s],
                    m->swap_dflash_bytes[s], cudaMemcpyHostToDevice, m->copy_stream
                );
                cudaEventRecord(m->ev_dflash_layer_ready[s], m->copy_stream);
            }
        }
        m->target_restore_inflight = false;
        if (want_logits) {
            m->dflash_owns_swap = true;
            m->dflash_prefetch_inflight = true;
        } else {
            m->dflash_owns_swap = false;
            m->dflash_prefetch_inflight = false;
        }

        // Run Target suffix layers se..31 + lm_head (overlaps with DFlash H2D on copy_stream!)
        if (sg) {
            cudaGraphLaunch(sg, m->stream);
        } else {
            record_forward_batch_range(m, se, Qwen35Model::NUM_LAYERS, M, want_logits, save_dn);
        }
    }

    if (m->dn_pingpong_active) {
        if (m->dn_spec_armed) {
            m->dn_active_bank = out_bank;
            m->dn_spec_armed = false;
            m->dn_has_shadow = true;
        } else {
            m->dn_has_shadow = false;
        }
    }

    cudaEventRecord(m->ev1, m->stream);
    cudaEventSynchronize(m->ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, m->ev0, m->ev1);

    if (out_step_ms) *out_step_ms = ms;
    if (out_next_tokens) {
        for (int t = 0; t < M; ++t) out_next_tokens[t] = want_logits ? m->h_tok_pinned[t] : -1;
    }
    return 0;
}

} // extern "C"

#include "mtp_impl.cuh"
#include "dflash_impl.cuh"
