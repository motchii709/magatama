#include "magatama_cuda.h"
#include "mgtm_mmap.hpp"
#include "gemm_dp4a_v4.cuh"
#include "tiered_kv_256k.cuh"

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
    half*   ssm_state  = nullptr; // [32 * 128 * 128] FP16 storage (FP32 reg compute)
    float*  conv_state = nullptr; // [8192 * 4] FP32
    int8_t* k_cache    = nullptr; // [max_ctx * 4 * 256] Q8 (group=64)
    int8_t* v_cache    = nullptr; // [max_ctx * 4 * 256] Q8 (group=64)
    half*   k_scale    = nullptr; // [max_ctx * 4 * 4] FP16 scales
    half*   v_scale    = nullptr; // [max_ctx * 4 * 4] FP16 scales
};

struct Qwen35Model {
    static constexpr int NUM_LAYERS = 32;
    static constexpr int MAX_HIDDEN = 4096;
    static constexpr int MAX_INTER = 12288;
    static constexpr int VOCAB = 248320;
    static constexpr int HEAD_DIM = 256;
    static constexpr int Q_HEADS = 16;
    static constexpr int KV_HEADS = 4;
    static constexpr int ROTARY_DIM = 64;
    static constexpr float ROPE_THETA = 10000000.0f;
    static constexpr float RMS_EPS = 1e-6f;
    static constexpr int MAX_BATCH = 16;
    static constexpr int MAX_PREFILL_BATCH = 64;
    static constexpr int NUM_BATCH_WIDTHS = 7; // {1, 2, 4, 8, 16, 32, 64}
    static constexpr int LM_CHUNK = 4;
    static constexpr int MAX_TAPS = 9;

    // Runtime model dimensions (auto-detected from .mgtm tensor shapes: 4B=2560/9216, 9B=4096/12288)
    int hidden = MAX_HIDDEN;
    int inter = MAX_INTER;
    size_t embed_q8_row_bytes = (size_t)MAX_HIDDEN + (size_t)(MAX_HIDDEN / 32) * sizeof(uint16_t);

    int device_id = 0;
    int max_ctx = 4096;
    cudaStream_t stream = nullptr;
    std::vector<int32_t> eos_token_ids;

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
    half*   d_ssm_slab = nullptr;
    float*  d_conv_slab = nullptr;
    int8_t* d_kv_slab = nullptr;
    half*   d_kv_scale_slab = nullptr;
    size_t  kv_slab_bytes = 0;
    size_t  kv_scale_slab_bytes = 0;
    uint64_t vram_state_kv_bytes = 0;

    // Page-Selective Tiered KV (256k lossless Host-Pinned Q8_64 + VRAM Min/Max index + Top-K cache)
    bool    tiered_kv_active = false;
    int32_t tkv_max_pages    = 0;
    int32_t tkv_num_segs     = 0;
    size_t  tkv_vram_bytes   = 0;
    void*   tkv_seg_hptr[magatama::TKV_MAX_SEGS] = {};
    magatama::TkvDeviceState  tkv_host_state = {};
    magatama::TkvDeviceState* d_tkv_state    = nullptr;

    // Lazy speculative rollback snapshots (allocated on first snapshot_state or warmup)
    // When resident in VRAM (!backup_on_host), d_ssm_backup / d_conv_backup serve as
    // Ping-Pong Bank 1 for 0ms pointer-flip rollback (Issue #24).
    half*  d_ssm_backup = nullptr;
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

    // Issue #111: Unified 128-byte device step parameter block (packed ahead of embed_q8 for 1 H2D DMA/step)
    struct alignas(64) DeviceStepParams {
        int32_t  pos;
        int32_t  eos_token;
        uint64_t sample_step;
        float*   dn_ptrs[4];
        int32_t  draft_tokens[16];
        int32_t  _pad[4];
    };
    static_assert(sizeof(DeviceStepParams) == 128, "DeviceStepParams must be 128 bytes");

    uint8_t*          h_step_slab       = nullptr; // pinned: DeviceStepParams + [MB * embed_q8_row_bytes]
    uint8_t*          d_step_slab       = nullptr; // device: DeviceStepParams + [MB * embed_q8_row_bytes]
    DeviceStepParams* h_step_params     = nullptr; // alias into h_step_slab
    DeviceStepParams* d_step_params     = nullptr; // alias into d_step_slab
    MgtmVerifyPacket* h_verify_pkt_pin  = nullptr; // pinned 144B GPU accept packet
    MgtmVerifyPacket* d_verify_pkt      = nullptr; // device 144B GPU accept packet

    // Activation scratch buffers
    static constexpr size_t MAX_EMBED_Q8_ROW_BYTES = (size_t)MAX_HIDDEN + (size_t)(MAX_HIDDEN / 32) * sizeof(uint16_t); // 4352 B
    float* h_embed_pinned = nullptr; // [MB * 4096]
    uint8_t* h_embed_q8_pinned = nullptr; // alias into h_step_slab + 128 (Issue #94/#111)
    uint8_t* d_embed_q8 = nullptr;        // alias into d_step_slab + 128 (Issue #94/#111)
    int32_t* h_tok_pinned = nullptr; // [MB]
    int32_t* h_pos_pinned = nullptr; // alias into h_step_params->pos
    int32_t* d_pos = nullptr;        // alias into d_step_params->pos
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
    float* d_arg_v2 = nullptr;       // [16 * 112] (Issue #33 fused top-2 margins)
    int32_t* d_next_tok = nullptr;   // [16]
    // FlashDecoding Split-KV scratch buffers (Issue #53: 16 heads x 16 splits = 258 KiB total)
    static constexpr int FA_SPLIT_K = 16;
    float* d_fa_part_o = nullptr;    // [16 * FA_SPLIT_K * 256]
    float* d_fa_part_ml = nullptr;   // [16 * FA_SPLIT_K * 2]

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
    bool graph_logits_failed = false;
    bool graph_nologits_failed = false;
    // Cached CUDA Graphs for step_batch: [m_idx(0..6)][want_logits][has_taps][save_dn]
    cudaGraphExec_t batch_graph_exec[NUM_BATCH_WIDTHS][2][2][2] = {};
    bool batch_graph_failed[NUM_BATCH_WIDTHS][2][2][2] = {};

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
    cudaGraphExec_t batch_swap_prefix_graph[NUM_BATCH_WIDTHS][2][2] = {};                // [m_idx][has_taps][save_dn]
    cudaGraphExec_t batch_swap_layer_graph[NUM_BATCH_WIDTHS][MAX_SWAP_LAYERS][2][2] = {}; // [m_idx][s][has_taps][save_dn]
    cudaGraphExec_t batch_swap_suffix_graph[NUM_BATCH_WIDTHS][2][2][2] = {};              // [m_idx][want_logits][has_taps][save_dn]

    // Async full-duplex snapshot stream & CUDA Graph for 48-kernel DeltaNet rollback
    cudaStream_t    snap_stream       = nullptr;
    cudaEvent_t     ev_snapshot_start = nullptr;
    cudaEvent_t     ev_snapshot_done  = nullptr;
    cudaEvent_t     ev_replay_n_done  = nullptr;
    bool            replay_n_inflight = false;
    bool            snapshot_inflight = false;
    int32_t*        d_replay_n        = nullptr;
    int32_t*        h_replay_n_pin    = nullptr;
    cudaGraphExec_t rollback_graph_exec = nullptr;
    bool            rollback_graph_failed = false;
    bool            batch_swap_graph_failed = false;

    // Lazy Tree Speculative Verification scratch (allocated only on first step_tree: ~4.25 MiB for 2 slots)
    half*     d_dn_branch_ssm       = nullptr;
    float*    d_dn_branch_conv      = nullptr;
    int       dn_branch_slots_cap   = 0;
    int32_t*  d_tree_depth          = nullptr;
    uint32_t* d_tree_ancestor_mask  = nullptr;
    int32_t*  d_tree_branch_load    = nullptr;
    int32_t*  d_tree_branch_save    = nullptr;
    int32_t*  d_tree_accepted_nodes = nullptr;
    int       tree_graph_m          = 0;
    bool      tree_graph_want_logits = false;
    bool      tree_graph_has_taps   = false;
    bool      tree_graph_save_dn    = false;
    bool      tree_graph_failed     = false;
    cudaGraphExec_t tree_graph_exec = nullptr;
    cudaGraphExec_t tree_swap_prefix_graph = nullptr;
    cudaGraphExec_t tree_swap_layer_graph[MAX_SWAP_LAYERS] = {};
    cudaGraphExec_t tree_swap_suffix_graph = nullptr;

    std::atomic<bool> embed_preload_stop{false};
    std::thread       embed_preload_thread;
};

static inline void swap_destroy_batch_graphs(Qwen35Model* m) {
    for (int mi = 0; mi < Qwen35Model::NUM_BATCH_WIDTHS; ++mi) {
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
    if (m->tree_graph_exec) { cudaGraphExecDestroy(m->tree_graph_exec); m->tree_graph_exec = nullptr; }
    if (m->tree_swap_prefix_graph) { cudaGraphExecDestroy(m->tree_swap_prefix_graph); m->tree_swap_prefix_graph = nullptr; }
    for (int s = 0; s < Qwen35Model::MAX_SWAP_LAYERS; ++s) {
        if (m->tree_swap_layer_graph[s]) { cudaGraphExecDestroy(m->tree_swap_layer_graph[s]); m->tree_swap_layer_graph[s] = nullptr; }
    }
    if (m->tree_swap_suffix_graph) { cudaGraphExecDestroy(m->tree_swap_suffix_graph); m->tree_swap_suffix_graph = nullptr; }
    m->tree_graph_m = 0;
}

// Issue #94: GPU-side Q8_0 embedding dequantization (row_bytes/token instead of hidden*4 H2D + zero CPU loop)
__global__ void dequant_embed_q8_kernel(
    const uint8_t* __restrict__ q8_rows,
    float* __restrict__ out,
    int hidden,
    size_t row_bytes
) {
    const int t = blockIdx.y;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const uint8_t* row = q8_rows + static_cast<size_t>(t) * row_bytes;
    const int8_t q = reinterpret_cast<const int8_t*>(row)[idx];
    const __half s = reinterpret_cast<const __half*>(row + hidden)[idx >> 5];
    out[static_cast<size_t>(t) * hidden + idx] = static_cast<float>(q) * __half2float(s);
}

// Issue #93: Stream-ordered device scalar write (eliminates pinned-host hazard & cudaEventSynchronize)
__global__ void set_i32_kernel(int32_t* __restrict__ dst, int32_t val) {
    *dst = val;
}

static inline void launch_embed_q8_async(
    Qwen35Model* m,
    const int32_t* token_ids,
    int M,
    float* d_out,
    cudaStream_t stream
) {
    const size_t Q_BYTES = static_cast<size_t>(m->hidden);
    const size_t S_BYTES = static_cast<size_t>(m->hidden / 32) * sizeof(uint16_t);
    const size_t ROW_BYTES = m->embed_q8_row_bytes;
    for (int t = 0; t < M; ++t) {
        const size_t tid = static_cast<size_t>(token_ids[t]);
        uint8_t* dst = m->h_embed_q8_pinned + static_cast<size_t>(t) * ROW_BYTES;
        std::memcpy(dst, m->h_embed_q + tid * (size_t)m->hidden, Q_BYTES);
        std::memcpy(dst + Q_BYTES, m->h_embed_s + tid * (size_t)(m->hidden / 32), S_BYTES);
    }
    cudaMemcpyAsync(
        m->d_embed_q8, m->h_embed_q8_pinned,
        static_cast<size_t>(M) * ROW_BYTES,
        cudaMemcpyHostToDevice, stream
    );
    dequant_embed_q8_kernel<<<dim3(m->hidden / 256, M), 256, 0, stream>>>(m->d_embed_q8, d_out, m->hidden, ROW_BYTES);
}

// Issue #111: Single-DMA upload of DeviceStepParams (pos, eos, sample_step, dn_ptrs, draft_tokens) + Q8_0 embeddings.
// dequant_embed_q8_kernel runs inside the captured CUDA Graph (0 extra host launches per step).
static inline void upload_step_params_and_embed_async(
    Qwen35Model* m,
    const int32_t* token_ids,
    int M,
    int32_t pos0,
    int in_bank,
    int out_bank,
    int32_t eos_token,
    cudaStream_t stream
) {
    if (!m->dn_pingpong_active) {
        in_bank = 0;
        out_bank = 0;
    }
    auto* hp = m->h_step_params;
    hp->pos       = pos0;
    hp->eos_token = eos_token;
    hp->dn_ptrs[0] = reinterpret_cast<float*>((in_bank  == 0) ? m->d_ssm_slab  : m->d_ssm_backup);
    hp->dn_ptrs[1] = reinterpret_cast<float*>((out_bank == 0) ? m->d_ssm_slab  : m->d_ssm_backup);
    hp->dn_ptrs[2] = (in_bank  == 0) ? m->d_conv_slab : m->d_conv_backup;
    hp->dn_ptrs[3] = (out_bank == 0) ? m->d_conv_slab : m->d_conv_backup;
    const int n_draft = (M - 1 < Qwen35Model::MAX_BATCH) ? (M - 1) : Qwen35Model::MAX_BATCH;
    for (int t = 1; t <= n_draft; ++t) {
        hp->draft_tokens[t - 1] = token_ids[t];
    }

    const size_t Q_BYTES   = static_cast<size_t>(m->hidden);
    const size_t S_BYTES   = static_cast<size_t>(m->hidden / 32) * sizeof(uint16_t);
    const size_t ROW_BYTES = m->embed_q8_row_bytes;
    for (int t = 0; t < M; ++t) {
        const size_t tid = static_cast<size_t>(token_ids[t]);
        uint8_t* dst = m->h_embed_q8_pinned + static_cast<size_t>(t) * ROW_BYTES;
        std::memcpy(dst, m->h_embed_q + tid * (size_t)m->hidden, Q_BYTES);
        std::memcpy(dst + Q_BYTES, m->h_embed_s + tid * (size_t)(m->hidden / 32), S_BYTES);
    }
    const size_t total_bytes = sizeof(Qwen35Model::DeviceStepParams) + static_cast<size_t>(M) * ROW_BYTES;
    cudaMemcpyAsync(m->d_step_slab, m->h_step_slab, total_bytes, cudaMemcpyHostToDevice, stream);
}

// Issue #111: GPU-side fused greedy speculative verify/accept kernel (1 thread, 0 spill, <2 us inside CUDA Graph)
__global__ void spec_verify_accept_kernel(
    const int32_t* __restrict__ target_tokens,
    const Qwen35Model::DeviceStepParams* __restrict__ params,
    int M,
    MgtmVerifyPacket* __restrict__ out_pkt
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int K = M - 1;
    for (int i = 0; i < M; ++i) {
        out_pkt->raw_target_tokens[i] = target_tokens[i];
    }
    int n_acc = 0;
    while (n_acc < K && target_tokens[n_acc] == params->draft_tokens[n_acc]) {
        out_pkt->emitted_tokens[n_acc] = params->draft_tokens[n_acc];
        ++n_acc;
    }
    out_pkt->emitted_tokens[n_acc] = target_tokens[n_acc];
    int n_emit = n_acc + 1;
    int hit_eos = 0;
    const int eos = params->eos_token;
    if (eos >= 0) {
        for (int i = 0; i < n_emit; ++i) {
            if (out_pkt->emitted_tokens[i] == eos) {
                n_emit = i + 1;
                hit_eos = 1;
                break;
            }
        }
    }
    out_pkt->n_accepted = n_acc;
    out_pkt->n_emitted  = n_emit;
    out_pkt->hit_eos    = hit_eos;
    out_pkt->next_token = out_pkt->emitted_tokens[n_emit - 1];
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
// Issue #39: Single-pass float4/half2/char4 vectorized with barrier-free warp/half-warp Q8 quant
// (cuts 50 __syncthreads() down to 2 __syncthreads() per call; 64 calls/token).
// Issue #159: Single block of 1024 threads (32 warps, 1 float4/thread, dim <= 4096); G is 64 or 128.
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
    __shared__ float ssum[32];
    const int tid = threadIdx.x; // 0..1023
    const int dim4 = dim >> 2;   // multiple of 64 -> warp-uniform

    float4*       x4 = reinterpret_cast<float4*>(x);
    const float4* a4 = add_src ? reinterpret_cast<const float4*>(add_src) : nullptr;
    float4*       y4 = y_fp32 ? reinterpret_cast<float4*>(y_fp32) : nullptr;
    char4*        q4 = reinterpret_cast<char4*>(x_q8);
    const half2*  w2 = reinterpret_cast<const half2*>(w);

    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float sum = 0.0f;
    if (tid < dim4) {
        v = x4[tid];
        if (a4) {
            float4 av = a4[tid];
            v.x += av.x; v.y += av.y; v.z += av.z; v.w += av.w;
            x4[tid] = v;
        }
        sum = fmaf(v.x, v.x, sum);
        sum = fmaf(v.y, v.y, sum);
        sum = fmaf(v.z, v.z, sum);
        sum = fmaf(v.w, v.w, sum);
    }
    sum = warp_reduce_sum(sum);
    if ((tid & 31) == 0) ssum[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float t = ssum[tid];
        t = warp_reduce_sum(t);
        if (tid == 0) ssum[0] = rsqrtf(t / (float)dim + eps);
    }
    __syncthreads();
    const float inv_rms = ssum[0];

    if (tid < dim4) {
        float2 w01 = __half22float2(__ldg(w2 + tid * 2));
        float2 w23 = __half22float2(__ldg(w2 + tid * 2 + 1));
        float4 o;
        o.x = v.x * inv_rms * (1.0f + w01.x);
        o.y = v.y * inv_rms * (1.0f + w01.y);
        o.z = v.z * inv_rms * (1.0f + w23.x);
        o.w = v.w * inv_rms * (1.0f + w23.y);
        if (y4) y4[tid] = o;

        float amax = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        if constexpr (G == 128) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        }
        const float sc = fmaxf(amax / 127.0f, 1e-8f);
        if constexpr (G == 128) {
            if ((tid & 31) == 0) x_s[tid >> 5] = sc;
        } else {
            if ((tid & 15) == 0) x_s[tid >> 4] = sc;
        }
        const float inv_sc = 1.0f / sc;
        auto q8 = [&](float fv) -> int8_t {
            int qi = __float2int_rn(fv * inv_sc);
            return static_cast<int8_t>(max(-127, min(127, qi)));
        };
        q4[tid] = make_char4(q8(o.x), q8(o.y), q8(o.z), q8(o.w));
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
    const int K2 = K >> 1;
    const half2*  wa2 = reinterpret_cast<const half2*>(Wa + (size_t)row * K);
    const half2*  wb2 = reinterpret_cast<const half2*>(Wb + (size_t)row * K);
    const float2* x2  = reinterpret_cast<const float2*>(x);
    float acc_a = 0.0f;
    float acc_b = 0.0f;
    #pragma unroll 4
    for (int k = lane; k < K2; k += 32) {
        const float2 xv = __ldg(x2 + k);
        const float2 a2 = __half22float2(__ldg(wa2 + k));
        const float2 b2 = __half22float2(__ldg(wb2 + k));
        acc_a = fmaf(a2.x, xv.x, acc_a);
        acc_a = fmaf(a2.y, xv.y, acc_a);
        acc_b = fmaf(b2.x, xv.x, acc_b);
        acc_b = fmaf(b2.y, xv.y, acc_b);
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
    const size_t layer_off4 = (size_t)lin_idx * (size_t)channels;
    const float4* st_in4  = reinterpret_cast<const float4*>(d_dn_ptrs[2]) + layer_off4;
    float4*       st_out4 = reinterpret_cast<float4*>(d_dn_ptrs[3]) + layer_off4;
    const float4 st = st_in4[c];
    const float s0 = st.y;
    const float s1 = st.z;
    const float s2 = st.w;
    const float s3 = qkv[c];
    st_out4[c] = make_float4(s0, s1, s2, s3);
    const half2* cw2 = reinterpret_cast<const half2*>(conv_w) + (size_t)c * 2;
    const float2 w01 = __half22float2(__ldg(cw2 + 0));
    const float2 w23 = __half22float2(__ldg(cw2 + 1));
    float v = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, s3 * w23.y)));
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
    __shared__ float s_abuf[4];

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

    // Fused Q8 quantization (group_size = 128 or 64) — use s_abuf to avoid sbuf[0] data race (Issue #46)
    float amax = warp_reduce_max(fabsf(val));
    if ((j & 31) == 0) s_abuf[j >> 5] = amax;
    __syncthreads();
    float sc;
    if (group_size == 128) {
        float m = fmaxf(fmaxf(s_abuf[0], s_abuf[1]), fmaxf(s_abuf[2], s_abuf[3]));
        sc = fmaxf(m / 127.0f, 1e-8f);
        if (j == 0) x_s[h] = sc;
    } else {
        int half_id = j >> 6;
        float m = fmaxf(s_abuf[half_id * 2], s_abuf[half_id * 2 + 1]);
        sc = fmaxf(m / 127.0f, 1e-8f);
        if ((j & 63) == 0) x_s[h * 2 + half_id] = sc;
    }
    int q = __float2int_rn(val / sc);
    q = max(-127, min(127, q));
    x_q8[h * 128 + j] = (int8_t)q;
}

// Single-read register-resident DeltaNet recurrence: caches each thread's 32 FP32 SSM
// elements directly in registers (0 bytes spill, 1.5 KiB smem vs 17.9 KiB) for higher SM
// occupancy (+15.8% on GTX 1650) while reading Sh_in from GDDR6 ONCE instead of twice.
// Grid: dim3(32, 4) = 128 blocks (32 heads x 4 column tiles of 32), Block: 128 threads (4 warps).
__global__ __launch_bounds__(128, 6)
void deltanet_recurrence_tile_kernel(
    const float* __restrict__ qkv,        // [8192]: Q[2048], K[2048], V[4096]
    const float* __restrict__ a,          // [32]
    const float* __restrict__ b,          // [32]
    const float* __restrict__ A_log,      // [32]
    const float* __restrict__ dt_bias,    // [32]
    float* const* __restrict__ d_dn_ptrs, // [4]: ssm_in, ssm_out, conv_in, conv_out
    int lin_idx,
    float* __restrict__ out_buf           // [4096] (reuses d_proj before out_proj)
) {
    const int h      = blockIdx.x;
    const int tile   = blockIdx.y;        // 0..3 -> j_base = tile * 32
    const int tid    = threadIdx.x;       // 0..127
    const int warp   = tid >> 5;          // 0..3 -> 32 rows i per warp
    const int lane   = tid & 31;          // 0..31 -> column within tile
    const int j      = tile * 32 + lane;  // 0..127
    const int kh     = h >> 1;

    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float s_part[4][32];       // 512 B partial reductions for v_pred
    __shared__ float s_part_out[4][32];   // 512 B partial reductions for out_j (Issue #130: avoids WAR hazard)
    __shared__ float sbuf_q[4];
    __shared__ float sbuf_k[4];

    // 1. Fused Q & K L2-normalization (single sync)
    const float qv = __ldg(qkv + kh * 128 + tid);
    const float kv = __ldg(qkv + 2048 + kh * 128 + tid);
    float q2 = warp_reduce_sum(qv * qv);
    float k2 = warp_reduce_sum(kv * kv);
    if (lane == 0) {
        sbuf_q[warp] = q2;
        sbuf_k[warp] = k2;
    }
    __syncthreads();
    if (tid < 32) {
        float tq = (tid < 4) ? sbuf_q[tid] : 0.0f;
        float tk = (tid < 4) ? sbuf_k[tid] : 0.0f;
        tq = warp_reduce_sum(tq);
        tk = warp_reduce_sum(tk);
        if (tid == 0) {
            sbuf_q[0] = rsqrtf(tq + 1e-6f) * 0.08838834764831845f;
            sbuf_k[0] = rsqrtf(tk + 1e-6f);
        }
    }
    __syncthreads();
    sq[tid] = qv * sbuf_q[0];
    sk[tid] = kv * sbuf_k[0];
    __syncthreads();

    const float ab    = a[h] + dt_bias[h];
    const float sp    = (ab > 20.0f) ? ab : log1pf(expf(ab));
    const float alpha = expf(-expf(A_log[h]) * sp);
    const float beta  = 1.0f / (1.0f + expf(-b[h]));

    const size_t head_off = (size_t)lin_idx * (32ULL * 16384) + (size_t)h * 16384;
    const half* Sh_in    = reinterpret_cast<const half*>(d_dn_ptrs[0]) + head_off;
    half*       Sh_out   = reinterpret_cast<half*>(d_dn_ptrs[1]) + head_off;

    const int i_begin = warp * 32;

    // 2. Single coalesced FP16 DRAM read of Sh_in -> cache in FP32 registers + partial v_pred
    float reg_s[32];
    float vp = 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        float s_old = __half2float(Sh_in[(i_begin + k) * 128 + j]);
        reg_s[k] = s_old;
        vp = fmaf(s_old, sk[i_begin + k], vp);
    }
    s_part[warp][lane] = vp;
    __syncthreads();

    const float v_pred = alpha * (s_part[0][lane] + s_part[1][lane] + s_part[2][lane] + s_part[3][lane]);
    const float vh     = __ldg(qkv + 4096 + h * 128 + j);
    const float delta  = beta * (vh - v_pred);

    // 3. Update state from registers (ZERO second DRAM read, ZERO smem tile!) + write FP16 Sh_out + partial out_j
    float oj = 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        float s_new = fmaf(sk[i_begin + k], delta, alpha * reg_s[k]);
        Sh_out[(i_begin + k) * 128 + j] = __float2half_rn(s_new);
        oj = fmaf(s_new, sq[i_begin + k], oj);
    }
    s_part_out[warp][lane] = oj;
    __syncthreads();

    if (warp == 0) {
        out_buf[h * 128 + j] = s_part_out[0][lane] + s_part_out[1][lane] + s_part_out[2][lane] + s_part_out[3][lane];
    }
}

// Companion RMSNormGated + Q8 quantization epilogue (reads 16 KiB out_buf from L2)
// Grid: 32 blocks (heads), Block: 128 threads
__global__ void deltanet_gated_norm_quant_kernel(
    const float* __restrict__ out_buf,   // [4096]
    const float* __restrict__ z,         // [4096]
    const float* __restrict__ lin_norm,  // [128]
    int8_t* __restrict__ x_q8,           // [4096]
    float* __restrict__ x_s,             // [4096 / group_size]
    int group_size                       // 64 or 128
) {
    const int h = blockIdx.x;
    const int j = threadIdx.x; // 0..127
    __shared__ float sbuf[4];
    __shared__ float s_abuf[4];

    const float out_j = out_buf[h * 128 + j];
    float o2 = warp_reduce_sum(out_j * out_j);
    if ((j & 31) == 0) sbuf[j >> 5] = o2;
    __syncthreads();
    if (j < 32) {
        float t = (j < 4) ? sbuf[j] : 0.0f;
        t = warp_reduce_sum(t);
        if (j == 0) sbuf[0] = rsqrtf(t / 128.0f + 1e-6f);
    }
    __syncthreads();
    const float zv = z[h * 128 + j];
    const float silu_z = zv / (1.0f + expf(-zv));
    const float val = (out_j * sbuf[0] * lin_norm[j]) * silu_z;

    float amax = warp_reduce_max(fabsf(val));
    if ((j & 31) == 0) s_abuf[j >> 5] = amax;
    __syncthreads();
    float sc;
    if (group_size == 128) {
        float m = fmaxf(fmaxf(s_abuf[0], s_abuf[1]), fmaxf(s_abuf[2], s_abuf[3]));
        sc = fmaxf(m / 127.0f, 1e-8f);
        if (j == 0) x_s[h] = sc;
    } else {
        int half_id = j >> 6;
        float m = fmaxf(s_abuf[half_id * 2], s_abuf[half_id * 2 + 1]);
        sc = fmaxf(m / 127.0f, 1e-8f);
        if ((j & 63) == 0) x_s[h * 2 + half_id] = sc;
    }
    int q = __float2int_rn(val / sc);
    q = max(-127, min(127, q));
    x_q8[h * 128 + j] = (int8_t)q;
}

// Full Attention Q/K Gemma RMSNorm + Partial RoPE (rotary_dim=64, theta=1e7) + Q8_64 KV cache store
// Grid: 20 blocks (0..15 = Q heads, 16..19 = K/V heads), Block: 256 threads
__global__ void full_attn_qknorm_rope_cache_kernel(
    float* __restrict__ q_and_gate,  // [16, 2, 256]
    float* __restrict__ k_buf,       // [4, 256]
    const float* __restrict__ v_buf, // [4, 256]
    const half* __restrict__ q_norm_w,
    const half* __restrict__ k_norm_w,
    int8_t* __restrict__ k_cache,    // [max_ctx, 4, 256] Q8 (group=64)
    int8_t* __restrict__ v_cache,    // [max_ctx, 4, 256] Q8 (group=64)
    half* __restrict__ k_scale,      // [max_ctx, 4, 4]
    half* __restrict__ v_scale,      // [max_ctx, 4, 4]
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
        // Issue #159: precomputed theta=1e7 inv_freq[0..31] + single sincosf (no per-token powf).
        static constexpr float kRopeInvFreq[32] = {
            1.00000000e+00f, 6.04296386e-01f, 3.65174115e-01f, 2.20673412e-01f,
            1.33352146e-01f, 8.05842131e-02f, 4.86967526e-02f, 2.94272713e-02f,
            1.77827943e-02f, 1.07460786e-02f, 6.49381615e-03f, 3.92418960e-03f,
            2.37137368e-03f, 1.43301259e-03f, 8.65964335e-04f, 5.23299124e-04f,
            3.16227757e-04f, 1.91095297e-04f, 1.15478198e-04f, 6.97830564e-05f,
            4.21696503e-05f, 2.54829677e-05f, 1.53992652e-05f, 9.30572041e-06f,
            5.62341325e-06f, 3.39820832e-06f, 2.05352503e-06f, 1.24093776e-06f,
            7.49894209e-07f, 4.53158364e-07f, 2.73841963e-07f, 1.65481710e-07f,
        };
        const int pair = d & 31;
        const float ang = (float)pos * kRopeInvFreq[pair];
        float s, c;
        sincosf(ang, &s, &c);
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
    const size_t off = ((size_t)pos * 4 + kh) * 256 + d;
    k_cache[off] = mgtm_quant_q8_elem(kv, 1.0f / k_sc);
    v_cache[off] = mgtm_quant_q8_elem(vv, 1.0f / v_sc);
    if ((d & 63) == 0) {
        const size_t sc_off = ((size_t)pos * 4 + kh) * 4 + g;
        k_scale[sc_off] = __float2half(k_sc);
        v_scale[sc_off] = __float2half(v_sc);
    }
}

// Vectorized 64-bit (uint2 = 8 int8s/lane) Q8_64 Full Attention online-softmax decode (GQA 16:4) + sigmoid(gate)
// Grid: 16 blocks (qh = 0..15), Block: 32 threads (1 warp -> 0 __syncthreads() in KV loop)
__global__ void full_attn_decode_kernel(
    const float* __restrict__ q_and_gate, // [16, 2, 256]
    const int8_t* __restrict__ k_cache,   // [max_ctx, 4, 256] Q8 (256B aligned per head)
    const int8_t* __restrict__ v_cache,   // [max_ctx, 4, 256] Q8 (256B aligned per head)
    const half* __restrict__ k_scale,     // [max_ctx, 4, 4]
    const half* __restrict__ v_scale,     // [max_ctx, 4, 4]
    int8_t* __restrict__ x_q8,            // [4096]
    float* __restrict__ x_s,              // [4096 / group_size]
    int group_size,                       // 64 or 128
    const int32_t* __restrict__ d_pos
) {
    const int seq_len = (*d_pos) + 1;
    const int qh = blockIdx.x;
    const int lane = threadIdx.x; // 0..31 -> 8 contiguous dims per lane
    const int grp = lane >> 3;    // 0..3 (group of 64 dims)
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

// FlashDecoding Split-KV Stage 1 (Issue #53):
// Parallelizes long-context KV scan across FA_SPLIT_K=16 blocks per head (256 blocks total)
// using 64-bit uint2 Q8_64 loads and 0 __syncthreads().
// Grid: dim3(16, FA_SPLIT_K), Block: 32 threads
__global__ void full_attn_decode_splitk_kernel(
    const float* __restrict__ q_and_gate, // [16, 2, 256]
    const int8_t* __restrict__ k_cache,   // [max_ctx, 4, 256] Q8
    const int8_t* __restrict__ v_cache,   // [max_ctx, 4, 256] Q8
    const half* __restrict__ k_scale,     // [max_ctx, 4, 4]
    const half* __restrict__ v_scale,     // [max_ctx, 4, 4]
    float* __restrict__ part_o,           // [16 * FA_SPLIT_K, 256]
    float* __restrict__ part_ml,          // [16 * FA_SPLIT_K, 2]
    const int32_t* __restrict__ d_pos
) {
    const int seq_len = (*d_pos) + 1;
    const int qh   = blockIdx.x;
    const int sp   = blockIdx.y;
    const int nsp  = gridDim.y;
    const int lane = threadIdx.x;
    const int grp  = lane >> 3;
    const int kh   = qh >> 2;
    const int slot = qh * nsp + sp;

    // For short sequences (< 256), let split 0 handle everything so latency matches single-block
    int t_start, t_end;
    if (seq_len < 256) {
        t_start = (sp == 0) ? 0 : seq_len;
        t_end   = seq_len;
    } else {
        const int chunk = (seq_len + nsp - 1) / nsp;
        t_start = sp * chunk;
        t_end   = min(seq_len, t_start + chunk);
    }

    if (t_start >= t_end) {
        if (lane == 0) {
            part_ml[slot * 2]     = -1e30f;
            part_ml[slot * 2 + 1] = 0.0f;
        }
        return;
    }

    const float4* qg4 = reinterpret_cast<const float4*>(q_and_gate + qh * 512);
    const float4 qv0 = __ldg(qg4 + lane * 2);
    const float4 qv1 = __ldg(qg4 + lane * 2 + 1);
    const float scale = 0.0625f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int t = t_start; t < t_end; ++t) {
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

    float4* po4 = reinterpret_cast<float4*>(part_o + (size_t)slot * 256);
    po4[lane * 2]     = make_float4(a0, a1, a2, a3);
    po4[lane * 2 + 1] = make_float4(a4, a5, a6, a7);
    if (lane == 0) {
        part_ml[slot * 2]     = m_max;
        part_ml[slot * 2 + 1] = l_sum;
    }
}

// FlashDecoding Split-KV Stage 2 Combine + Sigmoid Gate + Q8 Quant (Issue #53)
// Grid: 16 blocks (qh = 0..15), Block: 32 threads (0 __syncthreads())
__global__ void full_attn_decode_combine_kernel(
    const float* __restrict__ q_and_gate, // [16, 2, 256]
    const float* __restrict__ part_o,     // [16 * FA_SPLIT_K, 256]
    const float* __restrict__ part_ml,    // [16 * FA_SPLIT_K, 2]
    int num_splits,
    int8_t* __restrict__ x_q8,            // [4096]
    float* __restrict__ x_s,              // [4096 / group_size]
    int group_size
) {
    const int qh   = blockIdx.x;
    const int lane = threadIdx.x;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int sp = 0; sp < num_splits; ++sp) {
        const int slot = qh * num_splits + sp;
        const float ls = __ldg(part_ml + slot * 2 + 1);
        if (ls <= 0.0f) continue;
        const float ms = __ldg(part_ml + slot * 2);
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
    const float4* qg4 = reinterpret_cast<const float4*>(q_and_gate + qh * 512);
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

// Stage-2 warp argmax reducer used exclusively by sample_gumbel_stage1_kernel (temperature-only sampling).
// Note (Issue #66): Greedy decoding uses fused gemm_dp4a_v4_argmax directly (unused argmax_stage1_kernel removed).
__global__ void argmax_stage2_kernel(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs,
    int num_blocks,
    int32_t* __restrict__ out_idx
) {
    const int lane = threadIdx.x;
    float v = -1e30f;
    int32_t idx = 0;
    for (int i = lane; i < num_blocks; i += 32) {
        float cv = block_vals[i];
        if (cv > v) { v = cv; idx = block_idxs[i]; }
    }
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
        float gumbel = -__logf(-__logf(u));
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

// Minimal self-contained SHA-256 for fast header_meta_sha256 verification (Issue #43)
struct MgtmSha256 {
    uint32_t s[8];
    uint64_t bitlen;
    uint8_t  buf[64];
    size_t   buflen;

    void init() {
        s[0]=0x6a09e667u; s[1]=0xbb67ae85u; s[2]=0x3c6ef372u; s[3]=0xa54ff53au;
        s[4]=0x510e527fu; s[5]=0x9b05688cu; s[6]=0x1f83d9abu; s[7]=0x5be0cd19u;
        bitlen = 0; buflen = 0;
    }
    static inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void compress(const uint8_t b[64]) {
        static const uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = ((uint32_t)b[i*4]<<24)|((uint32_t)b[i*4+1]<<16)|((uint32_t)b[i*4+2]<<8)|b[i*4+3];
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15],7) ^ rotr(w[i-15],18) ^ (w[i-15] >> 3);
            uint32_t s1 = rotr(w[i-2],17) ^ rotr(w[i-2],19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=s[0], bb=s[1], c=s[2], d=s[3], e=s[4], f=s[5], g=s[6], h=s[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e,6) ^ rotr(e,11) ^ rotr(e,25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a,2) ^ rotr(a,13) ^ rotr(a,22);
            uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
            uint32_t t2 = S0 + maj;
            h=g; g=f; f=e; e=d+t1; d=c; c=bb; bb=a; a=t1+t2;
        }
        s[0]+=a; s[1]+=bb; s[2]+=c; s[3]+=d; s[4]+=e; s[5]+=f; s[6]+=g; s[7]+=h;
    }
    void update(const void* data, size_t len) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        bitlen += (uint64_t)len * 8ULL;
        while (len > 0) {
            size_t take = std::min(len, 64 - buflen);
            std::memcpy(buf + buflen, p, take);
            buflen += take; p += take; len -= take;
            if (buflen == 64) { compress(buf); buflen = 0; }
        }
    }
    void final(uint8_t out[32]) {
        buf[buflen++] = 0x80;
        if (buflen > 56) {
            while (buflen < 64) buf[buflen++] = 0;
            compress(buf); buflen = 0;
        }
        while (buflen < 56) buf[buflen++] = 0;
        for (int i = 0; i < 8; ++i) buf[56 + i] = (uint8_t)(bitlen >> (56 - i * 8));
        compress(buf);
        for (int i = 0; i < 8; ++i) {
            out[i*4]   = (uint8_t)(s[i] >> 24);
            out[i*4+1] = (uint8_t)(s[i] >> 16);
            out[i*4+2] = (uint8_t)(s[i] >> 8);
            out[i*4+3] = (uint8_t)(s[i]);
        }
    }
};

static inline bool mgtm_range_in_file(uint64_t off, uint64_t sz, uint64_t fsize) {
    if (sz == 0) return off <= fsize;
    return off <= fsize && sz <= (fsize - off);
}

// Issue #82: UTF-8 path fopen helper so non-ASCII (e.g. Japanese) Windows paths open cleanly
static inline FILE* mgtm_fopen_utf8(const char* path, const char* mode) {
    if (!path || !mode) return nullptr;
#ifdef _WIN32
    int wplen = MultiByteToWideChar(CP_UTF8, 0, path, -1, nullptr, 0);
    int wmlen = MultiByteToWideChar(CP_UTF8, 0, mode, -1, nullptr, 0);
    if (wplen > 0 && wmlen > 0) {
        std::vector<wchar_t> wpath((size_t)wplen);
        std::vector<wchar_t> wmode((size_t)wmlen);
        MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath.data(), wplen);
        MultiByteToWideChar(CP_UTF8, 0, mode, -1, wmode.data(), wmlen);
        FILE* fp = _wfopen(wpath.data(), wmode.data());
        if (fp) return fp;
    }
#endif
    return std::fopen(path, mode);
}

static inline void parse_eos_ids_from_meta_json(const std::string& json, std::vector<int32_t>& out) {
    out.clear();
    if (json.empty()) return;
    size_t pos = json.find("\"eos_token_ids\"");
    if (pos == std::string::npos) pos = json.find("\"eos_token_id\"");
    if (pos == std::string::npos) return;
    pos = json.find(':', pos);
    if (pos == std::string::npos) return;
    ++pos;
    auto skip_ws = [&]() {
        while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\r' || json[pos] == '\n')) ++pos;
    };
    auto parse_one_int = [&](int32_t& val) -> bool {
        skip_ws();
        if (pos >= json.size() || json[pos] < '0' || json[pos] > '9') return false;
        int64_t v = 0;
        while (pos < json.size() && json[pos] >= '0' && json[pos] <= '9') {
            v = v * 10 + (json[pos++] - '0');
            if (v > INT32_MAX) return false;
        }
        val = (int32_t)v;
        return true;
    };
    skip_ws();
    if (pos < json.size() && json[pos] == '[') {
        ++pos;
        while (pos < json.size()) {
            skip_ws();
            if (pos < json.size() && json[pos] == ']') break;
            int32_t v = -1;
            if (!parse_one_int(v)) break;
            if (std::find(out.begin(), out.end(), v) == out.end()) out.push_back(v);
            skip_ws();
            if (pos < json.size() && json[pos] == ',') { ++pos; continue; }
            break;
        }
    } else {
        int32_t v = -1;
        if (parse_one_int(v)) out.push_back(v);
    }
}

MGTM_API int32_t magatama_model_get_eos_ids(
    void* handle,
    int32_t* out_ids,
    int32_t max_ids
) {
    using namespace magatama;
    if (!handle) return -1;
    auto* m = static_cast<Qwen35Model*>(handle);
    if (!out_ids || max_ids <= 0) return (int32_t)m->eos_token_ids.size();
    int32_t n = std::min<int32_t>(max_ids, (int32_t)m->eos_token_ids.size());
    for (int32_t i = 0; i < n; ++i) out_ids[i] = m->eos_token_ids[(size_t)i];
    return n;
}

static bool tkv_ensure_segments(magatama::Qwen35Model* m, int32_t pos_end) {
    using namespace magatama;
    if (!m || !m->tiered_kv_active || pos_end <= 0) return true;
    const int pages_needed = (pos_end + TKV_PAGE_SIZE - 1) / TKV_PAGE_SIZE;
    const int segs_needed  = std::min<int>(TKV_MAX_SEGS, (pages_needed + TKV_SEG_PAGES - 1) / TKV_SEG_PAGES);
    bool updated = false;
    for (int s = 0; s < segs_needed; ++s) {
        if (m->tkv_seg_hptr[s] != nullptr) continue;
        void* hptr = nullptr;
        void* dptr = nullptr;
        cudaError_t ce = cudaHostAlloc(&hptr, TKV_SEG_BYTES, cudaHostAllocMapped | cudaHostAllocPortable);
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "[TKV-256K] cudaHostAlloc(seg=%d, %.1f MiB) failed: %s\n",
                         s, (double)TKV_SEG_BYTES / 1048576.0, cudaGetErrorString(ce));
            return false;
        }
        ce = cudaHostGetDevicePointer(&dptr, hptr, 0);
        if (ce != cudaSuccess) {
            cudaFreeHost(hptr);
            std::fprintf(stderr, "[TKV-256K] cudaHostGetDevicePointer(seg=%d) failed: %s\n", s, cudaGetErrorString(ce));
            return false;
        }
        m->tkv_seg_hptr[s] = hptr;
        m->tkv_host_state.seg_dptr[s] = static_cast<uint8_t*>(dptr);
        if (s + 1 > m->tkv_num_segs) m->tkv_num_segs = s + 1;
        updated = true;
    }
    if (updated && m->d_tkv_state) {
        cudaMemcpy(m->d_tkv_state, &m->tkv_host_state, sizeof(TkvDeviceState), cudaMemcpyHostToDevice);
    }
    return true;
}

static void tkv_free(magatama::Qwen35Model* m) {
    if (!m) return;
    auto& hs = m->tkv_host_state;
    if (hs.k_vram) cudaFree(hs.k_vram);
    if (hs.v_vram) cudaFree(hs.v_vram);
    if (hs.ks_vram) cudaFree(hs.ks_vram);
    if (hs.vs_vram) cudaFree(hs.vs_vram);
    if (hs.k_min) cudaFree(hs.k_min);
    if (hs.k_max) cudaFree(hs.k_max);
    if (hs.k_mm_sc) cudaFree(hs.k_mm_sc);
    if (hs.page_scores) cudaFree(hs.page_scores);
    if (hs.page_to_slot) cudaFree(hs.page_to_slot);
    if (hs.slot_to_page) cudaFree(hs.slot_to_page);
    if (hs.ret_cursor) cudaFree(hs.ret_cursor);
    if (hs.active_pages) cudaFree(hs.active_pages);
    if (hs.active_slots) cudaFree(hs.active_slots);
    if (hs.active_count) cudaFree(hs.active_count);
    if (hs.miss_pages) cudaFree(hs.miss_pages);
    if (hs.miss_slots) cudaFree(hs.miss_slots);
    if (hs.miss_count) cudaFree(hs.miss_count);
    if (m->d_tkv_state) cudaFree(m->d_tkv_state);
    for (int s = 0; s < magatama::TKV_MAX_SEGS; ++s) {
        if (m->tkv_seg_hptr[s]) {
            cudaFreeHost(m->tkv_seg_hptr[s]);
            m->tkv_seg_hptr[s] = nullptr;
        }
    }
    std::memset(&hs, 0, sizeof(hs));
    m->d_tkv_state = nullptr;
    m->tiered_kv_active = false;
    m->tkv_max_pages = 0;
    m->tkv_num_segs = 0;
    m->tkv_vram_bytes = 0;
}

static bool tkv_alloc_vram(magatama::Qwen35Model* m, int32_t max_ctx) {
    using namespace magatama;
    const int max_pages = (max_ctx + TKV_PAGE_SIZE - 1) / TKV_PAGE_SIZE;
    if (max_pages <= 0 || max_pages > TKV_MAX_PAGES) {
        std::fprintf(stderr, "[TKV-256K] max_ctx=%d requires %d pages (max supported: %d = 262,144 tok)\n",
                     max_ctx, max_pages, TKV_MAX_PAGES);
        return false;
    }
    auto& hs = m->tkv_host_state;
    std::memset(&hs, 0, sizeof(hs));
    hs.max_pages = max_pages;

    const size_t kv_bytes = (size_t)TKV_NUM_FA_LAYERS * TKV_TOTAL_SLOTS * TKV_K_PAGE_BYTES;      // 48 MiB each
    const size_t sc_bytes = (size_t)TKV_NUM_FA_LAYERS * TKV_TOTAL_SLOTS * TKV_KS_PAGE_BYTES;     // 1.5 MiB each
    const size_t mm_bytes = (size_t)TKV_NUM_FA_LAYERS * max_pages * TKV_KV_HEADS * TKV_HEAD_DIM; // 32 MiB each @256k
    const size_t ms_bytes = (size_t)TKV_NUM_FA_LAYERS * max_pages * TKV_KV_HEADS * sizeof(half); // 256 KiB @256k
    const size_t p2s_bytes = (size_t)TKV_NUM_FA_LAYERS * max_pages * sizeof(int32_t);
    const size_t s2p_bytes = (size_t)TKV_NUM_FA_LAYERS * TKV_RET_SLOTS * sizeof(int32_t);

    auto ok = [](cudaError_t ce) { return ce == cudaSuccess; };
    if (!ok(cudaMalloc(&hs.k_vram, kv_bytes)) ||
        !ok(cudaMalloc(&hs.v_vram, kv_bytes)) ||
        !ok(cudaMalloc(&hs.ks_vram, sc_bytes)) ||
        !ok(cudaMalloc(&hs.vs_vram, sc_bytes)) ||
        !ok(cudaMalloc(&hs.k_min, mm_bytes)) ||
        !ok(cudaMalloc(&hs.k_max, mm_bytes)) ||
        !ok(cudaMalloc(&hs.k_mm_sc, ms_bytes)) ||
        !ok(cudaMalloc(&hs.page_scores, (size_t)max_pages * sizeof(float))) ||
        !ok(cudaMalloc(&hs.page_to_slot, p2s_bytes)) ||
        !ok(cudaMalloc(&hs.slot_to_page, s2p_bytes)) ||
        !ok(cudaMalloc(&hs.ret_cursor, (size_t)TKV_NUM_FA_LAYERS * sizeof(int32_t))) ||
        !ok(cudaMalloc(&hs.active_pages, (size_t)TKV_ACTIVE_MAX * sizeof(int32_t))) ||
        !ok(cudaMalloc(&hs.active_slots, (size_t)TKV_ACTIVE_MAX * sizeof(int32_t))) ||
        !ok(cudaMalloc(&hs.active_count, sizeof(int32_t))) ||
        !ok(cudaMalloc(&hs.miss_pages, (size_t)TKV_TOP_K * sizeof(int32_t))) ||
        !ok(cudaMalloc(&hs.miss_slots, (size_t)TKV_TOP_K * sizeof(int32_t))) ||
        !ok(cudaMalloc(&hs.miss_count, sizeof(int32_t))) ||
        !ok(cudaMalloc(&m->d_tkv_state, sizeof(TkvDeviceState)))) {
        tkv_free(m);
        return false;
    }

    m->tiered_kv_active = true;
    m->tkv_max_pages = max_pages;
    m->tkv_vram_bytes = kv_bytes * 2 + sc_bytes * 2 + mm_bytes * 2 + ms_bytes
                      + (size_t)max_pages * sizeof(float) + p2s_bytes + s2p_bytes
                      + sizeof(TkvDeviceState);
    // Lazily allocate segment 0 immediately so the first 8,192 tokens are ready
    if (!tkv_ensure_segments(m, 1)) {
        tkv_free(m);
        return false;
    }
    cudaMemcpy(m->d_tkv_state, &hs, sizeof(TkvDeviceState), cudaMemcpyHostToDevice);
    std::fprintf(stderr,
        "[TKV-256K] Page-Selective Tiered KV active: max_ctx=%d (%d pages) | VRAM=%.1f MiB (vs %.1f MiB dense) | Host-Pinned seg0=%.1f MiB (lazy up to %.1f MiB)\n",
        max_ctx, max_pages, (double)m->tkv_vram_bytes / 1048576.0,
        (double)max_ctx * 16896.0 / 1048576.0,
        (double)TKV_SEG_BYTES / 1048576.0,
        (double)((max_pages + TKV_SEG_PAGES - 1) / TKV_SEG_PAGES) * (double)TKV_SEG_BYTES / 1048576.0);
    return true;
}

static void tkv_reset(magatama::Qwen35Model* m, cudaStream_t stream) {
    using namespace magatama;
    if (!m || !m->tiered_kv_active) return;
    auto& hs = m->tkv_host_state;
    const size_t kv_bytes = (size_t)TKV_NUM_FA_LAYERS * TKV_TOTAL_SLOTS * TKV_K_PAGE_BYTES;
    const size_t sc_bytes = (size_t)TKV_NUM_FA_LAYERS * TKV_TOTAL_SLOTS * TKV_KS_PAGE_BYTES;
    const size_t mm_bytes = (size_t)TKV_NUM_FA_LAYERS * m->tkv_max_pages * TKV_KV_HEADS * TKV_HEAD_DIM;
    const size_t ms_bytes = (size_t)TKV_NUM_FA_LAYERS * m->tkv_max_pages * TKV_KV_HEADS * sizeof(half);
    cudaMemsetAsync(hs.k_vram, 0, kv_bytes, stream);
    cudaMemsetAsync(hs.v_vram, 0, kv_bytes, stream);
    cudaMemsetAsync(hs.ks_vram, 0, sc_bytes, stream);
    cudaMemsetAsync(hs.vs_vram, 0, sc_bytes, stream);
    cudaMemsetAsync(hs.k_min, 0, mm_bytes, stream);
    cudaMemsetAsync(hs.k_max, 0, mm_bytes, stream);
    cudaMemsetAsync(hs.k_mm_sc, 0, ms_bytes, stream);
    cudaMemsetAsync(hs.page_to_slot, 0xFF, (size_t)TKV_NUM_FA_LAYERS * m->tkv_max_pages * sizeof(int32_t), stream); // -1
    cudaMemsetAsync(hs.slot_to_page, 0xFF, (size_t)TKV_NUM_FA_LAYERS * TKV_RET_SLOTS * sizeof(int32_t), stream);   // -1
    cudaMemsetAsync(hs.ret_cursor, 0, (size_t)TKV_NUM_FA_LAYERS * sizeof(int32_t), stream);
    cudaMemsetAsync(hs.active_count, 0, sizeof(int32_t), stream);
    cudaMemsetAsync(hs.miss_count, 0, sizeof(int32_t), stream);
}

MGTM_API int32_t magatama_model_load_on_device(
    int32_t device_id,
    const char* mgtm_path,
    int32_t max_ctx,
    void** out_handle,
    MgtmModelInfo* out_info
) {
    using namespace magatama;
    if (!mgtm_path || !out_handle) return -1;
    if (max_ctx < 64 || max_ctx > 262144) return -1;

    int dev_count = 0;
    cudaError_t dev_err = cudaGetDeviceCount(&dev_count);
    if (dev_err != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "[MGTM-LOAD] No CUDA devices available (%s)\n", cudaGetErrorString(dev_err));
        return -7;
    }
    if (device_id < 0 || device_id >= dev_count) {
        std::fprintf(stderr, "[MGTM-LOAD] Invalid CUDA device_id=%d (available: 0..%d)\n", device_id, dev_count - 1);
        return -7;
    }

    FILE* fp = mgtm_fopen_utf8(mgtm_path, "rb");
    if (!fp) return -2;

    // Issue #12: Determine actual file size before trusting any header offset/size/count
    if (mgtm_fseek64(fp, 0, SEEK_END) != 0) { std::fclose(fp); return -3; }
    int64_t actual_fsize_i64 = mgtm_ftell64(fp);
    if (actual_fsize_i64 < (int64_t)sizeof(MgtmHeaderRaw)) {
        std::fprintf(stderr, "[MGTM-LOAD] File too small (%lld bytes)\n", (long long)actual_fsize_i64);
        std::fclose(fp); return -3;
    }
    const uint64_t actual_fsize = static_cast<uint64_t>(actual_fsize_i64);
    mgtm_fseek64(fp, 0, SEEK_SET);

    MgtmHeaderRaw hdr;
    if (std::fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) { std::fclose(fp); return -3; }
    if (std::memcmp(hdr.magic, "MGTM\0\0\0\0", 8) != 0 || hdr.version != 1 || hdr.header_size != sizeof(MgtmHeaderRaw)) {
        std::fprintf(stderr, "[MGTM-LOAD] Invalid magic/version/header_size\n");
        std::fclose(fp); return -4;
    }

    // Strict bounds validation (Issue #12)
    static constexpr uint32_t MAX_TENSORS = 65536u;
    static constexpr uint64_t MAX_META_BYTES = 64ULL << 20;
    static constexpr uint64_t MAX_STRTAB_BYTES = 64ULL << 20;
    const uint64_t needed_dir_bytes = static_cast<uint64_t>(hdr.tensor_count) * sizeof(MgtmTensorDescRaw);
    if (hdr.tensor_count == 0 || hdr.tensor_count > MAX_TENSORS ||
        hdr.file_size > actual_fsize ||
        hdr.meta_size > MAX_META_BYTES ||
        hdr.strtab_size > MAX_STRTAB_BYTES ||
        hdr.dir_size < needed_dir_bytes ||
        !mgtm_range_in_file(hdr.meta_offset, hdr.meta_size, actual_fsize) ||
        !mgtm_range_in_file(hdr.dir_offset, hdr.dir_size, actual_fsize) ||
        !mgtm_range_in_file(hdr.strtab_offset, hdr.strtab_size, actual_fsize) ||
        !mgtm_range_in_file(hdr.vram_offset, hdr.vram_size, actual_fsize) ||
        !mgtm_range_in_file(hdr.host_offset, hdr.host_size, actual_fsize)) {
        std::fprintf(stderr,
            "[MGTM-LOAD] Corrupt header bounds (tensors=%u, fsize=%llu, actual=%llu)\n",
            hdr.tensor_count, (unsigned long long)hdr.file_size, (unsigned long long)actual_fsize);
        std::fclose(fp); return -16;
    }

    std::vector<MgtmTensorDescRaw> descs(hdr.tensor_count);
    mgtm_fseek64(fp, (int64_t)hdr.dir_offset, SEEK_SET);
    if (std::fread(descs.data(), sizeof(MgtmTensorDescRaw), hdr.tensor_count, fp) != hdr.tensor_count) {
        std::fclose(fp); return -5;
    }

    std::vector<char> strtab(hdr.strtab_size);
    mgtm_fseek64(fp, (int64_t)hdr.strtab_offset, SEEK_SET);
    if (hdr.strtab_size > 0 && std::fread(strtab.data(), 1, hdr.strtab_size, fp) != hdr.strtab_size) {
        std::fclose(fp); return -6;
    }

    std::vector<uint8_t> meta_buf((size_t)hdr.meta_size);
    if (hdr.meta_size > 0) {
        mgtm_fseek64(fp, (int64_t)hdr.meta_offset, SEEK_SET);
        if (std::fread(meta_buf.data(), 1, (size_t)hdr.meta_size, fp) != (size_t)hdr.meta_size) {
            std::fclose(fp); return -17;
        }
    }

    // Fast header_meta_sha256 verification (<0.5ms; Issue #43). Skip only if all-zero or MAGATAMA_SKIP_SHA=1.
    {
        bool has_hdr_sha = false;
        for (int i = 0; i < 32; ++i) { if (hdr.header_sha256[i] != 0) { has_hdr_sha = true; break; } }
        const char* skip_sha = std::getenv("MAGATAMA_SKIP_SHA");
        if (has_hdr_sha && !(skip_sha && skip_sha[0] == '1')) {
            MgtmSha256 sha;
            sha.init();
            sha.update(&hdr, 112); // Header prefix [0..112)
            if (!meta_buf.empty()) sha.update(meta_buf.data(), meta_buf.size());
            sha.update(descs.data(), needed_dir_bytes);
            if (!strtab.empty()) sha.update(strtab.data(), strtab.size());
            uint8_t digest[32];
            sha.final(digest);
            if (std::memcmp(digest, hdr.header_sha256, 32) != 0) {
                std::fprintf(stderr, "[MGTM-LOAD] header_meta_sha256 mismatch (file header/directory corrupted)\n");
                std::fclose(fp); return -18;
            }
        }
        // Issue #145: Optional Stage 3 full-file SHA-256 verification (MAGATAMA_VERIFY_SHA=full or 1).
        const char* verify_sha = std::getenv("MAGATAMA_VERIFY_SHA");
        bool want_full_sha = verify_sha && (verify_sha[0] == '1' || std::strcmp(verify_sha, "full") == 0);
        bool has_file_sha = false;
        for (int i = 0; i < 32; ++i) { if (hdr.file_sha256[i] != 0) { has_file_sha = true; break; } }
        if (want_full_sha && has_file_sha) {
            MgtmSha256 fsha;
            fsha.init();
            std::vector<uint8_t> sbuf(4 * 1024 * 1024);
            mgtm_fseek64(fp, 0, SEEK_SET);
            uint64_t fpos = 0;
            while (fpos < hdr.file_size) {
                size_t want = static_cast<size_t>(std::min<uint64_t>(sbuf.size(), hdr.file_size - fpos));
                if (std::fread(sbuf.data(), 1, want, fp) != want) {
                    std::fprintf(stderr, "[MGTM-LOAD] Stage 3 SHA-256 read error at offset %llu\n", (unsigned long long)fpos);
                    std::fclose(fp); return -18;
                }
                if (fpos == 0 && want >= 176) {
                    // file_sha256 lives at [144..176) and is zeroed during Stage 3 hashing.
                    std::memset(sbuf.data() + 144, 0, 32);
                }
                fsha.update(sbuf.data(), want);
                fpos += want;
            }
            uint8_t fdigest[32];
            fsha.final(fdigest);
            if (std::memcmp(fdigest, hdr.file_sha256, 32) != 0) {
                std::fprintf(stderr, "[MGTM-LOAD] Stage 3 file_sha256 mismatch (payload corrupted)\n");
                std::fclose(fp); return -18;
            }
        }
    }

    // Validate every tensor descriptor before touching GPU/host memory (Issue #12)
    for (size_t i = 0; i < descs.size(); ++i) {
        const auto& d = descs[i];
        if (d.ndim == 0 || d.ndim > 4 ||
            !mgtm_range_in_file(d.name_offset, d.name_len, hdr.strtab_size)) {
            std::fprintf(stderr, "[MGTM-LOAD] Corrupt tensor descriptor %zu (ndim=%u, name bounds)\n", i, d.ndim);
            std::fclose(fp); return -19;
        }
        const uint64_t span = d.padded_bytes ? std::max(d.padded_bytes, d.data_bytes) : d.data_bytes;
        if (d.location == 0) {
            if (d.data_offset < hdr.vram_offset ||
                !mgtm_range_in_file(d.data_offset - hdr.vram_offset, span, hdr.vram_size)) {
                std::fprintf(stderr, "[MGTM-LOAD] Tensor %zu out of VRAM slab bounds\n", i);
                std::fclose(fp); return -19;
            }
        } else if (d.location == 1) {
            if (d.data_offset < hdr.host_offset ||
                !mgtm_range_in_file(d.data_offset - hdr.host_offset, span, hdr.host_size)) {
                std::fprintf(stderr, "[MGTM-LOAD] Tensor %zu out of HOST slab bounds\n", i);
                std::fclose(fp); return -19;
            }
        }
    }

    auto* m = new Qwen35Model();
    m->max_ctx = max_ctx;
    m->vram_slab_bytes = hdr.vram_size;
    m->host_slab_bytes = hdr.host_size;

    // Unified leak-free cleanup macro for all CUDA calls in load path (Issues #16, #42)
    auto fail_load = [&](int32_t code, const char* what, cudaError_t err) -> int32_t {
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[MGTM-LOAD] %s failed: %s\n", what, cudaGetErrorString(err));
        }
        if (fp) { std::fclose(fp); fp = nullptr; }
        magatama_model_free(m);
        return code;
    };
    #define MGTM_LOAD_CUDA(expr, code, what) do { \
        cudaError_t _e = (expr); \
        if (_e != cudaSuccess) return fail_load((code), (what), _e); \
    } while (0)

    MGTM_LOAD_CUDA(cudaSetDevice(device_id), -7, "cudaSetDevice(device_id)");
    MGTM_LOAD_CUDA(cudaStreamCreate(&m->stream), -7, "cudaStreamCreate");

    // Proactive VRAM budget guard (Issue #28): check free GDDR6 before allocating weights + state/KV
    {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const uint64_t ssm_b  = 24ULL * 32 * 128 * 128 * sizeof(float);
            const uint64_t conv_b = 24ULL * 8192 * 4 * sizeof(float);
            const uint64_t kv_b   = 8ULL * 2 * (uint64_t)max_ctx * 4 * (256 * sizeof(int8_t) + 4 * sizeof(half));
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
                    return fail_load(-15, "VRAM budget guard", cudaSuccess);
                }
            }
        }
    }

    // Allocate single contiguous VRAM slab for all GPU tensors (~2.66 GiB)
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_vram_slab, (size_t)hdr.vram_size), -8, "cudaMalloc(d_vram_slab)");

    // Double-buffered async VRAM slab load: overlaps disk fread with PCIe H2D DMA (Issue #40)
    const size_t chunk_sz = 16 * 1024 * 1024;
    uint8_t* stage[2] = {nullptr, nullptr};
    cudaEvent_t ev_stage[2] = {nullptr, nullptr};
    bool stage_inflight[2] = {false, false};
    auto cleanup_stage = [&]() {
        for (int b = 0; b < 2; ++b) {
            if (ev_stage[b]) cudaEventDestroy(ev_stage[b]);
            if (stage[b]) cudaFreeHost(stage[b]);
        }
    };
    if (cudaMallocHost(&stage[0], chunk_sz) != cudaSuccess ||
        cudaMallocHost(&stage[1], chunk_sz) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_stage[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_stage[1], cudaEventDisableTiming) != cudaSuccess) {
        cleanup_stage();
        return fail_load(-9, "staging buffer setup", cudaGetLastError());
    }
    mgtm_fseek64(fp, (int64_t)hdr.vram_offset, SEEK_SET);
    uint64_t copied = 0;
    int buf_idx = 0;
    while (copied < hdr.vram_size) {
        if (stage_inflight[buf_idx]) {
            cudaError_t e = cudaEventSynchronize(ev_stage[buf_idx]);
            if (e != cudaSuccess) { cleanup_stage(); return fail_load(-11, "cudaEventSynchronize(stage)", e); }
            stage_inflight[buf_idx] = false;
        }
        size_t to_read = (size_t)std::min<uint64_t>(chunk_sz, hdr.vram_size - copied);
        if (std::fread(stage[buf_idx], 1, to_read, fp) != to_read) {
            cudaStreamSynchronize(m->stream);
            cleanup_stage();
            return fail_load(-10, "fread(vram_slab)", cudaSuccess);
        }
        cudaError_t e = cudaMemcpyAsync(m->d_vram_slab + copied, stage[buf_idx], to_read, cudaMemcpyHostToDevice, m->stream);
        if (e != cudaSuccess) { cleanup_stage(); return fail_load(-11, "cudaMemcpyAsync(vram_slab)", e); }
        e = cudaEventRecord(ev_stage[buf_idx], m->stream);
        if (e != cudaSuccess) { cleanup_stage(); return fail_load(-11, "cudaEventRecord(stage)", e); }
        stage_inflight[buf_idx] = true;
        copied += to_read;
        buf_idx ^= 1;
    }
    cudaError_t sync_err = cudaStreamSynchronize(m->stream);
    cleanup_stage();
    if (sync_err != cudaSuccess) return fail_load(-11, "cudaStreamSynchronize(vram_slab)", sync_err);

    // Map HOST_PINNED slab (embed_tokens Q8_0 ~1.006 GiB) read-only via unified OS mmap (Issues #19, #31, #41)
    std::fclose(fp);
    fp = nullptr;
    if (hdr.host_size > 0) {
        const char* pe = std::getenv("MAGATAMA_PRELOAD_EMBED");
        const bool use_bg_preload = (!pe || pe[0] != '0');
#ifdef _WIN32
        // Issue #41: Avoid double-prefetch on Windows (use interruptible background thread OR OS PrefetchVirtualMemory, not both)
        const bool os_prefetch = !use_bg_preload && (pe && pe[0] == '2');
#else
        const bool os_prefetch = use_bg_preload;
#endif
        if (!m->host_mmap.open_slice(mgtm_path, hdr.host_offset, hdr.host_size, os_prefetch)) {
            return fail_load(-12, "host_mmap.open_slice", cudaSuccess);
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

    auto strip_model_prefix = [](const std::string& name) -> std::string {
        if (name.rfind("model.language_model.", 0) == 0) return name.substr(21);
        if (name.rfind("model.", 0) == 0) return name.substr(6);
        return name;
    };

    for (const auto& d : descs) {
        std::string name(strtab.data() + d.name_offset, d.name_len);
        std::string rel_name = strip_model_prefix(name);
        const uint8_t* ptr = (d.location == 0)
            ? (m->d_vram_slab + (d.data_offset - hdr.vram_offset))
            : (m->h_host_slab + (d.data_offset - hdr.host_offset));
        int N = (int)d.shape[0];
        int K = (d.ndim >= 2) ? (int)d.shape[1] : 1;

        if (rel_name == "embed_tokens.weight") {
            if (d.dtype != 3u) {
                std::fprintf(stderr, "[MGTM-LOAD] Unsupported embed_tokens.weight dtype=%u (expected Q8_0=3)\n", (unsigned)d.dtype);
                return fail_load(-19, "embed_tokens dtype check", cudaSuccess);
            }
            m->h_embed_q = reinterpret_cast<const int8_t*>(ptr);
            m->h_embed_s = reinterpret_cast<const uint16_t*>(ptr + (size_t)N * (size_t)K);
            if (K > 0) m->hidden = K;
        } else if (rel_name == "norm.weight") {
            if (d.dtype != 1u) {
                std::fprintf(stderr, "[MGTM-LOAD] Unsupported norm.weight dtype=%u (expected FP16=1)\n", (unsigned)d.dtype);
                return fail_load(-19, "norm dtype check", cudaSuccess);
            }
            m->d_final_norm = reinterpret_cast<const half*>(ptr);
            if (N > 0 && m->hidden == Qwen35Model::MAX_HIDDEN) m->hidden = N;
        } else if (name == "lm_head.weight") {
            m->lm_head = make_quant_linear(ptr, d.dtype, N, K);
            if (K > 0) m->hidden = K;
        } else if (rel_name.rfind("layers.", 0) == 0) {
            const char* p = rel_name.c_str() + 7;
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
            else if (sub == "mlp.gate_proj.weight") {
                L.gate_proj = make_quant_linear(ptr, d.dtype, N, K);
                if (l == 0 && N > 0) m->inter = N;
            }
            else if (sub == "mlp.up_proj.weight")             L.up_proj     = make_quant_linear(ptr, d.dtype, N, K);
            else if (sub == "mlp.down_proj.weight")           L.down_proj   = make_quant_linear(ptr, d.dtype, N, K);
        }
    }

    if (m->hidden <= 0 || m->hidden > Qwen35Model::MAX_HIDDEN || (m->hidden % 256) != 0 ||
        m->inter <= 0 || m->inter > Qwen35Model::MAX_INTER || (m->inter % 256) != 0) {
        std::fprintf(stderr, "[MGTM-LOAD] Unsupported Qwen3.5 dimensions: hidden=%d inter=%d (must be multiples of 256, <= %d/%d)\n",
                     m->hidden, m->inter, Qwen35Model::MAX_HIDDEN, Qwen35Model::MAX_INTER);
        magatama_model_free(m);
        return -13;
    }
    m->embed_q8_row_bytes = static_cast<size_t>(m->hidden) + static_cast<size_t>(m->hidden / 32) * sizeof(uint16_t);

    // Verify per-layer VRAM spans are exclusive (no non-layer or other-layer tensor overlaps)
    for (int l = 0; l < Qwen35Model::NUM_LAYERS; ++l) {
        if (m->layer_vram_begin[l] < m->layer_vram_end[l]) {
            m->layer_vram_exclusive[l] = true;
        }
    }
    for (const auto& d : descs) {
        if (d.location != 0) continue;
        std::string name(strtab.data() + d.name_offset, d.name_len);
        std::string rel_name = strip_model_prefix(name);
        int owner_l = -1;
        if (rel_name.rfind("layers.", 0) == 0) {
            const char* p = rel_name.c_str() + 7;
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

    // Allocate runtime states (24 DeltaNet layers + 8 FullAttn Q8_64 KV caches)
    size_t ssm_elems = 24ULL * 32 * 128 * 128;
    size_t conv_elems = 24ULL * 8192 * 4;
    size_t kv_elems = 8ULL * 2 * (size_t)max_ctx * 4 * 256;
    size_t kv_bytes = kv_elems * sizeof(int8_t);
    size_t kv_scale_elems = 8ULL * 2 * (size_t)max_ctx * 4 * 4;
    size_t kv_scale_bytes = kv_scale_elems * sizeof(half);
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_ssm_slab, ssm_elems * sizeof(half)), -14, "cudaMalloc(d_ssm_slab)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_conv_slab, conv_elems * sizeof(float)), -14, "cudaMalloc(d_conv_slab)");
    // Auto-enable Page-Selective Tiered KV (256k lossless Host-Pinned Q8_64 + VRAM Min/Max + Top-K)
    // when max_ctx > 32768 or when dense VRAM KV allocation does not fit.
    bool use_tiered = (max_ctx > 32768);
    if (!use_tiered) {
        cudaError_t kv_err = cudaMalloc(&m->d_kv_slab, kv_bytes);
        if (kv_err == cudaSuccess) {
            kv_err = cudaMalloc(&m->d_kv_scale_slab, kv_scale_bytes);
        }
        if (kv_err != cudaSuccess) {
            if (m->d_kv_slab) { cudaFree(m->d_kv_slab); m->d_kv_slab = nullptr; }
            if (m->d_kv_scale_slab) { cudaFree(m->d_kv_scale_slab); m->d_kv_scale_slab = nullptr; }
            cudaGetLastError();
            if (max_ctx >= 4096) {
                std::fprintf(stderr, "[TKV-256K] Dense KV (%.1f MiB) did not fit; falling back to Page-Selective Tiered KV.\n",
                             (double)(kv_bytes + kv_scale_bytes) / 1048576.0);
                use_tiered = true;
            } else {
                size_t free_b = 0, total_b = 0;
                cudaMemGetInfo(&free_b, &total_b);
                std::fprintf(stderr,
                    "[MGTM-LOAD] cudaMalloc(d_kv_slab) failed (%s): Q8_64 KV for max_ctx=%d requires %.1f MiB (16.5 KiB/tok), free VRAM=%.1f MiB / %.1f MiB.\n",
                    cudaGetErrorString(kv_err), max_ctx,
                    (double)(kv_bytes + kv_scale_bytes) / 1048576.0,
                    (double)free_b / 1048576.0,
                    (double)total_b / 1048576.0);
                magatama_model_free(m);
                return -14;
            }
        }
    }
    if (use_tiered) {
        if (!tkv_alloc_vram(m, max_ctx)) {
            magatama_model_free(m);
            return -14;
        }
        m->kv_slab_bytes = 0;
        m->kv_scale_slab_bytes = 0;
        m->vram_state_kv_bytes = ssm_elems * sizeof(half) + conv_elems * sizeof(float) + m->tkv_vram_bytes;
    } else {
        m->kv_slab_bytes = kv_bytes;
        m->kv_scale_slab_bytes = kv_scale_bytes;
        m->vram_state_kv_bytes = ssm_elems * sizeof(half) + conv_elems * sizeof(float) + m->kv_slab_bytes + m->kv_scale_slab_bytes;
    }

    int lin_idx = 0, full_idx = 0;
    size_t kv_per_layer = (size_t)max_ctx * 4 * 256;
    size_t kv_scale_per_layer = (size_t)max_ctx * 4 * 4;
    for (int l = 0; l < Qwen35Model::NUM_LAYERS; ++l) {
        if (m->layers[l].is_full_attn) {
            if (!m->tiered_kv_active) {
                m->layers[l].k_cache = m->d_kv_slab + (size_t)(full_idx * 2) * kv_per_layer;
                m->layers[l].v_cache = m->d_kv_slab + (size_t)(full_idx * 2 + 1) * kv_per_layer;
                m->layers[l].k_scale = m->d_kv_scale_slab + (size_t)(full_idx * 2) * kv_scale_per_layer;
                m->layers[l].v_scale = m->d_kv_scale_slab + (size_t)(full_idx * 2 + 1) * kv_scale_per_layer;
            }
            full_idx++;
        } else {
            m->layers[l].ssm_state  = m->d_ssm_slab  + (size_t)lin_idx * 32 * 128 * 128;
            m->layers[l].conv_state = m->d_conv_slab + (size_t)lin_idx * 8192 * 4;
            lin_idx++;
        }
    }

    // Initialize tap_layer_to_slot to -1
    for (int l = 0; l < Qwen35Model::NUM_LAYERS; ++l) m->tap_layer_to_slot[l] = -1;

    // Allocate scratch buffers (activation buffers sized for MAX_PREFILL_BATCH=64; verify/argmax/logits sized for MAX_BATCH=16, LM_CHUNK=4)
    constexpr size_t MB  = Qwen35Model::MAX_BATCH;
    constexpr size_t MPB = Qwen35Model::MAX_PREFILL_BATCH;
    constexpr size_t LC  = Qwen35Model::LM_CHUNK;
    const size_t x_q8_k = static_cast<size_t>((m->inter > 4096) ? m->inter : 4096);
    MGTM_LOAD_CUDA(cudaMallocHost(&m->h_embed_pinned, MB * (size_t)m->hidden * sizeof(float)), -20, "cudaMallocHost(h_embed_pinned)");
    {
        const size_t step_slab_bytes = sizeof(Qwen35Model::DeviceStepParams) + MPB * m->embed_q8_row_bytes;
        MGTM_LOAD_CUDA(cudaMallocHost(&m->h_step_slab, step_slab_bytes), -20, "cudaMallocHost(h_step_slab)");
        MGTM_LOAD_CUDA(cudaMalloc(&m->d_step_slab, step_slab_bytes), -20, "cudaMalloc(d_step_slab)");
        std::memset(m->h_step_slab, 0, sizeof(Qwen35Model::DeviceStepParams));
        m->h_step_params     = reinterpret_cast<Qwen35Model::DeviceStepParams*>(m->h_step_slab);
        m->d_step_params     = reinterpret_cast<Qwen35Model::DeviceStepParams*>(m->d_step_slab);
        m->h_step_params->eos_token = -1;
        m->h_pos_pinned      = &m->h_step_params->pos;
        m->d_pos             = &m->d_step_params->pos;
        m->h_sample_step_pin = &m->h_step_params->sample_step;
        m->d_sample_step     = &m->d_step_params->sample_step;
        m->h_dn_ptrs_pin     = m->h_step_params->dn_ptrs;
        m->d_dn_ptrs         = m->d_step_params->dn_ptrs;
        m->h_embed_q8_pinned = m->h_step_slab + sizeof(Qwen35Model::DeviceStepParams);
        m->d_embed_q8        = m->d_step_slab + sizeof(Qwen35Model::DeviceStepParams);
        MGTM_LOAD_CUDA(cudaMemsetAsync(m->d_step_slab, 0, sizeof(Qwen35Model::DeviceStepParams), m->stream), -20, "cudaMemsetAsync(d_step_slab)");
    }
    MGTM_LOAD_CUDA(cudaMallocHost(&m->h_verify_pkt_pin, sizeof(MgtmVerifyPacket)), -20, "cudaMallocHost(h_verify_pkt_pin)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_verify_pkt, sizeof(MgtmVerifyPacket)), -20, "cudaMalloc(d_verify_pkt)");
    MGTM_LOAD_CUDA(cudaMallocHost(&m->h_tok_pinned, MB * sizeof(int32_t)), -20, "cudaMallocHost(h_tok_pinned)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_x, MPB * (size_t)m->hidden * sizeof(float)), -20, "cudaMalloc(d_x)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_norm, MPB * (size_t)m->hidden * sizeof(float)), -20, "cudaMalloc(d_norm)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_qkv, MPB * 8192 * sizeof(float)), -20, "cudaMalloc(d_qkv)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_z, MPB * 4096 * sizeof(float)), -20, "cudaMalloc(d_z)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_k, MPB * 1024 * sizeof(float)), -20, "cudaMalloc(d_k)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_v, MPB * 1024 * sizeof(float)), -20, "cudaMalloc(d_v)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_a, MPB * 32 * sizeof(float)), -20, "cudaMalloc(d_a)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_b, MPB * 32 * sizeof(float)), -20, "cudaMalloc(d_b)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_attn_out, MB * 4096 * sizeof(float)), -20, "cudaMalloc(d_attn_out)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_proj, MPB * 4096 * sizeof(float)), -20, "cudaMalloc(d_proj)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_mlp_gate, MPB * (size_t)m->inter * sizeof(float)), -20, "cudaMalloc(d_mlp_gate)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_mlp_up, MPB * (size_t)m->inter * sizeof(float)), -20, "cudaMalloc(d_mlp_up)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_logits, LC * Qwen35Model::VOCAB * sizeof(float)), -20, "cudaMalloc(d_logits)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_x_q8, MPB * (x_q8_k / 16) * sizeof(int4)), -20, "cudaMalloc(d_x_q8)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_x_s, MPB * (x_q8_k / 64) * sizeof(float)), -20, "cudaMalloc(d_x_s)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_arg_v, MB * magatama::ARGMAX_MAX_BLKS * sizeof(float)), -20, "cudaMalloc(d_arg_v)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_arg_i, MB * magatama::ARGMAX_MAX_BLKS * sizeof(int32_t)), -20, "cudaMalloc(d_arg_i)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_arg_v2, MB * magatama::ARGMAX_MAX_BLKS * sizeof(float)), -20, "cudaMalloc(d_arg_v2)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_next_tok, MB * sizeof(int32_t)), -20, "cudaMalloc(d_next_tok)");
    // Issue #53 + #177: FlashDecoding Split-KV scratch sized for max(M=1 x 16 splits, M<=16 x 4 splits, M<=64 x 2 splits) = 128 x 16 heads (2.0 MiB)
    constexpr size_t FA_PART_SLOTS = (size_t)Qwen35Model::Q_HEADS * ((MPB * 2 > MB * 4) ? (MPB * 2) : (MB * 4));
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_fa_part_o, FA_PART_SLOTS * Qwen35Model::HEAD_DIM * sizeof(float)), -20, "cudaMalloc(d_fa_part_o)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_fa_part_ml, FA_PART_SLOTS * 2 * sizeof(float)), -20, "cudaMalloc(d_fa_part_ml)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_sample_v, (size_t)Qwen35Model::SAMPLE_TOPK_BLOCKS * Qwen35Model::SAMPLE_TOPK_CAP * sizeof(float)), -20, "cudaMalloc(d_sample_v)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_sample_i, (size_t)Qwen35Model::SAMPLE_TOPK_BLOCKS * Qwen35Model::SAMPLE_TOPK_CAP * sizeof(int32_t)), -20, "cudaMalloc(d_sample_i)");
    MGTM_LOAD_CUDA(cudaEventCreate(&m->ev0), -21, "cudaEventCreate(ev0)");
    MGTM_LOAD_CUDA(cudaEventCreate(&m->ev1), -21, "cudaEventCreate(ev1)");
    MGTM_LOAD_CUDA(cudaStreamCreateWithFlags(&m->copy_stream, cudaStreamNonBlocking), -21, "cudaStreamCreate(copy_stream)");
    MGTM_LOAD_CUDA(cudaStreamCreateWithFlags(&m->snap_stream, cudaStreamNonBlocking), -21, "cudaStreamCreate(snap_stream)");
    MGTM_LOAD_CUDA(cudaEventCreateWithFlags(&m->ev_snapshot_start, cudaEventDisableTiming), -21, "cudaEventCreate(ev_snapshot_start)");
    MGTM_LOAD_CUDA(cudaEventCreateWithFlags(&m->ev_snapshot_done, cudaEventDisableTiming), -21, "cudaEventCreate(ev_snapshot_done)");
    MGTM_LOAD_CUDA(cudaEventCreateWithFlags(&m->ev_replay_n_done, cudaEventDisableTiming), -21, "cudaEventCreate(ev_replay_n_done)");
    MGTM_LOAD_CUDA(cudaMalloc(&m->d_replay_n, sizeof(int32_t)), -20, "cudaMalloc(d_replay_n)");
    MGTM_LOAD_CUDA(cudaMallocHost(&m->h_replay_n_pin, sizeof(int32_t)), -20, "cudaMallocHost(h_replay_n_pin)");
    for (int s = 0; s < Qwen35Model::MAX_SWAP_LAYERS; ++s) {
        MGTM_LOAD_CUDA(cudaEventCreateWithFlags(&m->ev_target_layer_done[s], cudaEventDisableTiming), -21, "cudaEventCreate(ev_target_layer_done)");
        MGTM_LOAD_CUDA(cudaEventCreateWithFlags(&m->ev_dflash_layer_ready[s], cudaEventDisableTiming), -21, "cudaEventCreate(ev_dflash_layer_ready)");
        MGTM_LOAD_CUDA(cudaEventCreateWithFlags(&m->ev_dflash_layer_done[s], cudaEventDisableTiming), -21, "cudaEventCreate(ev_dflash_layer_done)");
        MGTM_LOAD_CUDA(cudaEventCreateWithFlags(&m->ev_target_layer_ready[s], cudaEventDisableTiming), -21, "cudaEventCreate(ev_target_layer_ready)");
    }
    #undef MGTM_LOAD_CUDA

    magatama_model_reset(m);

    if (out_info) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        out_info->num_layers = Qwen35Model::NUM_LAYERS;
        out_info->hidden_size = m->hidden;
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

MGTM_API int32_t magatama_model_load(
    const char* mgtm_path,
    int32_t max_ctx,
    void** out_handle,
    MgtmModelInfo* out_info
) {
    int32_t dev_id = 0;
    const char* env_dev = std::getenv("MAGATAMA_DEVICE");
    if (env_dev && env_dev[0] != '\0') {
        char* endp = nullptr;
        long v = std::strtol(env_dev, &endp, 10);
        if (!endp || *endp != '\0' || v < 0 || v > INT32_MAX) {
            std::fprintf(stderr, "[MGTM-LOAD] Invalid MAGATAMA_DEVICE='%s'\n", env_dev);
            return -7;
        }
        dev_id = (int32_t)v;
    }
    return magatama_model_load_on_device(dev_id, mgtm_path, max_ctx, out_handle, out_info);
}

static inline void sync_dn_ptrs_async(magatama::Qwen35Model* m, int in_bank, int out_bank) {
    if (!m->dn_pingpong_active) {
        in_bank = 0;
        out_bank = 0;
    }
    m->h_dn_ptrs_pin[0] = reinterpret_cast<float*>((in_bank  == 0) ? m->d_ssm_slab  : m->d_ssm_backup);
    m->h_dn_ptrs_pin[1] = reinterpret_cast<float*>((out_bank == 0) ? m->d_ssm_slab  : m->d_ssm_backup);
    m->h_dn_ptrs_pin[2] = (in_bank  == 0) ? m->d_conv_slab : m->d_conv_backup;
    m->h_dn_ptrs_pin[3] = (out_bank == 0) ? m->d_conv_slab : m->d_conv_backup;
    cudaMemcpyAsync(m->d_dn_ptrs, m->h_dn_ptrs_pin, 4 * sizeof(float*), cudaMemcpyHostToDevice, m->stream);
}

MGTM_API int32_t magatama_model_reset(void* handle) {
    using namespace magatama;
    if (!handle) return -1;
    auto* m = static_cast<Qwen35Model*>(handle);
    const size_t ssm_bytes = 24ULL * 32 * 128 * 128 * sizeof(half);
    const size_t conv_bytes = 24ULL * 8192 * 4 * sizeof(float);
    cudaError_t ce = cudaSuccess;
    auto check_ce = [&](cudaError_t e) { if (e != cudaSuccess && ce == cudaSuccess) ce = e; };
    check_ce(cudaMemsetAsync(m->d_ssm_slab, 0, ssm_bytes, m->stream));
    check_ce(cudaMemsetAsync(m->d_conv_slab, 0, conv_bytes, m->stream));
    if (m->d_kv_slab && m->kv_slab_bytes > 0) {
        // Issue #58: Clear Full Attention KV cache so resuming at non-zero pos never reads stale KV
        check_ce(cudaMemsetAsync(m->d_kv_slab, 0, m->kv_slab_bytes, m->stream));
    }
    if (m->d_kv_scale_slab && m->kv_scale_slab_bytes > 0) {
        check_ce(cudaMemsetAsync(m->d_kv_scale_slab, 0, m->kv_scale_slab_bytes, m->stream));
    }
    if (m->tiered_kv_active) {
        tkv_reset(m, m->stream);
    }
    // Issue #162: backup ping-pong banks are never read before a snapshot writes them,
    // and subsequent work on m->stream is stream-ordered after cudaMemsetAsync (no host stall needed).
    m->dn_active_bank = 0;
    m->dn_snapshot_bank = 0;
    m->dn_spec_armed = false;
    m->dn_has_shadow = false;
    m->sample_step = 0;
    sync_dn_ptrs_async(m, 0, 0);
    check_ce(cudaGetLastError());
    if (ce != cudaSuccess) {
        std::fprintf(stderr, "[MGTM-RESET] CUDA error: %s\n", cudaGetErrorString(ce));
        cudaGetLastError();
        return -4;
    }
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
        // Issue #152: seed has no effect in greedy mode (temperature == 0); keep fixed so CUDA Graphs are never invalidated
        next.seed  = (next.temperature > 0.0f && params->seed != 0) ? params->seed : 0x9E3779B97F4A7C15ULL;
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
        (next.temperature > 0.0f && next.seed != m->sampling.seed);
    m->sampling = next;
    m->sample_step = 0;
    if (changed) {
        // Invalidate logits CUDA Graphs so the next call captures greedy vs sampling cleanly
        cudaError_t ce = cudaSuccess;
        if (m->graph_logits_exec) {
            ce = cudaGraphExecDestroy(m->graph_logits_exec);
            m->graph_logits_exec = nullptr;
        }
        swap_destroy_batch_graphs(m);
        // Issue #131: clear capture failure flags so newly valid modes can recapture CUDA Graphs
        m->graph_logits_failed = false;
        std::memset(m->batch_graph_failed, 0, sizeof(m->batch_graph_failed));
        m->batch_swap_graph_failed = false;
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "[MGTM-SAMPLING] CUDA error destroying graph: %s\n", cudaGetErrorString(ce));
            cudaGetLastError();
            return -4;
        }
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
    if (m->ev_replay_n_done) cudaEventDestroy(m->ev_replay_n_done);
    if (m->d_replay_n) cudaFree(m->d_replay_n);
    if (m->h_replay_n_pin) cudaFreeHost(m->h_replay_n_pin);
    if (m->d_dn_branch_ssm) cudaFree(m->d_dn_branch_ssm);
    if (m->d_dn_branch_conv) cudaFree(m->d_dn_branch_conv);
    if (m->d_tree_depth) cudaFree(m->d_tree_depth);
    if (m->d_tree_ancestor_mask) cudaFree(m->d_tree_ancestor_mask);
    if (m->d_tree_branch_load) cudaFree(m->d_tree_branch_load);
    if (m->d_tree_branch_save) cudaFree(m->d_tree_branch_save);
    if (m->d_tree_accepted_nodes) cudaFree(m->d_tree_accepted_nodes);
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
    if (m->d_kv_scale_slab) cudaFree(m->d_kv_scale_slab);
    tkv_free(m);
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
    if (m->h_step_slab) cudaFreeHost(m->h_step_slab);
    if (m->d_step_slab) cudaFree(m->d_step_slab);
    if (m->h_verify_pkt_pin) cudaFreeHost(m->h_verify_pkt_pin);
    if (m->d_verify_pkt) cudaFree(m->d_verify_pkt);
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
    if (m->d_arg_v) cudaFree(m->d_arg_v);
    if (m->d_arg_i) cudaFree(m->d_arg_i);
    if (m->d_arg_v2) cudaFree(m->d_arg_v2);
    if (m->d_next_tok) cudaFree(m->d_next_tok);
    if (m->d_fa_part_o) cudaFree(m->d_fa_part_o);
    if (m->d_fa_part_ml) cudaFree(m->d_fa_part_ml);
    if (m->d_sample_v) cudaFree(m->d_sample_v);
    if (m->d_sample_i) cudaFree(m->d_sample_i);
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
        rmsnorm_gemma_quant_q8_kernel<64><<<1, 1024, 0, m->stream>>>(
            m->d_x, add_src, w, y_fp32, reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s,
            m->hidden, Qwen35Model::RMS_EPS
        );
    } else {
        rmsnorm_gemma_quant_q8_kernel<128><<<1, 1024, 0, m->stream>>>(
            m->d_x, add_src, w, y_fp32, reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s,
            m->hidden, Qwen35Model::RMS_EPS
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
                const int gumbel_blks = get_argmax_num_blks();
                sample_gumbel_stage1_kernel<<<gumbel_blks, 256, 0, m->stream>>>(
                    row_logits, Qwen35Model::VOCAB, inv_temp,
                    m->sampling.seed, m->d_sample_step, row_off,
                    m->d_arg_v, m->d_arg_i
                );
                argmax_stage2_kernel<<<1, 32, 0, m->stream>>>(
                    m->d_arg_v, m->d_arg_i, gumbel_blks, out_tok + off + r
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
    // Issue #111: Embed Q8_0 dequantization inside the captured M=1 CUDA Graph
    dequant_embed_q8_kernel<<<dim3(m->hidden / 256, 1), 256, 0, m->stream>>>(
        m->d_embed_q8, m->d_x, m->hidden, m->embed_q8_row_bytes
    );
    int lin_idx = 0;
    for (int l = 0; l < Qwen35Model::NUM_LAYERS; ++l) {
        const auto& L = m->layers[l];
        const float* prev_proj = (l == 0) ? nullptr : m->d_proj;

        if (!L.is_full_attn) {
            int g_qkv = (L.in_proj_qkv.dtype == 10) ? 64 : 128;
            launch_rmsnorm_quant(m, prev_proj, L.input_layernorm, m->d_norm, g_qkv);
            launch_linear_prequant(m, L.in_proj_qkv, m->d_qkv);
            if (L.in_proj_z.dtype != L.in_proj_qkv.dtype) {
                quantize_x(m, m->d_norm, m->hidden, (L.in_proj_z.dtype == 10) ? 64 : 128);
            }
            launch_linear_prequant(m, L.in_proj_z, m->d_z);
            fp16_matvec_ab_kernel<<<32, 32, 0, m->stream>>>(
                L.in_proj_a, L.in_proj_b, m->d_norm, m->d_a, m->d_b, 32, m->hidden
            );

            deltanet_conv_silu_kernel<<<8192 / 256, 256, 0, m->stream>>>(
                m->d_qkv, L.conv1d_w, m->d_dn_ptrs, lin_idx, 8192
            );
            int g_out = (L.out_proj.dtype == 10) ? 64 : 128;
            deltanet_recurrence_tile_kernel<<<dim3(32, 4), 128, 0, m->stream>>>(
                m->d_qkv, m->d_a, m->d_b, L.A_log, L.dt_bias, m->d_dn_ptrs, lin_idx, m->d_proj
            );
            deltanet_gated_norm_quant_kernel<<<32, 128, 0, m->stream>>>(
                m->d_proj, m->d_z, L.lin_norm, reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s, g_out
            );
            launch_linear_prequant(m, L.out_proj, m->d_proj);
            lin_idx++;
        } else {
            // Issue #80: re-quantize activation when mixed-dtype full-attn projections have different group sizes
            int g_q = (L.q_proj.dtype == 10) ? 64 : 128;
            int g_k = (L.k_proj.dtype == 10) ? 64 : 128;
            int g_v = (L.v_proj.dtype == 10) ? 64 : 128;
            bool kv_diff = (g_k != g_q) || (g_v != g_q);
            launch_rmsnorm_quant(m, prev_proj, L.input_layernorm, kv_diff ? m->d_norm : nullptr, g_q);
            launch_linear_prequant(m, L.q_proj, m->d_qkv);
            if (g_k != g_q) {
                quantize_x(m, m->d_norm, m->hidden, g_k);
            }
            launch_linear_prequant(m, L.k_proj, m->d_k);
            if (g_v != g_k) {
                quantize_x(m, m->d_norm, m->hidden, g_v);
            }
            launch_linear_prequant(m, L.v_proj, m->d_v);

            int g_o = (L.o_proj.dtype == 10) ? 64 : 128;
            if (m->tiered_kv_active) {
                const int fa_idx = l / 4;
                tkv_qknorm_rope_cache_batch_kernel<<<dim3(20, 1), 256, 0, m->stream>>>(
                    m->d_qkv, m->d_k, m->d_v, L.q_norm, L.k_norm, m->d_tkv_state, fa_idx, m->d_pos
                );
                tkv_update_page_mm_kernel<<<dim3(4, 1), 256, 0, m->stream>>>(
                    m->d_tkv_state, fa_idx, m->d_pos, 1
                );
                tkv_score_pages_kernel<<<(m->tkv_max_pages + 3) / 4, 128, 0, m->stream>>>(
                    m->d_qkv, m->d_tkv_state, fa_idx, m->d_pos, 1
                );
                tkv_select_topk_and_cache_kernel<<<1, 1, 0, m->stream>>>(
                    m->d_tkv_state, fa_idx, m->d_pos, 1
                );
                tkv_gather_misses_kernel<<<TKV_TOP_K, 256, 0, m->stream>>>(
                    m->d_tkv_state, fa_idx
                );
                tkv_attn_decode_splitk_kernel<<<dim3(16, Qwen35Model::FA_SPLIT_K), 32, 0, m->stream>>>(
                    m->d_qkv, m->d_tkv_state, fa_idx, m->d_fa_part_o, m->d_fa_part_ml, m->d_pos
                );
                full_attn_decode_combine_kernel<<<16, 32, 0, m->stream>>>(
                    m->d_qkv, m->d_fa_part_o, m->d_fa_part_ml, Qwen35Model::FA_SPLIT_K,
                    reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s, g_o
                );
            } else {
                full_attn_qknorm_rope_cache_kernel<<<20, 256, 0, m->stream>>>(
                    m->d_qkv, m->d_k, m->d_v, L.q_norm, L.k_norm, L.k_cache, L.v_cache, L.k_scale, L.v_scale, m->d_pos
                );
                if (m->max_ctx >= 512 && m->d_fa_part_o && m->d_fa_part_ml) {
                    // Issues #53, #154: FlashDecoding Split-KV (256 blocks across all SMs for 512..256K; degenerates to split0 for seq_len < 256)
                    full_attn_decode_splitk_kernel<<<dim3(16, Qwen35Model::FA_SPLIT_K), 32, 0, m->stream>>>(
                        m->d_qkv, L.k_cache, L.v_cache, L.k_scale, L.v_scale, m->d_fa_part_o, m->d_fa_part_ml, m->d_pos
                    );
                    full_attn_decode_combine_kernel<<<16, 32, 0, m->stream>>>(
                        m->d_qkv, m->d_fa_part_o, m->d_fa_part_ml, Qwen35Model::FA_SPLIT_K,
                        reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s, g_o
                    );
                } else {
                    full_attn_decode_kernel<<<16, 32, 0, m->stream>>>(
                        m->d_qkv, L.k_cache, L.v_cache, L.k_scale, L.v_scale,
                        reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s, g_o, m->d_pos
                    );
                }
            }
            launch_linear_prequant(m, L.o_proj, m->d_proj);
        }

        // Fused residual_add + post_attn_layernorm + Q8 quant -> MLP (SwiGLU) (Issue #80: mixed-dtype guard)
        int g_mlp = (L.gate_proj.dtype == 10) ? 64 : 128;
        int g_up  = (L.up_proj.dtype == 10) ? 64 : 128;
        launch_rmsnorm_quant(m, m->d_proj, L.post_attn_layernorm, (g_up != g_mlp) ? m->d_norm : nullptr, g_mlp);
        launch_linear_prequant(m, L.gate_proj, m->d_mlp_gate);
        if (g_up != g_mlp) {
            quantize_x(m, m->d_norm, m->hidden, g_up);
        }
        launch_linear_prequant(m, L.up_proj, m->d_mlp_up);

        int g_dn = (L.down_proj.dtype == 10) ? 64 : 128;
        swiglu_quant_q8_kernel<<<m->inter / g_dn, g_dn, 0, m->stream>>>(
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
    if (m->tiered_kv_active && !tkv_ensure_segments(m, pos + 1)) return -14;

    const bool want_logits = (compute_logits != 0);
    cudaGraphExec_t& exec_ref = want_logits ? m->graph_logits_exec : m->graph_nologits_exec;
    bool& failed_ref = want_logits ? m->graph_logits_failed : m->graph_nologits_failed;

    // Lazy-capture CUDA Graph on first use (eliminates ~300 WDDM launches/tok).
    // Issues #16, #37: If capture or instantiation fails, record once and fall back cleanly instead of retrying every token.
    if (!exec_ref && !failed_ref) {
        cudaGraph_t graph = nullptr;
        cudaError_t ce = cudaStreamBeginCapture(m->stream, cudaStreamCaptureModeThreadLocal);
        if (ce == cudaSuccess) {
            record_forward_kernels(m, want_logits);
            ce = cudaStreamEndCapture(m->stream, &graph);
            if (ce == cudaSuccess && graph) {
                ce = cudaGraphInstantiate(&exec_ref, graph, nullptr, nullptr, 0);
                cudaGraphDestroy(graph);
            }
        }
        if (ce != cudaSuccess || !exec_ref) {
            failed_ref = true;
            std::fprintf(stderr,
                "[MGTM-GRAPH] CUDA Graph capture/instantiate failed (logits=%d): %s — falling back to direct launches\n",
                want_logits ? 1 : 0, cudaGetErrorString(ce));
            cudaGetLastError(); // clear sticky error from failed capture
        }
    }

    // 1. Coalesce pos, sample_step, dn_ptrs, and Q8_0 embedding into 1 H2D DMA (Issue #111)
    swap_ensure_target_all(m);

    int in_bank = m->dn_active_bank;
    int out_bank = m->dn_active_bank;
    if (m->dn_pingpong_active && m->dn_spec_armed) {
        in_bank = m->dn_snapshot_bank;
        out_bank = 1 - in_bank;
    }

    if (want_logits && m->sampling.temperature > 0.0f) {
        *(m->h_sample_step_pin) = m->sample_step++;
    }
    cudaEventRecord(m->ev0, m->stream);
    upload_step_params_and_embed_async(m, &token_id, 1, pos, in_bank, out_bank, -1, m->stream);

    if (exec_ref) {
        cudaGraphLaunch(exec_ref, m->stream);
    } else {
        record_forward_kernels(m, want_logits);
    }
    // Issue #15: Check kernel launch / graph launch errors
    cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        std::fprintf(stderr, "[MGTM-STEP] CUDA launch error: %s\n", cudaGetErrorString(launch_err));
        return -10;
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
    cudaError_t sync_err = cudaEventSynchronize(m->ev1);
    if (sync_err != cudaSuccess) {
        std::fprintf(stderr, "[MGTM-STEP] CUDA sync error: %s\n", cudaGetErrorString(sync_err));
        return -11;
    }
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, m->ev0, m->ev1);

    if (out_step_ms) *out_step_ms = ms;
    if (out_next_token) *out_next_token = want_logits ? *(m->h_tok_pinned) : -1;
    return 0;
}

static int32_t ensure_dn_backup_allocated(magatama::Qwen35Model* m) {
    using namespace magatama;
    if (!m) return -1;
    const size_t ssm_bytes = 24ULL * 32 * 128 * 128 * sizeof(half);
    const size_t conv_bytes = 24ULL * 8192 * 4 * sizeof(float);

    if (!m->d_ssm_backup) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const char* pp_env = std::getenv("MAGATAMA_DN_PINGPONG");
        const bool force_off = (pp_env && pp_env[0] == '0');
        const bool force_on  = (pp_env && pp_env[0] == '1');
        // Issue #70: Enable 0ms VRAM Ping-Pong on 4GB GPUs (GTX 1650) when >= 32 MiB VRAM headroom remains
        const bool keep_in_vram = !force_off && (force_on || (free_b >= ssm_bytes + conv_bytes + (32ULL << 20)));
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
        const bool keep_in_vram = (free_b >= qkv_save_bytes + ab_save_bytes + (16ULL << 20));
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
    // Issue #70: With VRAM Ping-Pong active, m=0 is checkpointed directly into dn_snapshot_bank
    // during batch verify, so partial replay starts at t=1 (skipping m=0).
    const size_t t_skip = m->dn_pingpong_active ? 1ULL : 0ULL;
    int lin_idx = 0;
    for (int l = 0; l < Qwen35Model::NUM_LAYERS; ++l) {
        const auto& L = m->layers[l];
        if (L.is_full_attn) continue;
        const float* raw_qkv = m->d_dn_qkv_save + ((size_t)lin_idx * Qwen35Model::MAX_BATCH + t_skip) * 8192;
        const float* a_save  = m->d_dn_ab_save  + ((size_t)(lin_idx * 2)     * Qwen35Model::MAX_BATCH + t_skip) * 32;
        const float* b_save  = m->d_dn_ab_save  + ((size_t)(lin_idx * 2 + 1) * Qwen35Model::MAX_BATCH + t_skip) * 32;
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
    if (!m || m->rollback_graph_exec || m->rollback_graph_failed || !m->d_dn_qkv_save || !m->d_dn_ab_save) return;
    cudaGraph_t graph = nullptr;
    cudaError_t ce = cudaStreamBeginCapture(m->stream, cudaStreamCaptureModeThreadLocal);
    if (ce == cudaSuccess) {
        emit_deltanet_replay_body(m);
        ce = cudaStreamEndCapture(m->stream, &graph);
        if (ce == cudaSuccess && graph) {
            ce = cudaGraphInstantiate(&m->rollback_graph_exec, graph, nullptr, nullptr, 0);
            cudaGraphDestroy(graph);
        }
    }
    if (ce != cudaSuccess || !m->rollback_graph_exec) {
        m->rollback_graph_failed = true;
        std::fprintf(stderr, "[MGTM-GRAPH] Rollback graph capture failed: %s — falling back to direct replay\n", cudaGetErrorString(ce));
        cudaGetLastError();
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
    const size_t ssm_bytes = 24ULL * 32 * 128 * 128 * sizeof(half);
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
    const size_t ssm_bytes = 24ULL * 32 * 128 * 128 * sizeof(half);
    const size_t conv_bytes = 24ULL * 8192 * 4 * sizeof(float);
    auto kind = m->backup_on_host ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice;
    cudaMemcpyAsync(m->d_ssm_slab, m->d_ssm_backup, ssm_bytes, kind, m->stream);
    cudaMemcpyAsync(m->d_conv_slab, m->d_conv_backup, conv_bytes, kind, m->stream);
    return 0;
}

MGTM_API size_t magatama_model_prefix_state_bytes(void* handle, int32_t prefix_len) {
    using namespace magatama;
    if (!handle) return 0;
    auto* m = static_cast<Qwen35Model*>(handle);
    if (m->tiered_kv_active) return 0; // Skip duplicate host-RAM prefix cache in 256k tiered mode
    if (prefix_len < 0 || prefix_len > m->max_ctx) return 0;
    return 28311552ULL + 16896ULL * static_cast<size_t>(prefix_len);
}

MGTM_API int32_t magatama_model_export_prefix_state(
    void* handle,
    int32_t prefix_len,
    void* host_dst,
    size_t dst_bytes
) {
    using namespace magatama;
    if (!handle || !host_dst) return -1;
    auto* m = static_cast<Qwen35Model*>(handle);
    if (prefix_len < 0 || prefix_len > m->max_ctx) return -2;
    const size_t req = magatama_model_prefix_state_bytes(handle, prefix_len);
    if (req == 0 || dst_bytes < req) return -3;
    if (!m->d_ssm_slab || !m->d_conv_slab || !m->d_kv_slab || !m->d_kv_scale_slab) return -4;

    const int bank = (m->dn_pingpong_active && m->dn_active_bank != 0 && m->d_ssm_backup && m->d_conv_backup) ? 1 : 0;
    const half*  ssm_src  = (bank == 0) ? m->d_ssm_slab  : m->d_ssm_backup;
    const float* conv_src = (bank == 0) ? m->d_conv_slab : m->d_conv_backup;
    constexpr size_t ssm_bytes  = 24ULL * 32 * 128 * 128 * sizeof(half); // 25,165,824 B (24 MiB)
    constexpr size_t conv_bytes = 24ULL * 8192 * 4 * sizeof(float);      //  3,145,728 B ( 3 MiB)

    uint8_t* dst = static_cast<uint8_t*>(host_dst);
    cudaError_t ce = cudaMemcpyAsync(dst, ssm_src, ssm_bytes, cudaMemcpyDeviceToHost, m->stream);
    if (ce == cudaSuccess) {
        ce = cudaMemcpyAsync(dst + ssm_bytes, conv_src, conv_bytes, cudaMemcpyDeviceToHost, m->stream);
    }
    if (ce == cudaSuccess && prefix_len > 0) {
        const size_t kv_w = static_cast<size_t>(prefix_len) * 1024ULL;
        const size_t kv_p = static_cast<size_t>(m->max_ctx) * 1024ULL;
        const size_t ks_w = static_cast<size_t>(prefix_len) * 32ULL;
        const size_t ks_p = static_cast<size_t>(m->max_ctx) * 32ULL;
        ce = cudaMemcpy2DAsync(
            dst + ssm_bytes + conv_bytes, kv_w,
            m->d_kv_slab, kv_p, kv_w, 16,
            cudaMemcpyDeviceToHost, m->stream
        );
        if (ce == cudaSuccess) {
            ce = cudaMemcpy2DAsync(
                dst + ssm_bytes + conv_bytes + kv_w * 16ULL, ks_w,
                m->d_kv_scale_slab, ks_p, ks_w, 16,
                cudaMemcpyDeviceToHost, m->stream
            );
        }
    }
    if (ce == cudaSuccess) {
        ce = cudaStreamSynchronize(m->stream);
    }
    return (ce == cudaSuccess) ? 0 : -10;
}

MGTM_API int32_t magatama_model_import_prefix_state(
    void* handle,
    int32_t prefix_len,
    const void* host_src,
    size_t src_bytes
) {
    using namespace magatama;
    if (!handle || !host_src) return -1;
    auto* m = static_cast<Qwen35Model*>(handle);
    if (prefix_len < 0 || prefix_len > m->max_ctx) return -2;
    const size_t req = magatama_model_prefix_state_bytes(handle, prefix_len);
    if (req == 0 || src_bytes < req) return -3;
    if (!m->d_ssm_slab || !m->d_conv_slab || !m->d_kv_slab || !m->d_kv_scale_slab) return -4;

    if (m->snapshot_inflight) {
        cudaStreamWaitEvent(m->stream, m->ev_snapshot_done, 0);
        m->snapshot_inflight = false;
    }

    constexpr size_t ssm_bytes  = 24ULL * 32 * 128 * 128 * sizeof(half);
    constexpr size_t conv_bytes = 24ULL * 8192 * 4 * sizeof(float);
    const uint8_t* src = static_cast<const uint8_t*>(host_src);

    cudaError_t ce = cudaMemcpyAsync(m->d_ssm_slab, src, ssm_bytes, cudaMemcpyHostToDevice, m->stream);
    if (ce == cudaSuccess) {
        ce = cudaMemcpyAsync(m->d_conv_slab, src + ssm_bytes, conv_bytes, cudaMemcpyHostToDevice, m->stream);
    }
    m->dn_active_bank   = 0;
    m->dn_snapshot_bank = 0;
    m->dn_spec_armed    = false;
    m->dn_has_shadow    = false;
    m->sample_step      = 0;
    sync_dn_ptrs_async(m, 0, 0);

    if (ce == cudaSuccess && prefix_len > 0) {
        const size_t kv_w = static_cast<size_t>(prefix_len) * 1024ULL;
        const size_t kv_p = static_cast<size_t>(m->max_ctx) * 1024ULL;
        const size_t ks_w = static_cast<size_t>(prefix_len) * 32ULL;
        const size_t ks_p = static_cast<size_t>(m->max_ctx) * 32ULL;
        ce = cudaMemcpy2DAsync(
            m->d_kv_slab, kv_p,
            src + ssm_bytes + conv_bytes, kv_w, kv_w, 16,
            cudaMemcpyHostToDevice, m->stream
        );
        if (ce == cudaSuccess) {
            ce = cudaMemcpy2DAsync(
                m->d_kv_scale_slab, ks_p,
                src + ssm_bytes + conv_bytes + kv_w * 16ULL, ks_w, ks_w, 16,
                cudaMemcpyHostToDevice, m->stream
            );
        }
    }
    if (ce == cudaSuccess) {
        ce = cudaStreamSynchronize(m->stream);
    }
    return (ce == cudaSuccess) ? 0 : -10;
}

MGTM_API int32_t magatama_model_rollback_deltanet(void* handle, int32_t accepted_tokens) {
    using namespace magatama;
    if (!handle) return -1;
    auto* m = static_cast<Qwen35Model*>(handle);
    if (!m->d_ssm_backup || !m->d_conv_backup || !m->d_dn_qkv_save || !m->d_dn_ab_save) return -2;
    if (accepted_tokens < 0 || accepted_tokens > Qwen35Model::MAX_BATCH) return -3;

    if (m->dn_pingpong_active) {
        if (accepted_tokens <= 1) {
            // Issue #70: 0ms zero-replay rollback via bank pointer flip!
            // During batch verify (M > 1), post-m0 state was checkpointed directly into dn_snapshot_bank,
            // so accepted_tokens == 1 (all draft tokens rejected, t0 committed) needs ZERO replay kernels!
            if (m->dn_has_shadow) {
                m->dn_active_bank = m->dn_snapshot_bank;
                m->dn_has_shadow = false;
            }
            m->dn_spec_armed = false;
            return 0;
        }
        // Partial acceptance (2 <= accepted_tokens < M):
        // Replay ONLY (accepted_tokens - 1) tokens starting at t=1 from post-m0 checkpoint in dn_snapshot_bank!
        ensure_rollback_graph_captured(m);
        int in_bank = m->dn_snapshot_bank;
        int out_bank = m->dn_has_shadow ? m->dn_active_bank : (1 - in_bank);
        sync_dn_ptrs_async(m, in_bank, out_bank);
        // Issue #93: Stream-ordered device scalar write (no pinned host slot hazard, no host sync)
        set_i32_kernel<<<1, 1, 0, m->stream>>>(m->d_replay_n, accepted_tokens - 1);
        if (m->rollback_graph_exec) {
            cudaGraphLaunch(m->rollback_graph_exec, m->stream);
        } else {
            emit_deltanet_replay_body(m);
        }
        m->dn_active_bank = out_bank;
        m->dn_has_shadow = false;
        m->dn_spec_armed = false;
        return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    }

    if (accepted_tokens > 0) {
        ensure_rollback_graph_captured(m);
    }

    const size_t ssm_bytes = 24ULL * 32 * 128 * 128 * sizeof(half);
    const size_t conv_bytes = 24ULL * 8192 * 4 * sizeof(float);
    auto kind = m->backup_on_host ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice;
    cudaMemcpyAsync(m->d_ssm_slab, m->d_ssm_backup, ssm_bytes, kind, m->stream);
    cudaMemcpyAsync(m->d_conv_slab, m->d_conv_backup, conv_bytes, kind, m->stream);

    if (accepted_tokens > 0) {
        sync_dn_ptrs_async(m, 0, 0);
        // Issue #93: Stream-ordered device scalar write (no pinned host slot hazard, no host sync)
        set_i32_kernel<<<1, 1, 0, m->stream>>>(m->d_replay_n, accepted_tokens);
        if (m->rollback_graph_exec) {
            cudaGraphLaunch(m->rollback_graph_exec, m->stream);
        } else {
            emit_deltanet_replay_body(m);
        }
    }
    // No cudaStreamSynchronize: next draft/verify runs on m->stream and snapshot_kick_async waits via ev_snapshot_start!
    return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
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
    if (num_taps > 0 && !layer_ids) return -1;

    // Issue #58: Validate all inputs into temporary staging before mutating model state
    int32_t tmp_layers[Qwen35Model::MAX_TAPS] = {};
    int32_t tmp_slot[Qwen35Model::NUM_LAYERS];
    for (int l = 0; l < Qwen35Model::NUM_LAYERS; ++l) tmp_slot[l] = -1;
    for (int i = 0; i < num_taps; ++i) {
        int lid = layer_ids[i];
        if (lid < 0 || lid >= Qwen35Model::NUM_LAYERS) return -3;
        tmp_layers[i] = lid;
        tmp_slot[lid] = i;
    }
    if (num_taps > 0 && !m->d_tap_buf) {
        size_t bytes = (size_t)Qwen35Model::MAX_TAPS * Qwen35Model::MAX_BATCH * (size_t)m->hidden * sizeof(float);
        if (cudaMalloc(&m->d_tap_buf, bytes) != cudaSuccess) return -4;
    }

    // Commit atomically after all validation and allocation succeeded
    for (int l = 0; l < Qwen35Model::NUM_LAYERS; ++l) m->tap_layer_to_slot[l] = tmp_slot[l];
    for (int i = 0; i < num_taps; ++i) m->tap_layers[i] = tmp_layers[i];
    m->num_taps = num_taps;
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
        const float* src = m->d_tap_buf + (size_t)s * Qwen35Model::MAX_BATCH * (size_t)m->hidden;
        float* dst = out_host_f32 + (size_t)s * M * (size_t)m->hidden;
        cudaMemcpyAsync(dst, src, (size_t)M * (size_t)m->hidden * sizeof(float), cudaMemcpyDeviceToHost, m->stream);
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
            m->d_x, add_src, w, y_fp32, reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s, m->hidden
        );
    } else {
        rmsnorm_gemma_quant_q8_batch_kernel<128><<<M, 256, 0, m->stream>>>(
            m->d_x, add_src, w, y_fp32, reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s, m->hidden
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

static inline void launch_linear_prequant_m_argmax_top2(
    magatama::Qwen35Model* m,
    const magatama::QuantLinear& ql,
    const int4* x_q8,
    const float* x_s,
    int32_t* out_tok,
    float* out_margin,
    int M
) {
    using namespace magatama;
    if (ql.dtype == 10) {
        launch_gemm_dp4a_v4_argmax_top2<QuantFmt::Q2_DP4A>(ql.view, x_q8, x_s, m->d_arg_v, m->d_arg_i, m->d_arg_v2, out_tok, out_margin, M, ql.N, ql.K, m->stream);
    } else if (ql.dtype == 11) {
        launch_gemm_dp4a_v4_argmax_top2<QuantFmt::Q3_DP4A>(ql.view, x_q8, x_s, m->d_arg_v, m->d_arg_i, m->d_arg_v2, out_tok, out_margin, M, ql.N, ql.K, m->stream);
    } else {
        launch_gemm_dp4a_v4_argmax_top2<QuantFmt::Q4_DP4A>(ql.view, x_q8, x_s, m->d_arg_v, m->d_arg_i, m->d_arg_v2, out_tok, out_margin, M, ql.N, ql.K, m->stream);
    }
}

static void record_forward_batch_range(
    magatama::Qwen35Model* m,
    int l_begin,
    int l_end,
    int M,
    bool want_logits,
    bool save_dn,
    bool is_tree = false
) {
    using namespace magatama;
    if (l_begin == 0) {
        // Issue #111: Embed Q8_0 dequantization inside the captured batch/tree CUDA Graph
        dequant_embed_q8_kernel<<<dim3(m->hidden / 256, M), 256, 0, m->stream>>>(
            m->d_embed_q8, m->d_x, m->hidden, m->embed_q8_row_bytes
        );
    }
    const bool allow_tap = (M <= Qwen35Model::MAX_BATCH) && (m->d_tap_buf != nullptr);
    bool has_pending_proj = (l_begin > 0) && !(allow_tap && m->tap_layer_to_slot[l_begin - 1] >= 0);
    int lin_idx = l_begin - (l_begin / 4);
    for (int l = l_begin; l < l_end; ++l) {
        const auto& L = m->layers[l];
        const float* prev_proj = has_pending_proj ? m->d_proj : nullptr;

        if (!L.is_full_attn) {
            int g_qkv = (L.in_proj_qkv.dtype == 10) ? 64 : 128;
            launch_rmsnorm_quant_batch(m, prev_proj, L.input_layernorm, m->d_norm, M, g_qkv);
            launch_linear_prequant_m(m, L.in_proj_qkv, m->d_x_q8, m->d_x_s, m->d_qkv, M);
            if (L.in_proj_z.dtype != L.in_proj_qkv.dtype) {
                quantize_x_batch(m, m->d_norm, M, m->hidden, (L.in_proj_z.dtype == 10) ? 64 : 128);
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
                L.in_proj_a, L.in_proj_b, m->d_norm, m->d_a, m->d_b, a_save, b_save, 32, m->hidden
            );
            int g_out = (L.out_proj.dtype == 10) ? 64 : 128;
            if (is_tree) {
                deltanet_conv_silu_tree_kernel<<<8192 / 256, 256, 0, m->stream>>>(
                    m->d_qkv, L.conv1d_w, m->d_dn_ptrs, lin_idx, raw_qkv_save,
                    m->d_dn_branch_conv, m->d_tree_branch_load, m->d_tree_branch_save, 8192, M
                );
                deltanet_recurrence_gated_norm_tree_kernel<<<32, 512, 0, m->stream>>>(
                    m->d_qkv, m->d_z, m->d_a, m->d_b, L.A_log, L.dt_bias, L.lin_norm, m->d_dn_ptrs, lin_idx,
                    m->d_dn_branch_ssm, m->d_tree_branch_load, m->d_tree_branch_save,
                    reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s, g_out, M
                );
            } else {
                if (M == 1) {
                    deltanet_conv_silu_batch_kernel<<<8192 / 256, 256, 0, m->stream>>>(
                        m->d_qkv, L.conv1d_w, m->d_dn_ptrs, lin_idx, raw_qkv_save, 8192, 1
                    );
                } else {
                    const int tile_m = (M < 16) ? M : 16;
                    deltanet_conv_silu_batch_kernel<<<8192 / 16, dim3(16, tile_m), 0, m->stream>>>(
                        m->d_qkv, L.conv1d_w, m->d_dn_ptrs, lin_idx, raw_qkv_save, 8192, M
                    );
                }
                deltanet_recurrence_gated_norm_batch_kernel<<<32, 512, 0, m->stream>>>(
                    m->d_qkv, m->d_z, m->d_a, m->d_b, L.A_log, L.dt_bias, L.lin_norm, m->d_dn_ptrs, lin_idx,
                    reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s, g_out, M
                );
            }
            launch_linear_prequant_m(m, L.out_proj, m->d_x_q8, m->d_x_s, m->d_proj, M);
            lin_idx++;
        } else {
            // Issue #80: re-quantize activation when mixed-dtype full-attn projections have different group sizes
            int g_q = (L.q_proj.dtype == 10) ? 64 : 128;
            int g_k = (L.k_proj.dtype == 10) ? 64 : 128;
            int g_v = (L.v_proj.dtype == 10) ? 64 : 128;
            bool kv_diff = (g_k != g_q) || (g_v != g_q);
            launch_rmsnorm_quant_batch(m, prev_proj, L.input_layernorm, kv_diff ? m->d_norm : nullptr, M, g_q);
            launch_linear_prequant_m(m, L.q_proj, m->d_x_q8, m->d_x_s, m->d_qkv, M);
            if (g_k != g_q) {
                quantize_x_batch(m, m->d_norm, M, m->hidden, g_k);
            }
            launch_linear_prequant_m(m, L.k_proj, m->d_x_q8, m->d_x_s, m->d_k, M);
            if (g_v != g_k) {
                quantize_x_batch(m, m->d_norm, M, m->hidden, g_v);
            }
            launch_linear_prequant_m(m, L.v_proj, m->d_x_q8, m->d_x_s, m->d_v, M);
            int g_o = (L.o_proj.dtype == 10) ? 64 : 128;
            if (is_tree) {
                full_attn_qknorm_rope_cache_tree_kernel<<<dim3(20, M), 256, 0, m->stream>>>(
                    m->d_qkv, m->d_k, m->d_v, L.q_norm, L.k_norm, L.k_cache, L.v_cache, L.k_scale, L.v_scale,
                    m->d_pos, m->d_tree_depth
                );
                full_attn_decode_tree_kernel<<<dim3(16, M), 32, 0, m->stream>>>(
                    m->d_qkv, L.k_cache, L.v_cache, L.k_scale, L.v_scale,
                    reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s, g_o,
                    m->d_pos, m->d_tree_ancestor_mask, M
                );
            } else if (m->tiered_kv_active) {
                const int fa_idx = l / 4;
                tkv_qknorm_rope_cache_batch_kernel<<<dim3(20, M), 256, 0, m->stream>>>(
                    m->d_qkv, m->d_k, m->d_v, L.q_norm, L.k_norm, m->d_tkv_state, fa_idx, m->d_pos
                );
                tkv_update_page_mm_kernel<<<dim3(4, (M > 1) ? 2 : 1), 256, 0, m->stream>>>(
                    m->d_tkv_state, fa_idx, m->d_pos, M
                );
                tkv_score_pages_kernel<<<(m->tkv_max_pages + 3) / 4, 128, 0, m->stream>>>(
                    m->d_qkv, m->d_tkv_state, fa_idx, m->d_pos, M
                );
                tkv_select_topk_and_cache_kernel<<<1, 1, 0, m->stream>>>(
                    m->d_tkv_state, fa_idx, m->d_pos, M
                );
                tkv_gather_misses_kernel<<<TKV_TOP_K, 256, 0, m->stream>>>(
                    m->d_tkv_state, fa_idx
                );
                if (M >= 2) {
                    const int fa_splits = (M >= 32) ? 2 : 4;
                    if (M >= 4) {
                        tkv_attn_batch_gqa_splitk_kernel<4><<<dim3(4, M / 4, fa_splits), 512, 0, m->stream>>>(
                            m->d_qkv, m->d_tkv_state, fa_idx, m->d_fa_part_o, m->d_fa_part_ml, m->d_pos
                        );
                    } else {
                        tkv_attn_batch_gqa_splitk_kernel<2><<<dim3(4, 1, fa_splits), 256, 0, m->stream>>>(
                            m->d_qkv, m->d_tkv_state, fa_idx, m->d_fa_part_o, m->d_fa_part_ml, m->d_pos
                        );
                    }
                    full_attn_decode_batch_combine_kernel<<<dim3(16, M), 32, 0, m->stream>>>(
                        m->d_qkv, m->d_fa_part_o, m->d_fa_part_ml, fa_splits,
                        reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s, g_o
                    );
                } else {
                    tkv_attn_decode_splitk_kernel<<<dim3(16, Qwen35Model::FA_SPLIT_K), 32, 0, m->stream>>>(
                        m->d_qkv, m->d_tkv_state, fa_idx, m->d_fa_part_o, m->d_fa_part_ml, m->d_pos
                    );
                    full_attn_decode_combine_kernel<<<16, 32, 0, m->stream>>>(
                        m->d_qkv, m->d_fa_part_o, m->d_fa_part_ml, Qwen35Model::FA_SPLIT_K,
                        reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s, g_o
                    );
                }
            } else {
                full_attn_qknorm_rope_cache_batch_kernel<<<dim3(20, M), 256, 0, m->stream>>>(
                    m->d_qkv, m->d_k, m->d_v, L.q_norm, L.k_norm, L.k_cache, L.v_cache, L.k_scale, L.v_scale, m->d_pos
                );
                if (M >= 2 && m->d_fa_part_o && m->d_fa_part_ml) {
                    // Issue #177: GQA KV4-sharing + CUDA-Graph-safe dynamic Split-K
                    const int fa_splits = (M >= 32) ? 2 : 4;
                    if (M >= 4) {
                        full_attn_decode_batch_gqa_splitk_kernel<4><<<dim3(4, M / 4, fa_splits), 512, 0, m->stream>>>(
                            m->d_qkv, L.k_cache, L.v_cache, L.k_scale, L.v_scale,
                            m->d_fa_part_o, m->d_fa_part_ml, m->d_pos
                        );
                    } else {
                        full_attn_decode_batch_gqa_splitk_kernel<2><<<dim3(4, 1, fa_splits), 256, 0, m->stream>>>(
                            m->d_qkv, L.k_cache, L.v_cache, L.k_scale, L.v_scale,
                            m->d_fa_part_o, m->d_fa_part_ml, m->d_pos
                        );
                    }
                    full_attn_decode_batch_combine_kernel<<<dim3(16, M), 32, 0, m->stream>>>(
                        m->d_qkv, m->d_fa_part_o, m->d_fa_part_ml, fa_splits,
                        reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s, g_o
                    );
                } else {
                    full_attn_decode_batch_kernel<<<dim3(16, M), 32, 0, m->stream>>>(
                        m->d_qkv, L.k_cache, L.v_cache, L.k_scale, L.v_scale,
                        reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s, g_o, m->d_pos
                    );
                }
            }
            launch_linear_prequant_m(m, L.o_proj, m->d_x_q8, m->d_x_s, m->d_proj, M);
        }

        int g_mlp = (L.gate_proj.dtype == 10) ? 64 : 128;
        int g_up  = (L.up_proj.dtype == 10) ? 64 : 128;
        launch_rmsnorm_quant_batch(m, m->d_proj, L.post_attn_layernorm, (g_up != g_mlp) ? m->d_norm : nullptr, M, g_mlp);
        launch_linear_prequant_m(m, L.gate_proj, m->d_x_q8, m->d_x_s, m->d_mlp_gate, M);
        if (g_up != g_mlp) {
            quantize_x_batch(m, m->d_norm, M, m->hidden, g_up);
        }
        launch_linear_prequant_m(m, L.up_proj, m->d_x_q8, m->d_x_s, m->d_mlp_up, M);

        int g_dn = (L.down_proj.dtype == 10) ? 64 : 128;
        swiglu_quant_q8_batch_kernel<<<dim3((m->inter + 1023) / 1024, M), 256, 0, m->stream>>>(
            m->d_mlp_gate, m->d_mlp_up, reinterpret_cast<int8_t*>(m->d_x_q8), m->d_x_s, m->inter, g_dn
        );
        launch_linear_prequant_m(m, L.down_proj, m->d_x_q8, m->d_x_s, m->d_proj, M);

        int tap_slot = m->tap_layer_to_slot[l];
        if (allow_tap && tap_slot >= 0) {
            float* tap_dst = m->d_tap_buf + (size_t)tap_slot * Qwen35Model::MAX_BATCH * (size_t)m->hidden;
            add_and_tap_batch_kernel<<<M, 256, 0, m->stream>>>(m->d_x, m->d_proj, tap_dst, m->hidden);
            has_pending_proj = false;
        } else {
            has_pending_proj = true;
        }
    }

    if (want_logits) {
        int g_lm = (m->lm_head.dtype == 10) ? 64 : 128;
        launch_rmsnorm_quant_batch(m, has_pending_proj ? m->d_proj : nullptr, m->d_final_norm, nullptr, M, g_lm);
        launch_lm_head_select_tokens(m, m->d_x_q8, m->d_x_s, m->d_next_tok, M);
        if (!is_tree && M > 1) {
            // Issue #111: Compute greedy speculative accept + EOS packet on GPU inside the captured CUDA Graph
            spec_verify_accept_kernel<<<1, 32, 0, m->stream>>>(
                m->d_next_tok, m->d_step_params, M, m->d_verify_pkt
            );
            cudaMemcpyAsync(m->h_verify_pkt_pin, m->d_verify_pkt, sizeof(MgtmVerifyPacket), cudaMemcpyDeviceToHost, m->stream);
        } else {
            cudaMemcpyAsync(m->h_tok_pinned, m->d_next_tok, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost, m->stream);
        }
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
        bool& failed_ref = m->batch_graph_failed[m_idx][wl_i][ht_i][sd_i];
        if (!exec_ref && !failed_ref) {
            cudaGraph_t graph = nullptr;
            cudaError_t ce = cudaStreamBeginCapture(m->stream, cudaStreamCaptureModeThreadLocal);
            if (ce == cudaSuccess) {
                record_forward_batch_range(m, 0, Qwen35Model::NUM_LAYERS, M, want_logits, save_dn);
                ce = cudaStreamEndCapture(m->stream, &graph);
                if (ce == cudaSuccess && graph) {
                    ce = cudaGraphInstantiate(&exec_ref, graph, nullptr, nullptr, 0);
                    cudaGraphDestroy(graph);
                }
            }
            if (ce != cudaSuccess || !exec_ref) {
                failed_ref = true;
                std::fprintf(stderr,
                    "[MGTM-GRAPH] Batch CUDA Graph capture failed (M=%d, logits=%d): %s — falling back to direct launches\n",
                    M, wl_i, cudaGetErrorString(ce));
                cudaGetLastError();
            }
        }
    } else if (!m->batch_swap_graph_failed) {
        const int sb = m->swap_base;
        const int se = sb + m->swap_k;
        auto capture_swap_seg = [&](cudaGraphExec_t& dst, int l0, int l1, bool wl) {
            if (dst || m->batch_swap_graph_failed) return;
            cudaGraph_t graph = nullptr;
            cudaError_t ce = cudaStreamBeginCapture(m->stream, cudaStreamCaptureModeThreadLocal);
            if (ce == cudaSuccess) {
                record_forward_batch_range(m, l0, l1, M, wl, save_dn);
                ce = cudaStreamEndCapture(m->stream, &graph);
                if (ce == cudaSuccess && graph) {
                    ce = cudaGraphInstantiate(&dst, graph, nullptr, nullptr, 0);
                    cudaGraphDestroy(graph);
                }
            }
            if (ce != cudaSuccess || !dst) {
                m->batch_swap_graph_failed = true;
                std::fprintf(stderr, "[MGTM-GRAPH] Swap CUDA Graph capture failed (M=%d, layers=%d..%d): %s\n",
                             M, l0, l1, cudaGetErrorString(ce));
                cudaGetLastError();
            }
        };
        if (sb > 0) capture_swap_seg(m->batch_swap_prefix_graph[m_idx][ht_i][sd_i], 0, sb, false);
        for (int s = 0; s < m->swap_k; ++s) {
            capture_swap_seg(m->batch_swap_layer_graph[m_idx][s][ht_i][sd_i], sb + s, sb + s + 1, false);
        }
        capture_swap_seg(m->batch_swap_suffix_graph[m_idx][wl_i][ht_i][sd_i], se, Qwen35Model::NUM_LAYERS, want_logits);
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

    const int32_t eff_m_mask = (m_mask == 0) ? 0x1E : (m_mask & 0x7F); // default {2, 4, 8, 16}; bits 5,6 = {32, 64}
    const int32_t eff_l_mask = (logits_mask == 0) ? 0x1 : (logits_mask & 0x3); // default want_logits=1
    const bool has_taps = (m->num_taps > 0 && m->d_tap_buf != nullptr);
    const bool save_dn  = (m->d_dn_qkv_save != nullptr && m->d_dn_ab_save != nullptr);
    static const int kWidths[Qwen35Model::NUM_BATCH_WIDTHS] = {1, 2, 4, 8, 16, 32, 64};

    for (int mi = 0; mi < Qwen35Model::NUM_BATCH_WIDTHS; ++mi) {
        if ((eff_m_mask & (1 << mi)) == 0) continue;
        const int M = kWidths[mi];
        if (M > Qwen35Model::MAX_BATCH) {
            // Prefill-only widths (M=32, 64): only capture want_logits=false, has_taps=false, save_dn=false
            ensure_batch_graph_captured(m, mi, M, false, false, false);
            continue;
        }
        for (int wl = 1; wl >= 0; --wl) {
            const int bit = (wl == 1) ? 0x1 : 0x2;
            if ((eff_l_mask & bit) == 0) continue;
            const bool eff_save_dn = (wl == 1) && save_dn;
            if (M == 1 && !has_taps && !eff_save_dn && m->swap_k <= 0) {
                cudaGraphExec_t& exec_ref = (wl == 1) ? m->graph_logits_exec : m->graph_nologits_exec;
                bool& fail_ref = (wl == 1) ? m->graph_logits_failed : m->graph_nologits_failed;
                if (!exec_ref && !fail_ref) {
                    cudaGraph_t graph = nullptr;
                    cudaError_t ce = cudaStreamBeginCapture(m->stream, cudaStreamCaptureModeThreadLocal);
                    if (ce == cudaSuccess) {
                        record_forward_kernels(m, wl == 1);
                        ce = cudaStreamEndCapture(m->stream, &graph);
                        if (ce == cudaSuccess && graph) {
                            ce = cudaGraphInstantiate(&exec_ref, graph, nullptr, nullptr, 0);
                            cudaGraphDestroy(graph);
                        }
                    }
                    if (ce != cudaSuccess || !exec_ref) {
                        fail_ref = true;
                        std::fprintf(stderr, "[MGTM-GRAPH] M=1 warmup capture failed (logits=%d): %s\n",
                                     wl, cudaGetErrorString(ce));
                        cudaGetLastError();
                    }
                }
            } else {
                ensure_batch_graph_captured(m, mi, M, wl == 1, has_taps, eff_save_dn);
            }
        }
    }
    return 0;
}

static int32_t step_batch_impl(
    void* handle,
    const int32_t* token_ids,
    int32_t M,
    int32_t pos0,
    int32_t compute_logits,
    int32_t eos_token,
    int32_t* out_next_tokens,
    MgtmVerifyPacket* out_packet,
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
    else if (M == 32) m_idx = 5;
    else if (M == 64) m_idx = 6;
    else return -2;

    const bool want_logits = (compute_logits != 0);
    if (M > Qwen35Model::MAX_BATCH && want_logits) return -2;

    auto* m = static_cast<Qwen35Model*>(handle);
    if (pos0 < 0 || pos0 + M > m->max_ctx) return -3;
    if (m->tiered_kv_active && !tkv_ensure_segments(m, pos0 + M)) return -14;

    // Fast-path: M==1 with no hidden-state taps and no DeltaNet rollback capture uses M=1 graph
    if (M == 1 && !out_packet && m->num_taps == 0 && !m->d_dn_qkv_save) {
        return magatama_model_step(handle, token_ids[0], pos0, compute_logits, out_next_tokens, out_step_ms);
    }

    for (int t = 0; t < M; ++t) {
        int32_t tid = token_ids[t];
        if (tid < 0 || tid >= Qwen35Model::VOCAB) return -4;
    }

    const bool has_taps    = (M <= Qwen35Model::MAX_BATCH) && (m->num_taps > 0 && m->d_tap_buf != nullptr);
    const bool save_dn     = want_logits && (M <= Qwen35Model::MAX_BATCH) && (m->d_dn_qkv_save != nullptr && m->d_dn_ab_save != nullptr);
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
    }

    if (m->swap_k <= 0) {
        cudaGraphExec_t exec_ref = m->batch_graph_exec[m_idx][wl_i][ht_i][sd_i];

        cudaEventRecord(m->ev0, m->stream);
        upload_step_params_and_embed_async(m, token_ids, M, pos0, in_bank, out_bank, eos_token, m->stream);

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
        upload_step_params_and_embed_async(m, token_ids, M, pos0, in_bank, out_bank, eos_token, m->stream);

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

    // Issue #15: Check kernel / graph launch errors in batch step
    cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        std::fprintf(stderr, "[MGTM-STEP-BATCH] CUDA launch error (M=%d): %s\n", M, cudaGetErrorString(launch_err));
        return -10;
    }

    cudaEventRecord(m->ev1, m->stream);
    cudaError_t sync_err = cudaEventSynchronize(m->ev1);
    if (sync_err != cudaSuccess) {
        std::fprintf(stderr, "[MGTM-STEP-BATCH] CUDA sync error (M=%d): %s\n", M, cudaGetErrorString(sync_err));
        return -11;
    }
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, m->ev0, m->ev1);

    if (out_step_ms) *out_step_ms = ms;
    if (out_packet && want_logits && M > 1) {
        *out_packet = *(m->h_verify_pkt_pin);
    }
    if (out_next_tokens) {
        if (want_logits && M > 1) {
            for (int t = 0; t < M; ++t) out_next_tokens[t] = m->h_verify_pkt_pin->raw_target_tokens[t];
        } else {
            const int out_n = want_logits ? M : ((M < Qwen35Model::MAX_BATCH) ? M : Qwen35Model::MAX_BATCH);
            for (int t = 0; t < out_n; ++t) out_next_tokens[t] = want_logits ? m->h_tok_pinned[t] : -1;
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
    return step_batch_impl(handle, token_ids, M, pos0, compute_logits, -1, out_next_tokens, nullptr, out_step_ms);
}

MGTM_API int32_t magatama_model_verify_batch(
    void* handle,
    const int32_t* token_ids,
    int32_t M,
    int32_t pos0,
    int32_t eos_token,
    MgtmVerifyPacket* out_packet,
    float* out_step_ms
) {
    if (M < 2 || !out_packet) return -2;
    return step_batch_impl(handle, token_ids, M, pos0, 1, eos_token, nullptr, out_packet, out_step_ms);
}

static int32_t ensure_tree_scratch(magatama::Qwen35Model* m, int32_t num_branch_slots) {
    using namespace magatama;
    if (num_branch_slots < 1) num_branch_slots = 1;
    if (num_branch_slots > 4) return -2;

    if (!m->d_tree_depth) {
        if (cudaMalloc(&m->d_tree_depth, Qwen35Model::MAX_BATCH * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&m->d_tree_ancestor_mask, Qwen35Model::MAX_BATCH * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&m->d_tree_branch_load, Qwen35Model::MAX_BATCH * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&m->d_tree_branch_save, Qwen35Model::MAX_BATCH * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&m->d_tree_accepted_nodes, Qwen35Model::MAX_BATCH * sizeof(int32_t)) != cudaSuccess) {
            return -12;
        }
    }
    if (num_branch_slots > m->dn_branch_slots_cap) {
        if (m->d_dn_branch_ssm) { cudaFree(m->d_dn_branch_ssm); m->d_dn_branch_ssm = nullptr; }
        if (m->d_dn_branch_conv) { cudaFree(m->d_dn_branch_conv); m->d_dn_branch_conv = nullptr; }
        const size_t ssm_b  = (size_t)num_branch_slots * 32ULL * 16384 * sizeof(half);
        const size_t conv_b = (size_t)num_branch_slots * 8192ULL * 4 * sizeof(float);
        if (cudaMalloc(&m->d_dn_branch_ssm, ssm_b) != cudaSuccess ||
            cudaMalloc(&m->d_dn_branch_conv, conv_b) != cudaSuccess) {
            if (m->d_dn_branch_ssm) { cudaFree(m->d_dn_branch_ssm); m->d_dn_branch_ssm = nullptr; }
            if (m->d_dn_branch_conv) { cudaFree(m->d_dn_branch_conv); m->d_dn_branch_conv = nullptr; }
            m->dn_branch_slots_cap = 0;
            return -12;
        }
        m->dn_branch_slots_cap = num_branch_slots;
    }
    return 0;
}

MGTM_API int32_t magatama_model_step_tree(
    void* handle,
    const int32_t* token_ids,
    const int32_t* depth,
    const uint32_t* ancestor_mask,
    const int32_t* branch_load_slot,
    const int32_t* branch_save_slot,
    int32_t num_branch_slots,
    int32_t M,
    int32_t pos0,
    int32_t compute_logits,
    int32_t* out_next_tokens,
    float* out_step_ms
) {
    using namespace magatama;
    if (!handle || !token_ids || !depth || !ancestor_mask || !branch_load_slot || !branch_save_slot) return -1;
    if (M != 2 && M != 4 && M != 8 && M != 16) return -2;

    auto* m = static_cast<Qwen35Model*>(handle);
    if (pos0 < 0 || pos0 + M > m->max_ctx) return -3;
    for (int t = 0; t < M; ++t) {
        if (token_ids[t] < 0 || token_ids[t] >= Qwen35Model::VOCAB) return -4;
    }

    int32_t rc = ensure_tree_scratch(m, num_branch_slots);
    if (rc != 0) return rc;

    *(m->h_pos_pinned) = pos0;
    const bool want_logits = (compute_logits != 0);
    const bool has_taps    = (m->num_taps > 0 && m->d_tap_buf != nullptr);
    const bool save_dn     = (m->d_dn_qkv_save != nullptr && m->d_dn_ab_save != nullptr);

    // Lazy CUDA Graph capture for step_tree (eliminates WDDM ~400-kernel launch overhead per verify!)
    if (!m->tree_graph_failed &&
        (m->tree_graph_m != M || m->tree_graph_want_logits != want_logits ||
         m->tree_graph_has_taps != has_taps || m->tree_graph_save_dn != save_dn)) {
        if (m->tree_graph_exec) { cudaGraphExecDestroy(m->tree_graph_exec); m->tree_graph_exec = nullptr; }
        if (m->tree_swap_prefix_graph) { cudaGraphExecDestroy(m->tree_swap_prefix_graph); m->tree_swap_prefix_graph = nullptr; }
        for (int s = 0; s < Qwen35Model::MAX_SWAP_LAYERS; ++s) {
            if (m->tree_swap_layer_graph[s]) { cudaGraphExecDestroy(m->tree_swap_layer_graph[s]); m->tree_swap_layer_graph[s] = nullptr; }
        }
        if (m->tree_swap_suffix_graph) { cudaGraphExecDestroy(m->tree_swap_suffix_graph); m->tree_swap_suffix_graph = nullptr; }

        auto capture_range = [&](int lb, int le, bool wl, cudaGraphExec_t& out_exec) -> bool {
            cudaGraph_t g = nullptr;
            if (cudaStreamBeginCapture(m->stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
            record_forward_batch_range(m, lb, le, M, wl, save_dn, /*is_tree=*/true);
            if (cudaStreamEndCapture(m->stream, &g) != cudaSuccess || !g) return false;
            cudaError_t ie = cudaGraphInstantiate(&out_exec, g, nullptr, nullptr, 0);
            cudaGraphDestroy(g);
            return (ie == cudaSuccess && out_exec != nullptr);
        };

        bool ok = true;
        if (m->swap_k <= 0) {
            ok = capture_range(0, Qwen35Model::NUM_LAYERS, want_logits, m->tree_graph_exec);
        } else {
            const int sb = m->swap_base;
            const int se = sb + m->swap_k;
            if (sb > 0) ok = ok && capture_range(0, sb, false, m->tree_swap_prefix_graph);
            for (int s = 0; s < m->swap_k; ++s) {
                ok = ok && capture_range(sb + s, sb + s + 1, false, m->tree_swap_layer_graph[s]);
            }
            ok = ok && capture_range(se, Qwen35Model::NUM_LAYERS, want_logits, m->tree_swap_suffix_graph);
        }
        if (ok) {
            m->tree_graph_m = M;
            m->tree_graph_want_logits = want_logits;
            m->tree_graph_has_taps = has_taps;
            m->tree_graph_save_dn = save_dn;
        } else {
            m->tree_graph_failed = true;
            cudaGetLastError();
        }
    }

    int in_bank = m->dn_active_bank;
    int out_bank = m->dn_active_bank;
    if (m->dn_pingpong_active && m->dn_spec_armed) {
        in_bank = m->dn_snapshot_bank;
        out_bank = 1 - in_bank;
    }

    if (want_logits && m->sampling.temperature > 0.0f) {
        *(m->h_sample_step_pin) = m->sample_step;
        m->sample_step += static_cast<uint64_t>(M);
    }

    // Upload tiny tree metadata (<= 256 bytes)
    cudaMemcpyAsync(m->d_tree_depth, depth, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, m->stream);
    cudaMemcpyAsync(m->d_tree_ancestor_mask, ancestor_mask, (size_t)M * sizeof(uint32_t), cudaMemcpyHostToDevice, m->stream);
    cudaMemcpyAsync(m->d_tree_branch_load, branch_load_slot, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, m->stream);
    cudaMemcpyAsync(m->d_tree_branch_save, branch_save_slot, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, m->stream);

    if (m->swap_k <= 0) {
        cudaEventRecord(m->ev0, m->stream);
        upload_step_params_and_embed_async(m, token_ids, M, pos0, in_bank, out_bank, -1, m->stream);
        if (m->tree_graph_exec) {
            cudaGraphLaunch(m->tree_graph_exec, m->stream);
        } else {
            record_forward_batch_range(m, 0, Qwen35Model::NUM_LAYERS, M, want_logits, save_dn, /*is_tree=*/true);
        }
    } else {
        const int sb = m->swap_base;
        const int se = sb + m->swap_k;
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
        upload_step_params_and_embed_async(m, token_ids, M, pos0, in_bank, out_bank, -1, m->stream);

        if (sb > 0) {
            if (m->tree_swap_prefix_graph) {
                cudaGraphLaunch(m->tree_swap_prefix_graph, m->stream);
            } else {
                record_forward_batch_range(m, 0, sb, M, false, save_dn, /*is_tree=*/true);
            }
        }
        for (int s = 0; s < m->swap_k; ++s) {
            if (m->target_restore_inflight) {
                cudaStreamWaitEvent(m->stream, m->ev_target_layer_ready[s], 0);
            }
            if (m->tree_swap_layer_graph[s]) {
                cudaGraphLaunch(m->tree_swap_layer_graph[s], m->stream);
            } else {
                record_forward_batch_range(m, sb + s, sb + s + 1, M, false, save_dn, /*is_tree=*/true);
            }
            if (want_logits && m->h_dflash_swap_src[s] && m->swap_dflash_bytes[s] > 0) {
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
        if (m->tree_swap_suffix_graph) {
            cudaGraphLaunch(m->tree_swap_suffix_graph, m->stream);
        } else {
            record_forward_batch_range(m, se, Qwen35Model::NUM_LAYERS, M, want_logits, save_dn, /*is_tree=*/true);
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

    cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        std::fprintf(stderr, "[MGTM-STEP-TREE] CUDA launch error (M=%d): %s\n", M, cudaGetErrorString(launch_err));
        return -10;
    }
    cudaEventRecord(m->ev1, m->stream);
    cudaError_t sync_err = cudaEventSynchronize(m->ev1);
    if (sync_err != cudaSuccess) {
        std::fprintf(stderr, "[MGTM-STEP-TREE] CUDA sync error (M=%d): %s\n", M, cudaGetErrorString(sync_err));
        return -11;
    }
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, m->ev0, m->ev1);
    if (out_step_ms) *out_step_ms = ms;
    if (out_next_tokens) {
        for (int t = 0; t < M; ++t) out_next_tokens[t] = want_logits ? m->h_tok_pinned[t] : -1;
    }
    return 0;
}

MGTM_API int32_t magatama_model_commit_tree_path(
    void* handle,
    int32_t pos0,
    const int32_t* accepted_nodes,
    int32_t num_accepted
) {
    using namespace magatama;
    if (!handle || !accepted_nodes) return -1;
    auto* m = static_cast<Qwen35Model*>(handle);
    if (num_accepted <= 0 || num_accepted > Qwen35Model::MAX_BATCH) return -2;
    if (!m->d_tree_accepted_nodes) return -3;

    // 1. Compact Full-Attention KV cache slots if any accepted node index differs from its contiguous slot k.
    bool need_kv_compact = false;
    for (int k = 0; k < num_accepted; ++k) {
        if (accepted_nodes[k] != k) { need_kv_compact = true; break; }
    }
    cudaMemcpyAsync(m->d_tree_accepted_nodes, accepted_nodes, (size_t)num_accepted * sizeof(int32_t),
                    cudaMemcpyHostToDevice, m->stream);

    if (need_kv_compact) {
        for (int l = 0; l < Qwen35Model::NUM_LAYERS; ++l) {
            const auto& L = m->layers[l];
            if (!L.is_full_attn) continue;
            full_attn_compact_kv_tree_kernel<<<4, 256, 0, m->stream>>>(
                L.k_cache, L.v_cache, L.k_scale, L.v_scale, pos0, m->d_tree_accepted_nodes, num_accepted
            );
        }
    }

    // 2. Commit / replay DeltaNet recurrent state along accepted_nodes[0..num_accepted-1].
    if (!m->d_ssm_backup || !m->d_conv_backup || !m->d_dn_qkv_save || !m->d_dn_ab_save) return -4;

    if (m->dn_pingpong_active) {
        if (num_accepted <= 1) {
            if (m->dn_has_shadow) {
                m->dn_active_bank = m->dn_snapshot_bank;
                m->dn_has_shadow = false;
            }
            m->dn_spec_armed = false;
            return 0;
        }
        // Node 0 is already checkpointed in dn_snapshot_bank; replay accepted_nodes[1..num_accepted-1].
        int in_bank = m->dn_snapshot_bank;
        int out_bank = m->dn_has_shadow ? m->dn_active_bank : (1 - in_bank);
        sync_dn_ptrs_async(m, in_bank, out_bank);
        const int replay_cnt = num_accepted - 1;
        const int32_t* d_nodes_tail = m->d_tree_accepted_nodes + 1;
        int lin_idx = 0;
        for (int l = 0; l < Qwen35Model::NUM_LAYERS; ++l) {
            const auto& L = m->layers[l];
            if (L.is_full_attn) continue;
            const float* raw_qkv = m->d_dn_qkv_save + (size_t)lin_idx * Qwen35Model::MAX_BATCH * 8192;
            const float* a_save  = m->d_dn_ab_save  + (size_t)(lin_idx * 2)     * Qwen35Model::MAX_BATCH * 32;
            const float* b_save  = m->d_dn_ab_save  + (size_t)(lin_idx * 2 + 1) * Qwen35Model::MAX_BATCH * 32;
            deltanet_conv_silu_tree_replay_kernel<<<8192 / 256, 256, 0, m->stream>>>(
                raw_qkv, m->d_qkv, L.conv1d_w, m->d_dn_ptrs, lin_idx, 8192, d_nodes_tail, replay_cnt
            );
            deltanet_ssm_tree_replay_only_kernel<<<32, 512, 0, m->stream>>>(
                m->d_qkv, a_save, b_save, L.A_log, L.dt_bias, m->d_dn_ptrs, lin_idx, d_nodes_tail, replay_cnt
            );
            lin_idx++;
        }
        m->dn_active_bank = out_bank;
        m->dn_has_shadow = false;
        m->dn_spec_armed = false;
        return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    }

    // Host-fallback path: restore pre-verify DeltaNet snapshot and replay accepted_nodes[0..num_accepted-1].
    const size_t ssm_bytes = 24ULL * 32 * 128 * 128 * sizeof(half);
    const size_t conv_bytes = 24ULL * 8192 * 4 * sizeof(float);
    auto kind = m->backup_on_host ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice;
    cudaMemcpyAsync(m->d_ssm_slab, m->d_ssm_backup, ssm_bytes, kind, m->stream);
    cudaMemcpyAsync(m->d_conv_slab, m->d_conv_backup, conv_bytes, kind, m->stream);
    sync_dn_ptrs_async(m, 0, 0);

    int lin_idx = 0;
    for (int l = 0; l < Qwen35Model::NUM_LAYERS; ++l) {
        const auto& L = m->layers[l];
        if (L.is_full_attn) continue;
        const float* raw_qkv = m->d_dn_qkv_save + (size_t)lin_idx * Qwen35Model::MAX_BATCH * 8192;
        const float* a_save  = m->d_dn_ab_save  + (size_t)(lin_idx * 2)     * Qwen35Model::MAX_BATCH * 32;
        const float* b_save  = m->d_dn_ab_save  + (size_t)(lin_idx * 2 + 1) * Qwen35Model::MAX_BATCH * 32;
        deltanet_conv_silu_tree_replay_kernel<<<8192 / 256, 256, 0, m->stream>>>(
            raw_qkv, m->d_qkv, L.conv1d_w, m->d_dn_ptrs, lin_idx, 8192, m->d_tree_accepted_nodes, num_accepted
        );
        deltanet_ssm_tree_replay_only_kernel<<<32, 512, 0, m->stream>>>(
            m->d_qkv, a_save, b_save, L.A_log, L.dt_bias, m->d_dn_ptrs, lin_idx, m->d_tree_accepted_nodes, num_accepted
        );
        lin_idx++;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
}

} // extern "C"

#include "mtp_impl.cuh"
#include "dflash_impl.cuh"
#include "eagle3_impl.cuh"
