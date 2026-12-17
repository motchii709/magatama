#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#if defined(MAGATAMA_CUDA_EXPORTS) || defined(MAGATAMA_BUILDING_DLL)
#define MGTM_API __declspec(dllexport)
#else
#define MGTM_API __declspec(dllimport)
#endif
#else
#define MGTM_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define MGTM_CUDA_ABI_VERSION 1

/* ABI version & struct-size handshake for safe FFI loading (Issue #63) */
MGTM_API int32_t magatama_get_abi_version(void);
MGTM_API void    magatama_get_struct_sizes(size_t* out_device_info_bytes, size_t* out_bench_result_bytes);

typedef struct MgtmDeviceInfo {
    char     name[128];
    int32_t  sm_major;
    int32_t  sm_minor;
    int32_t  multi_processor_count;
    uint64_t total_vram_bytes;
    uint64_t free_vram_bytes;
} MgtmDeviceInfo;

typedef struct MgtmBenchResult {
    double   ms_per_iter;
    double   ms_per_token;
    double   effective_bw_gbps;
    double   tops;
    float    max_width_diff;
    uint64_t kv4_total_bytes;
    uint64_t kv4_vram_bytes;
    uint64_t kv4_host_pinned_bytes;
    double   kv_dma_gbps;
    double   kv_prefetch_ms_per_layer;
    int32_t  ctx_len;
    int32_t  tiered_kv_active;
} MgtmBenchResult;

typedef struct MgtmModelInfo {
    int32_t  num_layers;
    int32_t  hidden_size;
    int32_t  vocab_size;
    int32_t  max_ctx;
    uint64_t vram_weights_bytes;
    uint64_t vram_state_kv_bytes;
    uint64_t host_embed_bytes;
    uint64_t free_vram_after_load;
} MgtmModelInfo;

typedef struct MgtmSamplingParams {
    float    temperature; /* <= 0.0f => greedy argmax fast path (zero overhead) */
    float    top_p;       /* (0.0f, 1.0f]; <= 0 or >= 1 disables nucleus truncation */
    int32_t  top_k;       /* > 0 limits candidates to top-K (capped at 64); <= 0 disables */
    uint64_t seed;        /* PRNG seed (0 => default deterministic seed) */
} MgtmSamplingParams;

/* Proactive VRAM budget guard (default: 256 MiB on Windows WDDM, 128 MiB on Linux) */
MGTM_API int32_t magatama_set_vram_margin_mb(int32_t margin_mb);
MGTM_API int32_t magatama_get_vram_margin_mb(void);

MGTM_API int32_t magatama_get_device_info(int32_t device_id, MgtmDeviceInfo* out_info);

MGTM_API int32_t magatama_gemm_dp4a_v4(
    int32_t fmt,
    const void* w_q2_or_lo2,
    const void* w_q3_hi1,
    const void* w_q4,
    const void* scales_fp16,
    const void* x_q8,
    const float* x_scales,
    float* y_out,
    int32_t M,
    int32_t N,
    int32_t K,
    void* cuda_stream
);

MGTM_API int32_t magatama_run_bench(
    int32_t device_id,
    int32_t fmt,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t ctx_len,
    int32_t iters,
    MgtmBenchResult* out_result
);

MGTM_API int32_t magatama_model_load(
    const char* mgtm_path,
    int32_t max_ctx,
    void** out_handle,
    MgtmModelInfo* out_info
);

/* Load model on an explicit CUDA device index (Issue #67).
 * magatama_model_load() checks MAGATAMA_DEVICE env var and falls back to device 0. */
MGTM_API int32_t magatama_model_load_on_device(
    int32_t device_id,
    const char* mgtm_path,
    int32_t max_ctx,
    void** out_handle,
    MgtmModelInfo* out_info
);

/* Retrieve EOS token IDs parsed from .mgtm metadata JSON (Issue #68).
 * Returns count copied (0 if metadata has no eos_token_ids, <0 on invalid handle). */
MGTM_API int32_t magatama_model_get_eos_ids(
    void* handle,
    int32_t* out_ids,
    int32_t max_ids
);

MGTM_API void magatama_model_free(void* handle);

MGTM_API int32_t magatama_model_reset(void* handle);

MGTM_API int32_t magatama_model_set_sampling(
    void* handle,
    const MgtmSamplingParams* params
);

MGTM_API int32_t magatama_model_step(
    void* handle,
    int32_t token_id,
    int32_t pos,
    int32_t compute_logits,
    int32_t* out_next_token,
    float* out_step_ms
);

// Shared batched step (M in {1, 2, 4, 8, 16, 32, 64}; M > 16 requires compute_logits == 0) for fast Prefill & Speculative Verify
MGTM_API int32_t magatama_model_step_batch(
    void* handle,
    const int32_t* token_ids,
    int32_t M,
    int32_t pos0,
    int32_t compute_logits,
    int32_t* out_next_tokens,
    float* out_step_ms
);

// Issue #111: Compact GPU-computed speculative verify/accept packet (144 bytes)
typedef struct MgtmVerifyPacket {
    int32_t n_accepted;          // 0 .. M-1 (accepted draft tokens)
    int32_t n_emitted;           // 1 .. M (emitted tokens including bonus, stopped at EOS)
    int32_t hit_eos;             // 1 if an emitted token == eos_token
    int32_t next_token;          // last emitted token
    int32_t emitted_tokens[16];  // [0 .. n_emitted-1]
    int32_t raw_target_tokens[16]; // [0 .. M-1] raw target argmax tokens
} MgtmVerifyPacket;

// Issue #111: Fused CUDA Graph verify + GPU accept packet (M in {2, 4, 8, 16})
MGTM_API int32_t magatama_model_verify_batch(
    void* handle,
    const int32_t* token_ids,
    int32_t M,
    int32_t pos0,
    int32_t eos_token,
    MgtmVerifyPacket* out_packet,
    float* out_step_ms
);

// Model-agnostic Tree Speculative Verification (M in {2, 4, 8, 16})
// Works for both Pure Transformers (depth + ancestor_mask) and Hybrid Recurrent/SSM models
// (branch_load_slot / branch_save_slot / num_branch_slots).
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
);

// Commit accepted tree path: compacts KV cache slots [pos0 + accepted_nodes[k]] -> [pos0 + k]
// and commits/replays recurrent state along accepted_nodes[0..num_accepted-1].
MGTM_API int32_t magatama_model_commit_tree_path(
    void* handle,
    int32_t pos0,
    const int32_t* accepted_nodes,
    int32_t num_accepted
);

// DeltaNet + conv state snapshot / restore / fast DeltaNet-only rollback for lossless speculative decoding
MGTM_API int32_t magatama_model_snapshot_state(void* handle);
MGTM_API int32_t magatama_model_restore_state(void* handle);
MGTM_API int32_t magatama_model_rollback_deltanet(void* handle, int32_t accepted_tokens);
// Returns 1 if VRAM Ping-Pong double-buffering (0ms rollback) is active, 0 if host fallback, <0 on error
MGTM_API int32_t magatama_model_is_deltanet_pingpong(void* handle);

// Prefix state (DeltaNet SSM+Conv + Q8_64 KV cache) export / import for prompt prefix caching
MGTM_API size_t  magatama_model_prefix_state_bytes(void* handle, int32_t prefix_len);
MGTM_API int32_t magatama_model_export_prefix_state(void* handle, int32_t prefix_len, void* host_dst, size_t dst_bytes);
MGTM_API int32_t magatama_model_import_prefix_state(void* handle, int32_t prefix_len, const void* host_src, size_t src_bytes);

// Pre-capture & instantiate CUDA Graph instances for batch verification/prefill M in {1, 2, 4, 8, 16, 32, 64}.
// m_mask bitmask: bit0=M1, bit1=M2, bit2=M4, bit3=M8, bit4=M16, bit5=M32, bit6=M64 (0 => default {2,4,8,16} = 0x1E).
// logits_mask: bit0=want_logits(1), bit1=want_logits(0) (0 => default want_logits=1 only; M=32/64 always capture want_logits=0 only).
// prepare_spec_buffers: non-zero pre-allocates DeltaNet ping-pong/rollback buffers & captures rollback graph.
MGTM_API int32_t magatama_model_warmup_graphs(
    void* handle,
    int32_t m_mask,
    int32_t logits_mask,
    int32_t prepare_spec_buffers
);

// Hidden-state tap for MTP / DFlash / DSpark / DFly drafters
MGTM_API int32_t magatama_model_set_tap_layers(
    void* handle,
    const int32_t* layer_ids,
    int32_t num_taps
);
MGTM_API int32_t magatama_model_get_tapped_hidden(
    void* handle,
    float* out_host_f32,
    int32_t M
);

// Native CUDA MTP (Multi-Token Prediction) Drafter API
MGTM_API int32_t magatama_mtp_load(
    void* target_handle,
    const char* mtp_mgtm_path,
    int32_t max_ctx,
    void** out_mtp_handle
);
MGTM_API void magatama_mtp_free(void* mtp_handle);
MGTM_API int32_t magatama_mtp_reset(void* mtp_handle);
MGTM_API int32_t magatama_mtp_sync_kv_pos(void* mtp_handle, int32_t kv_len);
MGTM_API int32_t magatama_mtp_get_kv_pos(void* mtp_handle);
MGTM_API int32_t magatama_mtp_draft(
    void* target_handle,
    void* mtp_handle,
    int32_t last_token,
    int32_t pos,
    int32_t tap_row_idx,
    int32_t num_drafts,
    int32_t* out_draft_tokens,
    float* out_draft_margins,
    float* out_draft_ms
);

// Native CUDA DFlash (z-lab/Qwen3.5-9B-DFlash) parallel block-diffusion drafter
MGTM_API int32_t magatama_dflash_load(
    void* target_handle,
    const char* dflash_mgtm_path,
    int32_t max_ctx,
    void** out_dflash_handle
);
MGTM_API void magatama_dflash_free(void* dflash_handle);
MGTM_API int32_t magatama_dflash_reset(void* dflash_handle);
MGTM_API int32_t magatama_dflash_crop_kv(void* dflash_handle, int32_t new_kv_len);
MGTM_API int32_t magatama_dflash_get_kv_pos(void* dflash_handle);
MGTM_API int32_t magatama_dflash_ingest_ctx(
    void* target_handle,
    void* dflash_handle,
    int32_t num_tokens,
    int32_t pos0
);
MGTM_API int32_t magatama_dflash_draft(
    void* target_handle,
    void* dflash_handle,
    int32_t anchor_token,
    int32_t pos,
    int32_t block_size,
    int32_t* out_draft_tokens,
    float* out_draft_margins,
    float* out_draft_ms
);
MGTM_API int32_t magatama_dflash_warmup(
    void* target_handle,
    void* dflash_handle,
    int32_t has_margins
);
MGTM_API size_t  magatama_dflash_kv_bytes(void* dflash_handle, int32_t prefix_len);
MGTM_API int32_t magatama_dflash_export_kv(void* dflash_handle, int32_t prefix_len, void* host_dst, size_t dst_bytes);
MGTM_API int32_t magatama_dflash_import_kv(void* dflash_handle, int32_t prefix_len, const void* host_src, size_t src_bytes);

// Native CUDA EAGLE-3 Compatible Drafter (3-layer hidden tap + Top-K draft vocab + d2t)
MGTM_API int32_t magatama_eagle3_load(
    void* target_handle,
    const char* eagle3_mgtm_path,
    int32_t max_ctx,
    void** out_eagle3_handle
);
MGTM_API void magatama_eagle3_free(void* eagle3_handle);
MGTM_API int32_t magatama_eagle3_reset(void* eagle3_handle);
MGTM_API int32_t magatama_eagle3_sync_kv_pos(void* eagle3_handle, int32_t kv_len);
MGTM_API int32_t magatama_eagle3_get_kv_pos(void* eagle3_handle);
MGTM_API int32_t magatama_eagle3_get_info(
    void* eagle3_handle,
    int32_t* out_tap_layers_3,
    int32_t* out_draft_hidden,
    int32_t* out_draft_vocab,
    uint64_t* out_vram_bytes
);
MGTM_API int32_t magatama_eagle3_draft(
    void* target_handle,
    void* eagle3_handle,
    int32_t last_token,
    int32_t pos,
    int32_t tap_row_idx,
    int32_t num_drafts,
    int32_t* out_draft_tokens,
    float* out_draft_margins,
    float* out_draft_ms
);
MGTM_API int32_t magatama_eagle3_draft_tree(
    void* target_handle,
    void* eagle3_handle,
    int32_t last_token,
    int32_t pos,
    int32_t tap_row_idx,
    int32_t num_nodes,
    const int32_t* parent,
    const int32_t* depth,
    int32_t* out_tokens,
    float* out_draft_ms
);
MGTM_API int32_t magatama_eagle3_commit_tree_kv(
    void* eagle3_handle,
    int32_t base_kv_pos,
    const int32_t* accepted_nodes,
    int32_t num_accepted
);

#ifdef __cplusplus
}
#endif
