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

MGTM_API void magatama_model_free(void* handle);

MGTM_API int32_t magatama_model_reset(void* handle);

MGTM_API int32_t magatama_model_step(
    void* handle,
    int32_t token_id,
    int32_t pos,
    int32_t compute_logits,
    int32_t* out_next_token,
    float* out_step_ms
);

#ifdef __cplusplus
}
#endif
