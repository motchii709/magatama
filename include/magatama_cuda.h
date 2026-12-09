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

/* Runs real CUDA Graph __dp4a GEMM + real KV4 (512..262144 ctx) VRAM/Host-Pinned DMA benchmark */
MGTM_API int32_t magatama_run_bench(
    int32_t device_id,
    int32_t fmt,       /* 2=Q2_DP4A, 3=Q3_DP4A, 4=Q4_DP4A */
    int32_t M,         /* 1, 2, 4, 8, 16 */
    int32_t N,         /* e.g. 12288 */
    int32_t K,         /* e.g. 4096 */
    int32_t ctx_len,   /* user-selectable 512..262144 (64K-256K recommended for bench) */
    int32_t iters,
    MgtmBenchResult* out_result
);

#ifdef __cplusplus
}
#endif
