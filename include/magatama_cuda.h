#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#ifdef MAGATAMA_CUDA_EXPORTS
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

#ifdef __cplusplus
}
#endif
