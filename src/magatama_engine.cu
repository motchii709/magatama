// src/magatama_engine.cu
// Magatama C99 ABI CUDA Runtime Engine (sm_61+ / sm_75+)
// Zero-spill gemm_dp4a_v4.cuh + real CUDA Graph & 64K/256K Tiered KV4 DMA benchmark.

#define MAGATAMA_CUDA_EXPORTS
#include "magatama_cuda.h"
#include "gemm_dp4a_v4.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <vector>

using namespace magatama;

static inline bool is_valid_gemm_m(int32_t M) {
    return (M == 1 || M == 2 || M == 4 || M == 8 || M == 16);
}

static inline bool is_valid_gemm_fmt(int32_t fmt) {
    return (fmt == 2 || fmt == 3 || fmt == 4);
}

static inline cudaError_t dispatch_gemm_v4(
    int32_t fmt, const WeightView& w,
    const int4* x_q8, const float* x_scales, float* y_out,
    int32_t M, int32_t N, int32_t K, cudaStream_t stream)
{
    static constexpr int32_t K_PER_TILE = 512;
    if (!is_valid_gemm_fmt(fmt) || !is_valid_gemm_m(M) || N <= 0 || K < K_PER_TILE || (K % K_PER_TILE) != 0) {
        return cudaErrorInvalidValue;
    }
    if (!w.scales || !x_q8 || !x_scales || !y_out) {
        return cudaErrorInvalidValue;
    }
    if (fmt == 2) {
        if (!w.w_q2_or_lo2) return cudaErrorInvalidValue;
        launch_gemm_dp4a_v4<QuantFmt::Q2_DP4A>(w, x_q8, x_scales, y_out, M, N, K, stream);
    } else if (fmt == 3) {
        if (!w.w_q2_or_lo2 || !w.w_q3_hi1) return cudaErrorInvalidValue;
        launch_gemm_dp4a_v4<QuantFmt::Q3_DP4A>(w, x_q8, x_scales, y_out, M, N, K, stream);
    } else {
        if (!w.w_q4) return cudaErrorInvalidValue;
        launch_gemm_dp4a_v4<QuantFmt::Q4_DP4A>(w, x_q8, x_scales, y_out, M, N, K, stream);
    }
    return cudaGetLastError();
}

extern "C" {

MGTM_API int32_t magatama_get_abi_version(void) {
    return MGTM_CUDA_ABI_VERSION;
}

MGTM_API void magatama_get_struct_sizes(size_t* out_device_info_bytes, size_t* out_bench_result_bytes) {
    if (out_device_info_bytes) *out_device_info_bytes = sizeof(MgtmDeviceInfo);
    if (out_bench_result_bytes) *out_bench_result_bytes = sizeof(MgtmBenchResult);
}

MGTM_API int32_t magatama_get_device_info(int32_t device_id, MgtmDeviceInfo* out_info) {
    if (!out_info) return -1;
    memset(out_info, 0, sizeof(*out_info));
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int32_t)err;
    cudaDeviceProp prop{};
    err = cudaGetDeviceProperties(&prop, device_id);
    if (err != cudaSuccess) return (int32_t)err;
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    snprintf(out_info->name, sizeof(out_info->name), "%s", prop.name);
    out_info->sm_major = prop.major;
    out_info->sm_minor = prop.minor;
    out_info->multi_processor_count = prop.multiProcessorCount;
    out_info->total_vram_bytes = (uint64_t)total_b;
    out_info->free_vram_bytes = (uint64_t)free_b;
    return 0;
}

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
    void* cuda_stream)
{
    WeightView w{};
    w.w_q2_or_lo2 = (const uint32_t*)w_q2_or_lo2;
    w.w_q3_hi1 = (const uint16_t*)w_q3_hi1;
    w.w_q4 = (const uint2*)w_q4;
    w.scales = (const half*)scales_fp16;
    return (int32_t)dispatch_gemm_v4(fmt, w, (const int4*)x_q8, x_scales, y_out, M, N, K, (cudaStream_t)cuda_stream);
}

MGTM_API int32_t magatama_run_bench(
    int32_t device_id,
    int32_t fmt,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t ctx_len,
    int32_t iters,
    MgtmBenchResult* out_result)
{
    static constexpr int32_t K_PER_TILE = 512;
    if (!out_result || !is_valid_gemm_fmt(fmt) || !is_valid_gemm_m(M) ||
        N <= 0 || K < K_PER_TILE || (K % K_PER_TILE) != 0 ||
        ctx_len < 512 || ctx_len > 262144) {
        return -1;
    }
    memset(out_result, 0, sizeof(*out_result));
    if (iters < 10) iters = 50;
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return (int32_t)err;

    const int G = (fmt == 2) ? 64 : 128;
    const size_t n_groups = (size_t)N * (K / G);
    const size_t q2_bytes = (fmt == 2) ? ((size_t)N * (K / 16) * 4) : 0;
    const size_t q3_lo_bytes = (fmt == 3) ? ((size_t)N * (K / 16) * 4) : 0;
    const size_t q3_hi_bytes = (fmt == 3) ? ((size_t)N * (K / 32) * 4) : 0;
    const size_t q4_bytes = (fmt == 4) ? ((size_t)N * (K / 8) * 4) : 0;
    const size_t sc_bytes = n_groups * sizeof(half);
    const size_t w_total_bytes = q2_bytes + q3_lo_bytes + q3_hi_bytes + q4_bytes + sc_bytes;

    void *d_w1 = nullptr, *d_w2 = nullptr, *d_sc = nullptr;
    int4* d_x = nullptr;
    float *d_xsc = nullptr, *d_y = nullptr, *d_y1 = nullptr;
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t instance = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;

    auto cleanup = [&]() {
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        if (instance) cudaGraphExecDestroy(instance);
        if (graph) cudaGraphDestroy(graph);
        if (stream) cudaStreamDestroy(stream);
        if (d_w1) cudaFree(d_w1);
        if (d_w2) cudaFree(d_w2);
        if (d_sc) cudaFree(d_sc);
        if (d_x) cudaFree(d_x);
        if (d_xsc) cudaFree(d_xsc);
        if (d_y) cudaFree(d_y);
        if (d_y1) cudaFree(d_y1);
    };
    auto fail = [&](cudaError_t e) -> int32_t {
        cleanup();
        return (e != cudaSuccess) ? (int32_t)e : -2;
    };

    const size_t xsc_count = (size_t)M * (size_t)(K / G);
    const size_t w1_sz = (fmt == 2) ? q2_bytes : ((fmt == 3) ? q3_lo_bytes : q4_bytes);
    if ((err = cudaMalloc(&d_w1, w1_sz)) != cudaSuccess) return fail(err);
    if (fmt == 3 && (err = cudaMalloc(&d_w2, q3_hi_bytes)) != cudaSuccess) return fail(err);
    if ((err = cudaMalloc(&d_sc, sc_bytes)) != cudaSuccess) return fail(err);
    if ((err = cudaMalloc(&d_x, (size_t)M * K)) != cudaSuccess) return fail(err);
    if ((err = cudaMalloc(&d_xsc, xsc_count * sizeof(float))) != cudaSuccess) return fail(err);
    if ((err = cudaMalloc(&d_y, (size_t)M * N * sizeof(float))) != cudaSuccess) return fail(err);
    if ((err = cudaMalloc(&d_y1, (size_t)N * sizeof(float))) != cudaSuccess) return fail(err);

    if ((err = cudaMemset(d_w1, 0x55, w1_sz)) != cudaSuccess) return fail(err);
    if (d_w2 && (err = cudaMemset(d_w2, 0x33, q3_hi_bytes)) != cudaSuccess) return fail(err);
    if ((err = cudaMemset(d_sc, 0x3C, sc_bytes)) != cudaSuccess) return fail(err);
    if ((err = cudaMemset(d_x, 0x05, (size_t)M * K)) != cudaSuccess) return fail(err);
    std::vector<float> h_xsc(xsc_count, 0.01f);
    if ((err = cudaMemcpy(d_xsc, h_xsc.data(), xsc_count * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return fail(err);

    WeightView w{};
    w.w_q2_or_lo2 = (const uint32_t*)d_w1;
    w.w_q3_hi1 = (const uint16_t*)d_w2;
    w.w_q4 = (const uint2*)d_w1;
    w.scales = (const half*)d_sc;

    if ((err = cudaStreamCreate(&stream)) != cudaSuccess) return fail(err);

    // 1) Width-invariance check (M vs M=1)
    if ((err = dispatch_gemm_v4(fmt, w, d_x, d_xsc, d_y, M, N, K, stream)) != cudaSuccess) return fail(err);
    if ((err = dispatch_gemm_v4(fmt, w, d_x, d_xsc, d_y1, 1, N, K, stream)) != cudaSuccess) return fail(err);
    if ((err = cudaStreamSynchronize(stream)) != cudaSuccess) return fail(err);
    std::vector<float> h_ym(N), h_y1(N);
    if ((err = cudaMemcpy(h_ym.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost)) != cudaSuccess) return fail(err);
    if ((err = cudaMemcpy(h_y1.data(), d_y1, N * sizeof(float), cudaMemcpyDeviceToHost)) != cudaSuccess) return fail(err);
    float max_diff = 0.0f;
    for (int i = 0; i < N; ++i) {
        float d = fabsf(h_ym[i] - h_y1[i]);
        if (d > max_diff) max_diff = d;
    }

    // 2) CUDA Graph GEMM timing
    if ((err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal)) != cudaSuccess) return fail(err);
    if ((err = dispatch_gemm_v4(fmt, w, d_x, d_xsc, d_y, M, N, K, stream)) != cudaSuccess) {
        cudaStreamEndCapture(stream, &graph);
        return fail(err);
    }
    if ((err = cudaStreamEndCapture(stream, &graph)) != cudaSuccess) return fail(err);
    if ((err = cudaGraphInstantiate(&instance, graph, nullptr, nullptr, 0)) != cudaSuccess) return fail(err);

    for (int i = 0; i < 10; ++i) {
        if ((err = cudaGraphLaunch(instance, stream)) != cudaSuccess) return fail(err);
    }
    if ((err = cudaStreamSynchronize(stream)) != cudaSuccess) return fail(err);

    if ((err = cudaEventCreate(&ev0)) != cudaSuccess) return fail(err);
    if ((err = cudaEventCreate(&ev1)) != cudaSuccess) return fail(err);
    if ((err = cudaEventRecord(ev0, stream)) != cudaSuccess) return fail(err);
    for (int i = 0; i < iters; ++i) {
        if ((err = cudaGraphLaunch(instance, stream)) != cudaSuccess) return fail(err);
    }
    if ((err = cudaEventRecord(ev1, stream)) != cudaSuccess) return fail(err);
    if ((err = cudaEventSynchronize(ev1)) != cudaSuccess) return fail(err);
    float total_ms = 0.0f;
    if ((err = cudaEventElapsedTime(&total_ms, ev0, ev1)) != cudaSuccess) return fail(err);

    // 3) Real KV4 context & Tiered Host-Pinned DMA prefetch benchmark (Qwen3.5-9B: 8 Full-Attn layers, 9.0 KiB/tok)
    const uint64_t kv4_total = (uint64_t)ctx_len * 9216ULL;
    const uint64_t vram_hot_cap = 576ULL * 1024ULL * 1024ULL; // 64K fits 100% in 4GB VRAM alongside 2.60 GiB weights
    const bool tiered = (kv4_total > vram_hot_cap);
    const uint64_t kv_vram = tiered ? vram_hot_cap : kv4_total;
    const uint64_t kv_host = tiered ? (kv4_total - vram_hot_cap) : 0ULL;

    double dma_gbps = 0.0;
    double prefetch_ms_per_layer = 0.0;
    if (tiered) {
        const size_t layer_cold_bytes = (size_t)(kv_host / 8ULL);
        const size_t probe_bytes = (layer_cold_bytes > 64ULL * 1024ULL * 1024ULL) ? (64ULL * 1024ULL * 1024ULL) : layer_cold_bytes;
        void* h_pinned = nullptr;
        void* d_staging = nullptr;
        if (cudaHostAlloc(&h_pinned, probe_bytes, cudaHostAllocDefault) == cudaSuccess &&
            cudaMalloc(&d_staging, probe_bytes) == cudaSuccess) {
            memset(h_pinned, 0x11, probe_bytes);
            cudaMemcpyAsync(d_staging, h_pinned, probe_bytes, cudaMemcpyHostToDevice, stream);
            cudaStreamSynchronize(stream);
            cudaEventRecord(ev0, stream);
            for (int i = 0; i < 8; ++i) {
                cudaMemcpyAsync(d_staging, h_pinned, probe_bytes, cudaMemcpyHostToDevice, stream);
            }
            cudaEventRecord(ev1, stream);
            cudaEventSynchronize(ev1);
            float dma_ms = 0.0f;
            cudaEventElapsedTime(&dma_ms, ev0, ev1);
            if (dma_ms > 0.0f) {
                dma_gbps = ((double)probe_bytes * 8.0 / 1e9) / (dma_ms / 1e3);
                prefetch_ms_per_layer = ((double)layer_cold_bytes / 1e9) / dma_gbps * 1e3;
            }
            cudaFree(d_staging);
            cudaFreeHost(h_pinned);
        }
    }

    const double ms_iter = (double)total_ms / (double)iters;
    out_result->ms_per_iter = ms_iter;
    out_result->ms_per_token = ms_iter / (double)M;
    out_result->effective_bw_gbps = ((double)w_total_bytes / 1e9) / (ms_iter / 1e3);
    out_result->tops = (2.0 * (double)M * (double)N * (double)K / 1e12) / (ms_iter / 1e3);
    out_result->max_width_diff = max_diff;
    out_result->kv4_total_bytes = kv4_total;
    out_result->kv4_vram_bytes = kv_vram;
    out_result->kv4_host_pinned_bytes = kv_host;
    out_result->kv_dma_gbps = dma_gbps;
    out_result->kv_prefetch_ms_per_layer = prefetch_ms_per_layer;
    out_result->ctx_len = ctx_len;
    out_result->tiered_kv_active = tiered ? 1 : 0;

    cleanup();
    return 0;
}

} // extern "C"
