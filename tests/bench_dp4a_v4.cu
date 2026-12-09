// tests/bench_dp4a_v4.cu
// Multi-arch sm_61 (Pascal) / sm_75 (Turing) / sm_86+ __dp4a v4 Benchmark + Verification Gates

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "../kernels/gemm_dp4a_v4.cuh"

using namespace magatama;

#define CHECK_CUDA(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

static inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

template <QuantFmt FMT>
static void run_suite(int N, int K) {
    constexpr int G = (FMT == QuantFmt::Q2_DP4A) ? 64 : 128;
    constexpr int BITS = (FMT == QuantFmt::Q2_DP4A) ? 2 : (FMT == QuantFmt::Q3_DP4A ? 3 : 4);
    constexpr int BIAS = (1 << BITS) - 1;
    const char* name = (FMT == QuantFmt::Q2_DP4A) ? "Q2_DP4A" :
                       (FMT == QuantFmt::Q3_DP4A) ? "Q3_DP4A" : "Q4_DP4A";

    const int K_tiles = K / 512;
    const int n_words = N * K_tiles * 32;
    const int n_groups_per_row = K / G;

    uint32_t rng = 0x12345678u + BITS;
    std::vector<uint8_t>  h_q((size_t)N * K);
    std::vector<half>     h_scales((size_t)N * n_groups_per_row);
    for (int r = 0; r < N; ++r) {
        for (int g = 0; g < n_groups_per_row; ++g) {
            float s = 0.005f + 0.02f * ((xorshift32(rng) & 0xFFFF) / 65535.0f);
            h_scales[(size_t)r * n_groups_per_row + g] = __float2half(s);
        }
        for (int k = 0; k < K; ++k) {
            h_q[(size_t)r * K + k] = (uint8_t)(xorshift32(rng) & BIAS);
        }
    }

    std::vector<uint32_t> h_lo2(n_words, 0);
    std::vector<uint16_t> h_hi1(n_words, 0);
    std::vector<uint2>    h_q4(n_words, make_uint2(0, 0));

    for (int r = 0; r < N; ++r) {
        for (int kt = 0; kt < K_tiles; ++kt) {
            for (int lane = 0; lane < 32; ++lane) {
                int elem_idx = (r * K_tiles + kt) * 32 + lane;
                int k0 = kt * 512 + lane * 16;
                if constexpr (FMT == QuantFmt::Q2_DP4A) {
                    uint32_t p = 0;
                    for (int sub = 0; sub < 4; ++sub) {
                        for (int b = 0; b < 4; ++b) {
                            uint32_t qv = h_q[(size_t)r * K + k0 + sub * 4 + b] & 0x3u;
                            p |= qv << (b * 8 + sub * 2);
                        }
                    }
                    h_lo2[elem_idx] = p;
                } else if constexpr (FMT == QuantFmt::Q3_DP4A) {
                    uint32_t lo = 0;
                    uint16_t hi = 0;
                    for (int sub = 0; sub < 4; ++sub) {
                        for (int b = 0; b < 4; ++b) {
                            uint32_t qv = h_q[(size_t)r * K + k0 + sub * 4 + b] & 0x7u;
                            lo |= (qv & 0x3u) << (b * 8 + sub * 2);
                            hi |= (uint16_t)(((qv >> 2) & 0x1u) << (sub * 4 + b));
                        }
                    }
                    h_lo2[elem_idx] = lo;
                    h_hi1[elem_idx] = hi;
                } else {
                    uint32_t px = 0, py = 0;
                    for (int sub = 0; sub < 2; ++sub) {
                        for (int b = 0; b < 4; ++b) {
                            uint32_t qv0 = h_q[(size_t)r * K + k0 + sub * 4 + b] & 0xFu;
                            uint32_t qv1 = h_q[(size_t)r * K + k0 + (sub + 2) * 4 + b] & 0xFu;
                            px |= qv0 << (b * 8 + sub * 4);
                            py |= qv1 << (b * 8 + sub * 4);
                        }
                    }
                    h_q4[elem_idx] = make_uint2(px, py);
                }
            }
        }
    }

    const int MAX_M = 16;
    std::vector<int8_t> h_xq8((size_t)MAX_M * K);
    std::vector<float>  h_xs((size_t)MAX_M * n_groups_per_row);
    for (int m = 0; m < MAX_M; ++m) {
        for (int g = 0; g < n_groups_per_row; ++g) {
            h_xs[(size_t)m * n_groups_per_row + g] = 0.01f + 0.03f * ((xorshift32(rng) & 0xFFFF) / 65535.0f);
        }
        for (int k = 0; k < K; ++k) {
            h_xq8[(size_t)m * K + k] = (int8_t)((int)(xorshift32(rng) % 255) - 127);
        }
    }

    WeightView d_W{};
    if constexpr (FMT == QuantFmt::Q2_DP4A || FMT == QuantFmt::Q3_DP4A) {
        uint32_t* p = nullptr;
        CHECK_CUDA(cudaMalloc(&p, h_lo2.size() * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemcpy(p, h_lo2.data(), h_lo2.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        d_W.w_q2_or_lo2 = p;
    }
    if constexpr (FMT == QuantFmt::Q3_DP4A) {
        uint16_t* p = nullptr;
        CHECK_CUDA(cudaMalloc(&p, h_hi1.size() * sizeof(uint16_t)));
        CHECK_CUDA(cudaMemcpy(p, h_hi1.data(), h_hi1.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        d_W.w_q3_hi1 = p;
    }
    if constexpr (FMT == QuantFmt::Q4_DP4A) {
        uint2* p = nullptr;
        CHECK_CUDA(cudaMalloc(&p, h_q4.size() * sizeof(uint2)));
        CHECK_CUDA(cudaMemcpy(p, h_q4.data(), h_q4.size() * sizeof(uint2), cudaMemcpyHostToDevice));
        d_W.w_q4 = p;
    }
    half* d_s = nullptr;
    CHECK_CUDA(cudaMalloc(&d_s, h_scales.size() * sizeof(half)));
    CHECK_CUDA(cudaMemcpy(d_s, h_scales.data(), h_scales.size() * sizeof(half), cudaMemcpyHostToDevice));
    d_W.scales = d_s;

    int8_t* d_xq8 = nullptr;
    float*  d_xs  = nullptr;
    float*  d_y   = nullptr;
    CHECK_CUDA(cudaMalloc(&d_xq8, h_xq8.size()));
    CHECK_CUDA(cudaMalloc(&d_xs,  h_xs.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y,   (size_t)MAX_M * N * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_xq8, h_xq8.data(), h_xq8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xs,  h_xs.data(),  h_xs.size() * sizeof(float), cudaMemcpyHostToDevice));

    launch_gemm_dp4a_v4<FMT>(d_W, reinterpret_cast<const int4*>(d_xq8), d_xs, d_y, 1, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> y_m1(N);
    CHECK_CUDA(cudaMemcpy(y_m1.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost));

    double max_unit_err = 0.0;
    for (int r = 0; r < std::min(N, 256); ++r) {
        double ref = 0.0;
        for (int g = 0; g < n_groups_per_row; ++g) {
            double sw = __half2float(h_scales[(size_t)r * n_groups_per_row + g]);
            double sx = h_xs[g];
            int32_t dot = 0;
            for (int i = 0; i < G; ++i) {
                int k = g * G + i;
                int w = 2 * (int)h_q[(size_t)r * K + k] - BIAS;
                dot += w * (int)h_xq8[k];
            }
            ref += (double)dot * sw * sx;
        }
        max_unit_err = std::max(max_unit_err, std::abs((double)y_m1[r] - ref));
    }

    std::vector<float> y_m1_all((size_t)MAX_M * N);
    for (int m = 0; m < MAX_M; ++m) {
        launch_gemm_dp4a_v4<FMT>(
            d_W,
            reinterpret_cast<const int4*>(d_xq8 + (size_t)m * K),
            d_xs + (size_t)m * n_groups_per_row,
            d_y,
            1, N, K
        );
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(y_m1_all.data() + (size_t)m * N, d_y, N * sizeof(float), cudaMemcpyDeviceToHost));
    }

    printf("\n=== %s (N=%d, K=%d, G=%d) | unit_check max_err=%.3e (%s) ===\n",
           name, N, K, G, max_unit_err, (max_unit_err < 1e-3 ? "PASS" : "FAIL"));

    double weight_bytes = (double)N * (K / G) * (FMT == QuantFmt::Q2_DP4A ? 18.0 : (FMT == QuantFmt::Q3_DP4A ? 50.0 : 66.0));

    int Ms[] = {1, 2, 4, 8, 16};
    for (int M : Ms) {
        launch_gemm_dp4a_v4<FMT>(d_W, reinterpret_cast<const int4*>(d_xq8), d_xs, d_y, M, N, K);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> y_m((size_t)M * N);
        CHECK_CUDA(cudaMemcpy(y_m.data(), d_y, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
        float max_wdiff = 0.0f;
        for (size_t i = 0; i < (size_t)M * N; ++i) {
            max_wdiff = std::max(max_wdiff, std::fabs(y_m[i] - y_m1_all[i]));
        }

        cudaStream_t stream;
        CHECK_CUDA(cudaStreamCreate(&stream));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_gemm_dp4a_v4<FMT>(d_W, reinterpret_cast<const int4*>(d_xq8), d_xs, d_y, M, N, K, stream);
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));

        for (int i = 0; i < 50; ++i) CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        cudaEvent_t t0, t1;
        CHECK_CUDA(cudaEventCreate(&t0));
        CHECK_CUDA(cudaEventCreate(&t1));
        const int ITERS = 200;
        CHECK_CUDA(cudaEventRecord(t0, stream));
        for (int i = 0; i < ITERS; ++i) CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaEventRecord(t1, stream));
        CHECK_CUDA(cudaEventSynchronize(t1));

        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
        double avg_ms = ms / ITERS;
        double gbps = (weight_bytes / 1e9) / (avg_ms / 1e3);
        double tops = (2.0 * (double)M * (double)N * (double)K / 1e12) / (avg_ms / 1e3);

        printf("  M=%2d | %.4f ms (%.4f ms/tok) | %6.1f GB/s | %5.3f TOPS | width_diff=%.1e (%s)\n",
               M, avg_ms, avg_ms / M, gbps, tops, max_wdiff, (max_wdiff == 0.0f ? "EXACT" : "DIFF"));

        CHECK_CUDA(cudaEventDestroy(t0));
        CHECK_CUDA(cudaEventDestroy(t1));
        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(graph));
        CHECK_CUDA(cudaStreamDestroy(stream));
    }

    if (d_W.w_q2_or_lo2) cudaFree((void*)d_W.w_q2_or_lo2);
    if (d_W.w_q3_hi1)    cudaFree((void*)d_W.w_q3_hi1);
    if (d_W.w_q4)        cudaFree((void*)d_W.w_q4);
    cudaFree(d_s);
    cudaFree(d_xq8);
    cudaFree(d_xs);
    cudaFree(d_y);
}

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("Magatama v4 Benchmark on %s (sm_%d%d, %d SMs)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    const int N = 12288, K = 4096;
    run_suite<QuantFmt::Q2_DP4A>(N, K);
    run_suite<QuantFmt::Q3_DP4A>(N, K);
    run_suite<QuantFmt::Q4_DP4A>(N, K);
    return 0;
}
