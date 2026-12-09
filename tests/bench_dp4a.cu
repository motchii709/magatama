// Phase 0 Microbenchmark & Verifier for GTX 1650 (sm_75, No Tensor Cores)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err));                                 \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

template <int M_TOKENS>
__global__ void gemm_q2_sm75_kernel(
    const uint4* __restrict__ qdata,
    const half* __restrict__ w_scales,
    const int* __restrict__ xq_packed,
    const half* __restrict__ x_scales,
    const int* __restrict__ x_sums,
    float* __restrict__ y_out,
    int N,
    int num_groups
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= N) return;

    const int row_base = warp_id * num_groups;
    const int x_row_stride_int = num_groups * 16;

    float sum[M_TOKENS];
    #pragma unroll
    for (int m = 0; m < M_TOKENS; ++m) sum[m] = 0.0f;

    for (int g = lane; g < num_groups; g += 32) {
        const uint4 w4 = qdata[row_base + g];
        const float ws = __half2float(w_scales[row_base + g]);
        const uint32_t w0 = w4.x, w1 = w4.y, w2 = w4.z, w3 = w4.w;

        #pragma unroll
        for (int m = 0; m < M_TOKENS; ++m) {
            const int* xp = xq_packed + m * x_row_stride_int + g * 16;
            int acc = 0;
            acc = __dp4a((int)((w0      ) & 0x03030303u), xp[0],  acc);
            acc = __dp4a((int)((w0 >> 2 ) & 0x03030303u), xp[1],  acc);
            acc = __dp4a((int)((w0 >> 4 ) & 0x03030303u), xp[2],  acc);
            acc = __dp4a((int)((w0 >> 6 ) & 0x03030303u), xp[3],  acc);
            acc = __dp4a((int)((w1      ) & 0x03030303u), xp[4],  acc);
            acc = __dp4a((int)((w1 >> 2 ) & 0x03030303u), xp[5],  acc);
            acc = __dp4a((int)((w1 >> 4 ) & 0x03030303u), xp[6],  acc);
            acc = __dp4a((int)((w1 >> 6 ) & 0x03030303u), xp[7],  acc);
            acc = __dp4a((int)((w2      ) & 0x03030303u), xp[8],  acc);
            acc = __dp4a((int)((w2 >> 2 ) & 0x03030303u), xp[9],  acc);
            acc = __dp4a((int)((w2 >> 4 ) & 0x03030303u), xp[10], acc);
            acc = __dp4a((int)((w2 >> 6 ) & 0x03030303u), xp[11], acc);
            acc = __dp4a((int)((w3      ) & 0x03030303u), xp[12], acc);
            acc = __dp4a((int)((w3 >> 2 ) & 0x03030303u), xp[13], acc);
            acc = __dp4a((int)((w3 >> 4 ) & 0x03030303u), xp[14], acc);
            acc = __dp4a((int)((w3 >> 6 ) & 0x03030303u), xp[15], acc);
            const float xs = __half2float(x_scales[m * num_groups + g]);
            const int xsum = x_sums[m * num_groups + g];
            sum[m] += (ws * xs) * static_cast<float>(2 * acc - 3 * xsum);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TOKENS; ++m) {
        float v = sum[m];
        v += __shfl_down_sync(0xffffffffu, v, 16);
        v += __shfl_down_sync(0xffffffffu, v, 8);
        v += __shfl_down_sync(0xffffffffu, v, 4);
        v += __shfl_down_sync(0xffffffffu, v, 2);
        v += __shfl_down_sync(0xffffffffu, v, 1);
        if (lane == 0) y_out[m * N + warp_id] = v;
    }
}

template <int M_TOKENS>
__global__ void gemm_q3_sm75_kernel(
    const uint4* __restrict__ qlo,
    const uint4* __restrict__ qhi,
    const half* __restrict__ w_scales,
    const int* __restrict__ xq_packed,
    const half* __restrict__ x_scales,
    const int* __restrict__ x_sums,
    float* __restrict__ y_out,
    int N,
    int num_groups
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= N) return;

    const int row_base = warp_id * num_groups;
    const int x_row_stride_int = num_groups * 32;

    float sum[M_TOKENS];
    #pragma unroll
    for (int m = 0; m < M_TOKENS; ++m) sum[m] = 0.0f;

    for (int g = lane; g < num_groups; g += 32) {
        const uint4 lo_a = qlo[(row_base + g) * 2 + 0];
        const uint4 lo_b = qlo[(row_base + g) * 2 + 1];
        const uint4 hi4  = qhi[row_base + g];
        const float ws   = __half2float(w_scales[row_base + g]);
        const uint32_t lo_words[8] = { lo_a.x, lo_a.y, lo_a.z, lo_a.w, lo_b.x, lo_b.y, lo_b.z, lo_b.w };
        const uint32_t hi_words[4] = { hi4.x, hi4.y, hi4.z, hi4.w };

        #pragma unroll
        for (int m = 0; m < M_TOKENS; ++m) {
            const int* xp = xq_packed + m * x_row_stride_int + g * 32;
            int acc = 0;
            #pragma unroll
            for (int hw = 0; hw < 4; ++hw) {
                const uint32_t h = hi_words[hw];
                const uint32_t l0 = lo_words[hw * 2 + 0];
                const uint32_t l1 = lo_words[hw * 2 + 1];
                acc = __dp4a((int)(((l0      ) & 0x03030303u) | (((h      ) & 0x01010101u) << 2)), xp[hw * 8 + 0], acc);
                acc = __dp4a((int)(((l0 >> 2 ) & 0x03030303u) | (((h >> 1 ) & 0x01010101u) << 2)), xp[hw * 8 + 1], acc);
                acc = __dp4a((int)(((l0 >> 4 ) & 0x03030303u) | (((h >> 2 ) & 0x01010101u) << 2)), xp[hw * 8 + 2], acc);
                acc = __dp4a((int)(((l0 >> 6 ) & 0x03030303u) | (((h >> 3 ) & 0x01010101u) << 2)), xp[hw * 8 + 3], acc);
                acc = __dp4a((int)(((l1      ) & 0x03030303u) | (((h >> 4 ) & 0x01010101u) << 2)), xp[hw * 8 + 4], acc);
                acc = __dp4a((int)(((l1 >> 2 ) & 0x03030303u) | (((h >> 5 ) & 0x01010101u) << 2)), xp[hw * 8 + 5], acc);
                acc = __dp4a((int)(((l1 >> 4 ) & 0x03030303u) | (((h >> 6 ) & 0x01010101u) << 2)), xp[hw * 8 + 6], acc);
                acc = __dp4a((int)(((l1 >> 6 ) & 0x03030303u) | (((h >> 7 ) & 0x01010101u) << 2)), xp[hw * 8 + 7], acc);
            }
            const float xs = __half2float(x_scales[m * num_groups + g]);
            const int xsum = x_sums[m * num_groups + g];
            sum[m] += (ws * xs) * static_cast<float>(2 * acc - 7 * xsum);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TOKENS; ++m) {
        float v = sum[m];
        v += __shfl_down_sync(0xffffffffu, v, 16);
        v += __shfl_down_sync(0xffffffffu, v, 8);
        v += __shfl_down_sync(0xffffffffu, v, 4);
        v += __shfl_down_sync(0xffffffffu, v, 2);
        v += __shfl_down_sync(0xffffffffu, v, 1);
        if (lane == 0) y_out[m * N + warp_id] = v;
    }
}

static float rand_uniform(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return (static_cast<float>(state & 0x00ffffffu) / 16777216.0f) * 2.0f - 1.0f;
}

template <int M_TOKENS>
void bench_q2_width(
    const uint4* d_qdata, const half* d_ws,
    const int* d_xq, const half* d_xs, const int* d_xsum,
    float* d_y, int N, int K,
    const std::vector<float>& y_m1_ref,
    int iters
) {
    const int num_groups = K / 64;
    const int threads = 128;
    const int blocks = (N + 3) / 4;

    gemm_q2_sm75_kernel<M_TOKENS><<<blocks, threads>>>(d_qdata, d_ws, d_xq, d_xs, d_xsum, d_y, N, num_groups);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_y(M_TOKENS * N);
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_width_diff = 0.0f;
    for (int n = 0; n < N; ++n) max_width_diff = fmaxf(max_width_diff, fabsf(h_y[n] - y_m1_ref[n]));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i)
        gemm_q2_sm75_kernel<M_TOKENS><<<blocks, threads>>>(d_qdata, d_ws, d_xq, d_xs, d_xsum, d_y, N, num_groups);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_direct = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_direct, ev0, ev1));
    ms_direct /= iters;

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaGraph_t graph;
    cudaGraphExec_t instance;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    gemm_q2_sm75_kernel<M_TOKENS><<<blocks, threads, 0, stream>>>(d_qdata, d_ws, d_xq, d_xs, d_xsum, d_y, N, num_groups);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&instance, graph, nullptr, nullptr, 0));

    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(instance, stream));
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_graph = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_graph, ev0, ev1));
    ms_graph /= iters;

    const double weight_bytes = static_cast<double>(N) * num_groups * (16.0 + 2.0);
    const double gbps_graph = (weight_bytes / (ms_graph * 1e-3)) / 1e9;
    printf("  Q2_SM75 | M=%2d | direct=%.4f ms | graph=%.4f ms | eff_BW=%.1f GB/s | ms/tok=%.4f | width_diff=%.1e\n",
           M_TOKENS, ms_direct, ms_graph, gbps_graph, ms_graph / M_TOKENS, max_width_diff);

    CUDA_CHECK(cudaGraphExecDestroy(instance));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
}

template <int M_TOKENS>
void bench_q3_width(
    const uint4* d_qlo, const uint4* d_qhi, const half* d_ws,
    const int* d_xq, const half* d_xs, const int* d_xsum,
    float* d_y, int N, int K,
    const std::vector<float>& y_m1_ref,
    int iters
) {
    const int num_groups = K / 128;
    const int threads = 128;
    const int blocks = (N + 3) / 4;

    gemm_q3_sm75_kernel<M_TOKENS><<<blocks, threads>>>(d_qlo, d_qhi, d_ws, d_xq, d_xs, d_xsum, d_y, N, num_groups);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_y(M_TOKENS * N);
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_width_diff = 0.0f;
    for (int n = 0; n < N; ++n) max_width_diff = fmaxf(max_width_diff, fabsf(h_y[n] - y_m1_ref[n]));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i)
        gemm_q3_sm75_kernel<M_TOKENS><<<blocks, threads>>>(d_qlo, d_qhi, d_ws, d_xq, d_xs, d_xsum, d_y, N, num_groups);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_direct = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_direct, ev0, ev1));
    ms_direct /= iters;

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaGraph_t graph;
    cudaGraphExec_t instance;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    gemm_q3_sm75_kernel<M_TOKENS><<<blocks, threads, 0, stream>>>(d_qlo, d_qhi, d_ws, d_xq, d_xs, d_xsum, d_y, N, num_groups);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&instance, graph, nullptr, nullptr, 0));

    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(instance, stream));
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_graph = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_graph, ev0, ev1));
    ms_graph /= iters;

    const double weight_bytes = static_cast<double>(N) * num_groups * (32.0 + 16.0 + 2.0);
    const double gbps_graph = (weight_bytes / (ms_graph * 1e-3)) / 1e9;
    printf("  Q3_SM75 | M=%2d | direct=%.4f ms | graph=%.4f ms | eff_BW=%.1f GB/s | ms/tok=%.4f | width_diff=%.1e\n",
           M_TOKENS, ms_direct, ms_graph, gbps_graph, ms_graph / M_TOKENS, max_width_diff);

    CUDA_CHECK(cudaGraphExecDestroy(instance));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (sm_%d%d, VRAM=%.0f MiB, SMs=%d)\n",
           prop.name, prop.major, prop.minor,
           prop.totalGlobalMem / (1024.0 * 1024.0), prop.multiProcessorCount);

    const int N = 12288, K = 4096, M_MAX = 16, ITERS = 200;
    printf("Matrix shape: N=%d, K=%d (Qwen3.5-9B FFN projection)\n\n", N, K);

    uint32_t rng = 1234567u;
    std::vector<float> h_w(static_cast<size_t>(N) * K);
    std::vector<float> h_x(static_cast<size_t>(M_MAX) * K);
    for (auto& v : h_w) v = rand_uniform(rng) * 0.05f;
    for (auto& v : h_x) v = rand_uniform(rng);

    // ---- Q2_SM75 ----
    const int G2 = K / 64;
    std::vector<uint4> h_q2(static_cast<size_t>(N) * G2);
    std::vector<half> h_ws2(static_cast<size_t>(N) * G2);
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < G2; ++g) {
            const float* wp = &h_w[static_cast<size_t>(n) * K + g * 64];
            float ma = 0.0f;
            for (int i = 0; i < 64; ++i) ma = fmaxf(ma, fabsf(wp[i]));
            float s = (ma > 0.0f) ? (ma / 3.0f) : 1.0f;
            h_ws2[n * G2 + g] = __float2half(s);
            float inv_s = 1.0f / __half2float(h_ws2[n * G2 + g]);
            uint32_t words[4] = {0, 0, 0, 0};
            for (int w_idx = 0; w_idx < 4; ++w_idx)
                for (int slot = 0; slot < 4; ++slot)
                    for (int b = 0; b < 4; ++b) {
                        int idx = w_idx * 16 + slot * 4 + b;
                        int q = static_cast<int>(lrintf((wp[idx] * inv_s + 3.0f) * 0.5f));
                        q = q < 0 ? 0 : (q > 3 ? 3 : q);
                        words[w_idx] |= static_cast<uint32_t>(q) << (b * 8 + slot * 2);
                    }
            h_q2[n * G2 + g] = make_uint4(words[0], words[1], words[2], words[3]);
        }
    }

    std::vector<int> h_xq2(M_MAX * (K / 4), 0);
    std::vector<half> h_xs2(M_MAX * G2);
    std::vector<int> h_xsum2(M_MAX * G2, 0);
    for (int m = 0; m < M_MAX; ++m) {
        for (int g = 0; g < G2; ++g) {
            const float* xp = &h_x[m * K + g * 64];
            float ma = 0.0f;
            for (int i = 0; i < 64; ++i) ma = fmaxf(ma, fabsf(xp[i]));
            float s = (ma > 0.0f) ? (ma / 127.0f) : 1.0f;
            h_xs2[m * G2 + g] = __float2half(s);
            float inv_s = 1.0f / __half2float(h_xs2[m * G2 + g]);
            int gsum = 0;
            for (int i4 = 0; i4 < 16; ++i4) {
                uint32_t packed = 0;
                for (int b = 0; b < 4; ++b) {
                    int q = static_cast<int>(lrintf(xp[i4 * 4 + b] * inv_s));
                    q = q < -127 ? -127 : (q > 127 ? 127 : q);
                    gsum += q;
                    packed |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (b * 8);
                }
                h_xq2[m * (K / 4) + g * 16 + i4] = static_cast<int>(packed);
            }
            h_xsum2[m * G2 + g] = gsum;
        }
    }

    std::vector<float> cpu_ref2(16, 0.0f);
    for (int n = 0; n < 16; ++n) {
        float acc_f = 0.0f;
        for (int g = 0; g < G2; ++g) {
            uint4 w4 = h_q2[n * G2 + g];
            uint32_t ws_arr[4] = {w4.x, w4.y, w4.z, w4.w};
            int dot = 0;
            for (int wi = 0; wi < 4; ++wi)
                for (int slot = 0; slot < 4; ++slot) {
                    uint32_t qw = (ws_arr[wi] >> (slot * 2)) & 0x03030303u;
                    uint32_t xw = static_cast<uint32_t>(h_xq2[g * 16 + wi * 4 + slot]);
                    for (int b = 0; b < 4; ++b) {
                        int qv = (qw >> (b * 8)) & 0x3;
                        int xv = static_cast<int8_t>((xw >> (b * 8)) & 0xff);
                        dot += (2 * qv - 3) * xv;
                    }
                }
            acc_f += __half2float(h_ws2[n * G2 + g]) * __half2float(h_xs2[g]) * static_cast<float>(dot);
        }
        cpu_ref2[n] = acc_f;
    }

    uint4* d_q2; half* d_ws2; int* d_xq2; half* d_xs2; int* d_xsum2; float* d_y;
    CUDA_CHECK(cudaMalloc(&d_q2, h_q2.size() * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_ws2, h_ws2.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_xq2, h_xq2.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_xs2, h_xs2.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_xsum2, h_xsum2.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_y, M_MAX * N * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_q2, h_q2.data(), h_q2.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ws2, h_ws2.data(), h_ws2.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xq2, h_xq2.data(), h_xq2.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xs2, h_xs2.data(), h_xs2.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xsum2, h_xsum2.data(), h_xsum2.size() * sizeof(int), cudaMemcpyHostToDevice));

    gemm_q2_sm75_kernel<1><<<(N + 3) / 4, 128>>>(d_q2, d_ws2, d_xq2, d_xs2, d_xsum2, d_y, N, G2);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> y2_m1(N);
    CUDA_CHECK(cudaMemcpy(y2_m1.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost));
    float max_cpu_err2 = 0.0f;
    for (int n = 0; n < 16; ++n) max_cpu_err2 = fmaxf(max_cpu_err2, fabsf(y2_m1[n] - cpu_ref2[n]));
    printf("[Q2_SM75 unit_check] max_err_vs_cpu_fp32 = %.2e (%s)\n",
           max_cpu_err2, max_cpu_err2 < 1e-4f ? "PASS" : "FAIL");

    bench_q2_width<1>(d_q2, d_ws2, d_xq2, d_xs2, d_xsum2, d_y, N, K, y2_m1, ITERS);
    bench_q2_width<2>(d_q2, d_ws2, d_xq2, d_xs2, d_xsum2, d_y, N, K, y2_m1, ITERS);
    bench_q2_width<4>(d_q2, d_ws2, d_xq2, d_xs2, d_xsum2, d_y, N, K, y2_m1, ITERS);
    bench_q2_width<8>(d_q2, d_ws2, d_xq2, d_xs2, d_xsum2, d_y, N, K, y2_m1, ITERS);
    bench_q2_width<16>(d_q2, d_ws2, d_xq2, d_xs2, d_xsum2, d_y, N, K, y2_m1, ITERS);

    // ---- Q3_SM75 ----
    const int G3 = K / 128;
    std::vector<uint4> h_qlo3(static_cast<size_t>(N) * G3 * 2);
    std::vector<uint4> h_qhi3(static_cast<size_t>(N) * G3);
    std::vector<half> h_ws3(static_cast<size_t>(N) * G3);
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < G3; ++g) {
            const float* wp = &h_w[static_cast<size_t>(n) * K + g * 128];
            float ma = 0.0f;
            for (int i = 0; i < 128; ++i) ma = fmaxf(ma, fabsf(wp[i]));
            float s = (ma > 0.0f) ? (ma / 7.0f) : 1.0f;
            h_ws3[n * G3 + g] = __float2half(s);
            float inv_s = 1.0f / __half2float(h_ws3[n * G3 + g]);
            uint32_t lo_w[8] = {0}, hi_w[4] = {0};
            for (int hw = 0; hw < 4; ++hw)
                for (int slot = 0; slot < 8; ++slot)
                    for (int b = 0; b < 4; ++b) {
                        int idx = hw * 32 + slot * 4 + b;
                        int q = static_cast<int>(lrintf((wp[idx] * inv_s + 7.0f) * 0.5f));
                        q = q < 0 ? 0 : (q > 7 ? 7 : q);
                        lo_w[hw * 2 + (slot >> 2)] |= static_cast<uint32_t>(q & 3) << (b * 8 + (slot & 3) * 2);
                        hi_w[hw] |= static_cast<uint32_t>((q >> 2) & 1) << (b * 8 + slot);
                    }
            h_qlo3[(n * G3 + g) * 2 + 0] = make_uint4(lo_w[0], lo_w[1], lo_w[2], lo_w[3]);
            h_qlo3[(n * G3 + g) * 2 + 1] = make_uint4(lo_w[4], lo_w[5], lo_w[6], lo_w[7]);
            h_qhi3[n * G3 + g] = make_uint4(hi_w[0], hi_w[1], hi_w[2], hi_w[3]);
        }
    }

    std::vector<int> h_xq3(M_MAX * (K / 4), 0);
    std::vector<half> h_xs3(M_MAX * G3);
    std::vector<int> h_xsum3(M_MAX * G3, 0);
    for (int m = 0; m < M_MAX; ++m) {
        for (int g = 0; g < G3; ++g) {
            const float* xp = &h_x[m * K + g * 128];
            float ma = 0.0f;
            for (int i = 0; i < 128; ++i) ma = fmaxf(ma, fabsf(xp[i]));
            float s = (ma > 0.0f) ? (ma / 127.0f) : 1.0f;
            h_xs3[m * G3 + g] = __float2half(s);
            float inv_s = 1.0f / __half2float(h_xs3[m * G3 + g]);
            int gsum = 0;
            for (int i4 = 0; i4 < 32; ++i4) {
                uint32_t packed = 0;
                for (int b = 0; b < 4; ++b) {
                    int q = static_cast<int>(lrintf(xp[i4 * 4 + b] * inv_s));
                    q = q < -127 ? -127 : (q > 127 ? 127 : q);
                    gsum += q;
                    packed |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (b * 8);
                }
                h_xq3[m * (K / 4) + g * 32 + i4] = static_cast<int>(packed);
            }
            h_xsum3[m * G3 + g] = gsum;
        }
    }

    uint4 *d_qlo3, *d_qhi3; half* d_ws3; int* d_xq3; half* d_xs3; int* d_xsum3;
    CUDA_CHECK(cudaMalloc(&d_qlo3, h_qlo3.size() * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_qhi3, h_qhi3.size() * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_ws3, h_ws3.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_xq3, h_xq3.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_xs3, h_xs3.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_xsum3, h_xsum3.size() * sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_qlo3, h_qlo3.data(), h_qlo3.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qhi3, h_qhi3.data(), h_qhi3.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ws3, h_ws3.data(), h_ws3.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xq3, h_xq3.data(), h_xq3.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xs3, h_xs3.data(), h_xs3.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xsum3, h_xsum3.data(), h_xsum3.size() * sizeof(int), cudaMemcpyHostToDevice));

    gemm_q3_sm75_kernel<1><<<(N + 3) / 4, 128>>>(d_qlo3, d_qhi3, d_ws3, d_xq3, d_xs3, d_xsum3, d_y, N, G3);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> y3_m1(N);
    CUDA_CHECK(cudaMemcpy(y3_m1.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost));

    printf("\n");
    bench_q3_width<1>(d_qlo3, d_qhi3, d_ws3, d_xq3, d_xs3, d_xsum3, d_y, N, K, y3_m1, ITERS);
    bench_q3_width<2>(d_qlo3, d_qhi3, d_ws3, d_xq3, d_xs3, d_xsum3, d_y, N, K, y3_m1, ITERS);
    bench_q3_width<4>(d_qlo3, d_qhi3, d_ws3, d_xq3, d_xs3, d_xsum3, d_y, N, K, y3_m1, ITERS);
    bench_q3_width<8>(d_qlo3, d_qhi3, d_ws3, d_xq3, d_xs3, d_xsum3, d_y, N, K, y3_m1, ITERS);
    bench_q3_width<16>(d_qlo3, d_qhi3, d_ws3, d_xq3, d_xs3, d_xsum3, d_y, N, K, y3_m1, ITERS);

    CUDA_CHECK(cudaFree(d_q2)); CUDA_CHECK(cudaFree(d_ws2)); CUDA_CHECK(cudaFree(d_xq2));
    CUDA_CHECK(cudaFree(d_xs2)); CUDA_CHECK(cudaFree(d_xsum2)); CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_qlo3)); CUDA_CHECK(cudaFree(d_qhi3)); CUDA_CHECK(cudaFree(d_ws3));
    CUDA_CHECK(cudaFree(d_xq3)); CUDA_CHECK(cudaFree(d_xs3)); CUDA_CHECK(cudaFree(d_xsum3));
    return 0;
}
