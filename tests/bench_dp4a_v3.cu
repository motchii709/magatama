// Magatama Phase 0 v3: Zero-Bank-Conflict Shared Memory [M][4][32] + LDG.128 __dp4a Benchmark
// Build: nvcc -O3 -arch=sm_75 -lineinfo -Xptxas -v -Xcompiler "/wd4819" tests\bench_dp4a_v3.cu -o tests\bench_dp4a_v3.exe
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

// ============================================================================
// Q2_SM75 v3: Zero-Bank-Conflict LDS.128 via s_x[M_TOKENS][4][32]
// ============================================================================
template <int M_TOKENS>
__global__ void gemm_q2_sm75_v3(
    const uint4* __restrict__ qdata,      // [N, K/64]
    const half* __restrict__ w_scales,    // [N, K/64]
    const int4* __restrict__ xq_vec4,     // [M, K/16]
    const half* __restrict__ x_scales,    // [M, K/64]
    const int* __restrict__ x_sums,       // [M, K/64]
    float* __restrict__ y_out,            // [M, N]
    int N,
    int num_groups                        // K / 64 (multiple of 32)
) {
    __shared__ int4 s_x[M_TOKENS][4][32]; // lane 0..7 -> banks 0..31 (0 bank conflicts!)
    __shared__ float s_xs[M_TOKENS][32];
    __shared__ int s_xsum[M_TOKENS][32];

    const int tid = threadIdx.x;          // 0..255
    const int warp_in_blk = tid >> 5;     // 0..7
    const int lane = tid & 31;            // 0..31
    const int row = blockIdx.x * 8 + warp_in_blk;
    const int x_row_stride_v4 = num_groups * 4;

    float sum[M_TOKENS];
    #pragma unroll
    for (int m = 0; m < M_TOKENS; ++m) sum[m] = 0.0f;

    for (int g_base = 0; g_base < num_groups; g_base += 32) {
        const int total_v4 = M_TOKENS * 128;
        for (int idx = tid; idx < total_v4; idx += 256) {
            int m = idx >> 7;
            int off = idx & 127;          // lg*4 + slot
            int lg = off >> 2;
            int slot = off & 3;
            s_x[m][slot][lg] = xq_vec4[m * x_row_stride_v4 + g_base * 4 + off];
        }
        const int total_meta = M_TOKENS * 32;
        for (int idx = tid; idx < total_meta; idx += 256) {
            int m = idx >> 5;
            int lg = idx & 31;
            s_xs[m][lg] = __half2float(x_scales[m * num_groups + g_base + lg]);
            s_xsum[m][lg] = x_sums[m * num_groups + g_base + lg];
        }
        __syncthreads();

        if (row < N) {
            const int g = g_base + lane;
            const uint4 w4 = qdata[row * num_groups + g];
            const float ws = __half2float(w_scales[row * num_groups + g]);
            const uint32_t w0 = w4.x, w1 = w4.y, w2 = w4.z, w3 = w4.w;

            // Pre-extract 16 weight vectors ONCE across all M tokens!
            const int q00 = (int)((w0      ) & 0x03030303u);
            const int q01 = (int)((w0 >> 2 ) & 0x03030303u);
            const int q02 = (int)((w0 >> 4 ) & 0x03030303u);
            const int q03 = (int)((w0 >> 6 ) & 0x03030303u);
            const int q10 = (int)((w1      ) & 0x03030303u);
            const int q11 = (int)((w1 >> 2 ) & 0x03030303u);
            const int q12 = (int)((w1 >> 4 ) & 0x03030303u);
            const int q13 = (int)((w1 >> 6 ) & 0x03030303u);
            const int q20 = (int)((w2      ) & 0x03030303u);
            const int q21 = (int)((w2 >> 2 ) & 0x03030303u);
            const int q22 = (int)((w2 >> 4 ) & 0x03030303u);
            const int q23 = (int)((w2 >> 6 ) & 0x03030303u);
            const int q30 = (int)((w3      ) & 0x03030303u);
            const int q31 = (int)((w3 >> 2 ) & 0x03030303u);
            const int q32 = (int)((w3 >> 4 ) & 0x03030303u);
            const int q33 = (int)((w3 >> 6 ) & 0x03030303u);

            #pragma unroll
            for (int m = 0; m < M_TOKENS; ++m) {
                const int4 xv0 = s_x[m][0][lane];
                const int4 xv1 = s_x[m][1][lane];
                const int4 xv2 = s_x[m][2][lane];
                const int4 xv3 = s_x[m][3][lane];

                int acc = 0;
                acc = __dp4a(q00, xv0.x, acc);
                acc = __dp4a(q01, xv0.y, acc);
                acc = __dp4a(q02, xv0.z, acc);
                acc = __dp4a(q03, xv0.w, acc);
                acc = __dp4a(q10, xv1.x, acc);
                acc = __dp4a(q11, xv1.y, acc);
                acc = __dp4a(q12, xv1.z, acc);
                acc = __dp4a(q13, xv1.w, acc);
                acc = __dp4a(q20, xv2.x, acc);
                acc = __dp4a(q21, xv2.y, acc);
                acc = __dp4a(q22, xv2.z, acc);
                acc = __dp4a(q23, xv2.w, acc);
                acc = __dp4a(q30, xv3.x, acc);
                acc = __dp4a(q31, xv3.y, acc);
                acc = __dp4a(q32, xv3.z, acc);
                acc = __dp4a(q33, xv3.w, acc);

                sum[m] += (ws * s_xs[m][lane]) * static_cast<float>(2 * acc - 3 * s_xsum[m][lane]);
            }
        }
        __syncthreads();
    }

    if (row < N) {
        #pragma unroll
        for (int m = 0; m < M_TOKENS; ++m) {
            float v = sum[m];
            v += __shfl_down_sync(0xffffffffu, v, 16);
            v += __shfl_down_sync(0xffffffffu, v, 8);
            v += __shfl_down_sync(0xffffffffu, v, 4);
            v += __shfl_down_sync(0xffffffffu, v, 2);
            v += __shfl_down_sync(0xffffffffu, v, 1);
            if (lane == 0) y_out[m * N + row] = v;
        }
    }
}

// ============================================================================
// Q3_SM75 v3: Zero-Bank-Conflict LDS.128 via s_x[M_TOKENS][4][32] + Pre-unpacked weights
// ============================================================================
template <int M_TOKENS>
__global__ void gemm_q3_sm75_v3(
    const uint4* __restrict__ qlo,
    const uint4* __restrict__ qhi,
    const half* __restrict__ w_scales,
    const int4* __restrict__ xq_vec4,
    const half* __restrict__ x_scales,
    const int* __restrict__ x_sums,
    float* __restrict__ y_out,
    int N,
    int num_groups
) {
    __shared__ int4 s_x[M_TOKENS][4][32];
    __shared__ float s_xs[M_TOKENS][16];
    __shared__ int s_xsum[M_TOKENS][16];

    const int tid = threadIdx.x;
    const int warp_in_blk = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp_in_blk;

    const int lg = lane >> 1;
    const int sub = lane & 1;
    const int x_row_stride_v4 = num_groups * 8;

    float sum[M_TOKENS];
    #pragma unroll
    for (int m = 0; m < M_TOKENS; ++m) sum[m] = 0.0f;

    for (int g_base = 0; g_base < num_groups; g_base += 16) {
        const int total_v4 = M_TOKENS * 128;
        for (int idx = tid; idx < total_v4; idx += 256) {
            int m = idx >> 7;
            int off = idx & 127;
            int lane_idx = off >> 2;      // 0..31 (= 2*lg + sub)
            int slot = off & 3;           // 0..3
            s_x[m][slot][lane_idx] = xq_vec4[m * x_row_stride_v4 + g_base * 8 + off];
        }
        const int total_meta = M_TOKENS * 16;
        for (int idx = tid; idx < total_meta; idx += 256) {
            int m = idx >> 4;
            int g_i = idx & 15;
            s_xs[m][g_i] = __half2float(x_scales[m * num_groups + g_base + g_i]);
            s_xsum[m][g_i] = x_sums[m * num_groups + g_base + g_i];
        }
        __syncthreads();

        if (row < N) {
            const int g = g_base + lg;
            const uint4 lo4 = qlo[(row * num_groups + g) * 2 + sub];
            const uint4 hi4 = qhi[row * num_groups + g];
            const float ws = __half2float(w_scales[row * num_groups + g]);

            const uint32_t l0 = lo4.x, l1 = lo4.y, l2 = lo4.z, l3 = lo4.w;
            const uint32_t h0 = (sub == 0) ? hi4.x : hi4.z;
            const uint32_t h1 = (sub == 0) ? hi4.y : hi4.w;

            // Pre-unpack 16 Q3 weight vectors ONCE across all M tokens!
            const int q00 = (int)(((l0      ) & 0x03030303u) | (((h0      ) & 0x01010101u) << 2));
            const int q01 = (int)(((l0 >> 2 ) & 0x03030303u) | (((h0 >> 1 ) & 0x01010101u) << 2));
            const int q02 = (int)(((l0 >> 4 ) & 0x03030303u) | (((h0 >> 2 ) & 0x01010101u) << 2));
            const int q03 = (int)(((l0 >> 6 ) & 0x03030303u) | (((h0 >> 3 ) & 0x01010101u) << 2));
            const int q10 = (int)(((l1      ) & 0x03030303u) | (((h0 >> 4 ) & 0x01010101u) << 2));
            const int q11 = (int)(((l1 >> 2 ) & 0x03030303u) | (((h0 >> 5 ) & 0x01010101u) << 2));
            const int q12 = (int)(((l1 >> 4 ) & 0x03030303u) | (((h0 >> 6 ) & 0x01010101u) << 2));
            const int q13 = (int)(((l1 >> 6 ) & 0x03030303u) | (((h0 >> 7 ) & 0x01010101u) << 2));
            const int q20 = (int)(((l2      ) & 0x03030303u) | (((h1      ) & 0x01010101u) << 2));
            const int q21 = (int)(((l2 >> 2 ) & 0x03030303u) | (((h1 >> 1 ) & 0x01010101u) << 2));
            const int q22 = (int)(((l2 >> 4 ) & 0x03030303u) | (((h1 >> 2 ) & 0x01010101u) << 2));
            const int q23 = (int)(((l2 >> 6 ) & 0x03030303u) | (((h1 >> 3 ) & 0x01010101u) << 2));
            const int q30 = (int)(((l3      ) & 0x03030303u) | (((h1 >> 4 ) & 0x01010101u) << 2));
            const int q31 = (int)(((l3 >> 2 ) & 0x03030303u) | (((h1 >> 5 ) & 0x01010101u) << 2));
            const int q32 = (int)(((l3 >> 4 ) & 0x03030303u) | (((h1 >> 6 ) & 0x01010101u) << 2));
            const int q33 = (int)(((l3 >> 6 ) & 0x03030303u) | (((h1 >> 7 ) & 0x01010101u) << 2));

            #pragma unroll
            for (int m = 0; m < M_TOKENS; ++m) {
                const int4 xv0 = s_x[m][0][lane];
                const int4 xv1 = s_x[m][1][lane];
                const int4 xv2 = s_x[m][2][lane];
                const int4 xv3 = s_x[m][3][lane];

                int acc = 0;
                acc = __dp4a(q00, xv0.x, acc);
                acc = __dp4a(q01, xv0.y, acc);
                acc = __dp4a(q02, xv0.z, acc);
                acc = __dp4a(q03, xv0.w, acc);
                acc = __dp4a(q10, xv1.x, acc);
                acc = __dp4a(q11, xv1.y, acc);
                acc = __dp4a(q12, xv1.z, acc);
                acc = __dp4a(q13, xv1.w, acc);
                acc = __dp4a(q20, xv2.x, acc);
                acc = __dp4a(q21, xv2.y, acc);
                acc = __dp4a(q22, xv2.z, acc);
                acc = __dp4a(q23, xv2.w, acc);
                acc = __dp4a(q30, xv3.x, acc);
                acc = __dp4a(q31, xv3.y, acc);
                acc = __dp4a(q32, xv3.z, acc);
                acc = __dp4a(q33, xv3.w, acc);

                int corr = (sub == 0) ? (2 * acc - 7 * s_xsum[m][lg]) : (2 * acc);
                sum[m] += (ws * s_xs[m][lg]) * static_cast<float>(corr);
            }
        }
        __syncthreads();
    }

    if (row < N) {
        #pragma unroll
        for (int m = 0; m < M_TOKENS; ++m) {
            float v = sum[m];
            v += __shfl_down_sync(0xffffffffu, v, 16);
            v += __shfl_down_sync(0xffffffffu, v, 8);
            v += __shfl_down_sync(0xffffffffu, v, 4);
            v += __shfl_down_sync(0xffffffffu, v, 2);
            v += __shfl_down_sync(0xffffffffu, v, 1);
            if (lane == 0) y_out[m * N + row] = v;
        }
    }
}

static float rand_uniform(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return (static_cast<float>(state & 0x00ffffffu) / 16777216.0f) * 2.0f - 1.0f;
}

template <int M_TOKENS>
void bench_q2(
    const uint4* d_qdata, const half* d_ws,
    const int4* d_xq, const half* d_xs, const int* d_xsum,
    float* d_y, int N, int K,
    const std::vector<float>& y_m1_ref, int iters
) {
    const int G = K / 64;
    const int blocks = (N + 7) / 8;
    gemm_q2_sm75_v3<M_TOKENS><<<blocks, 256>>>(d_qdata, d_ws, d_xq, d_xs, d_xsum, d_y, N, G);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_y(M_TOKENS * N);
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_diff = 0.0f;
    for (int n = 0; n < N; ++n) max_diff = fmaxf(max_diff, fabsf(h_y[n] - y_m1_ref[n]));

    cudaStream_t stream; CUDA_CHECK(cudaStreamCreate(&stream));
    cudaGraph_t graph; cudaGraphExec_t inst;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    gemm_q2_sm75_v3<M_TOKENS><<<blocks, 256, 0, stream>>>(d_qdata, d_ws, d_xq, d_xs, d_xsum, d_y, N, G);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&inst, graph, nullptr, nullptr, 0));

    cudaEvent_t ev0, ev1; CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(inst, stream));
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1)); ms /= iters;

    const double bytes = static_cast<double>(N) * G * 18.0;
    const double gbps = (bytes / (ms * 1e-3)) / 1e9;
    const double gops = (2.0 * M_TOKENS * N * K) / (ms * 1e-3) / 1e9;
    printf("  Q2_SM75 v3 | M=%2d | graph=%.4f ms | ms/tok=%.4f | eff_BW=%5.1f GB/s | %6.1f GOPS | width_diff=%.1e\n",
           M_TOKENS, ms, ms / M_TOKENS, gbps, gops, max_diff);

    CUDA_CHECK(cudaGraphExecDestroy(inst)); CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream)); CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
}

template <int M_TOKENS>
void bench_q3(
    const uint4* d_qlo, const uint4* d_qhi, const half* d_ws,
    const int4* d_xq, const half* d_xs, const int* d_xsum,
    float* d_y, int N, int K,
    const std::vector<float>& y_m1_ref, int iters
) {
    const int G = K / 128;
    const int blocks = (N + 7) / 8;
    gemm_q3_sm75_v3<M_TOKENS><<<blocks, 256>>>(d_qlo, d_qhi, d_ws, d_xq, d_xs, d_xsum, d_y, N, G);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_y(M_TOKENS * N);
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_diff = 0.0f;
    for (int n = 0; n < N; ++n) max_diff = fmaxf(max_diff, fabsf(h_y[n] - y_m1_ref[n]));

    cudaStream_t stream; CUDA_CHECK(cudaStreamCreate(&stream));
    cudaGraph_t graph; cudaGraphExec_t inst;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    gemm_q3_sm75_v3<M_TOKENS><<<blocks, 256, 0, stream>>>(d_qlo, d_qhi, d_ws, d_xq, d_xs, d_xsum, d_y, N, G);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&inst, graph, nullptr, nullptr, 0));

    cudaEvent_t ev0, ev1; CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(inst, stream));
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1)); ms /= iters;

    const double bytes = static_cast<double>(N) * G * 50.0;
    const double gbps = (bytes / (ms * 1e-3)) / 1e9;
    const double gops = (2.0 * M_TOKENS * N * K) / (ms * 1e-3) / 1e9;
    printf("  Q3_SM75 v3 | M=%2d | graph=%.4f ms | ms/tok=%.4f | eff_BW=%5.1f GB/s | %6.1f GOPS | width_diff=%.1e\n",
           M_TOKENS, ms, ms / M_TOKENS, gbps, gops, max_diff);

    CUDA_CHECK(cudaGraphExecDestroy(inst)); CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream)); CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
}

int main() {
    cudaDeviceProp prop; CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Magatama Phase 0 v3 | GPU: %s (sm_%d%d, VRAM=%.0f MiB, SMs=%d)\n",
           prop.name, prop.major, prop.minor,
           prop.totalGlobalMem / (1024.0 * 1024.0), prop.multiProcessorCount);

    const int N = 12288, K = 4096, M_MAX = 16, ITERS = 300;
    printf("Matrix shape: N=%d, K=%d (Qwen3.5-9B FFN projection)\n\n", N, K);

    uint32_t rng = 1234567u;
    std::vector<float> h_w(static_cast<size_t>(N) * K);
    std::vector<float> h_x(static_cast<size_t>(M_MAX) * K);
    for (auto& v : h_w) v = rand_uniform(rng) * 0.05f;
    for (auto& v : h_x) v = rand_uniform(rng);

    const int G2 = K / 64;
    std::vector<uint4> h_q2(static_cast<size_t>(N) * G2);
    std::vector<half> h_ws2(static_cast<size_t>(N) * G2);
    for (int n = 0; n < N; ++n)
        for (int g = 0; g < G2; ++g) {
            const float* wp = &h_w[static_cast<size_t>(n) * K + g * 64];
            float ma = 0.0f; for (int i = 0; i < 64; ++i) ma = fmaxf(ma, fabsf(wp[i]));
            float s = (ma > 0.0f) ? (ma / 3.0f) : 1.0f;
            h_ws2[n * G2 + g] = __float2half(s);
            float inv_s = 1.0f / __half2float(h_ws2[n * G2 + g]);
            uint32_t words[4] = {0, 0, 0, 0};
            for (int wi = 0; wi < 4; ++wi)
                for (int sl = 0; sl < 4; ++sl)
                    for (int b = 0; b < 4; ++b) {
                        int q = static_cast<int>(lrintf((wp[wi * 16 + sl * 4 + b] * inv_s + 3.0f) * 0.5f));
                        q = q < 0 ? 0 : (q > 3 ? 3 : q);
                        words[wi] |= static_cast<uint32_t>(q) << (b * 8 + sl * 2);
                    }
            h_q2[n * G2 + g] = make_uint4(words[0], words[1], words[2], words[3]);
        }

    std::vector<int> h_xq2(M_MAX * (K / 4), 0);
    std::vector<half> h_xs2(M_MAX * G2);
    std::vector<int> h_xsum2(M_MAX * G2, 0);
    for (int m = 0; m < M_MAX; ++m)
        for (int g = 0; g < G2; ++g) {
            const float* xp = &h_x[m * K + g * 64];
            float ma = 0.0f; for (int i = 0; i < 64; ++i) ma = fmaxf(ma, fabsf(xp[i]));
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

    std::vector<float> cpu_ref2(16, 0.0f);
    for (int n = 0; n < 16; ++n) {
        float acc_f = 0.0f;
        for (int g = 0; g < G2; ++g) {
            uint4 w4 = h_q2[n * G2 + g];
            uint32_t ws_arr[4] = {w4.x, w4.y, w4.z, w4.w};
            int dot = 0;
            for (int wi = 0; wi < 4; ++wi)
                for (int sl = 0; sl < 4; ++sl) {
                    uint32_t qw = (ws_arr[wi] >> (sl * 2)) & 0x03030303u;
                    uint32_t xw = static_cast<uint32_t>(h_xq2[g * 16 + wi * 4 + sl]);
                    for (int b = 0; b < 4; ++b)
                        dot += (2 * static_cast<int>((qw >> (b * 8)) & 3) - 3) * static_cast<int8_t>((xw >> (b * 8)) & 0xff);
                }
            acc_f += __half2float(h_ws2[n * G2 + g]) * __half2float(h_xs2[g]) * static_cast<float>(dot);
        }
        cpu_ref2[n] = acc_f;
    }

    uint4* d_q2; half* d_ws2; int4* d_xq2; half* d_xs2; int* d_xsum2; float* d_y;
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

    gemm_q2_sm75_v3<1><<<(N + 7) / 8, 256>>>(d_q2, d_ws2, d_xq2, d_xs2, d_xsum2, d_y, N, G2);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> y2_m1(N);
    CUDA_CHECK(cudaMemcpy(y2_m1.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost));
    float err2 = 0.0f; for (int n = 0; n < 16; ++n) err2 = fmaxf(err2, fabsf(y2_m1[n] - cpu_ref2[n]));
    printf("[Q2_SM75 v3 unit_check] max_err_vs_cpu_fp32 = %.2e (%s)\n", err2, err2 < 1e-4f ? "PASS" : "FAIL");

    bench_q2<1>(d_q2, d_ws2, d_xq2, d_xs2, d_xsum2, d_y, N, K, y2_m1, ITERS);
    bench_q2<2>(d_q2, d_ws2, d_xq2, d_xs2, d_xsum2, d_y, N, K, y2_m1, ITERS);
    bench_q2<4>(d_q2, d_ws2, d_xq2, d_xs2, d_xsum2, d_y, N, K, y2_m1, ITERS);
    bench_q2<8>(d_q2, d_ws2, d_xq2, d_xs2, d_xsum2, d_y, N, K, y2_m1, ITERS);
    bench_q2<16>(d_q2, d_ws2, d_xq2, d_xs2, d_xsum2, d_y, N, K, y2_m1, ITERS);

    const int G3 = K / 128;
    std::vector<uint4> h_qlo3(static_cast<size_t>(N) * G3 * 2);
    std::vector<uint4> h_qhi3(static_cast<size_t>(N) * G3);
    std::vector<half> h_ws3(static_cast<size_t>(N) * G3);
    for (int n = 0; n < N; ++n)
        for (int g = 0; g < G3; ++g) {
            const float* wp = &h_w[static_cast<size_t>(n) * K + g * 128];
            float ma = 0.0f; for (int i = 0; i < 128; ++i) ma = fmaxf(ma, fabsf(wp[i]));
            float s = (ma > 0.0f) ? (ma / 7.0f) : 1.0f;
            h_ws3[n * G3 + g] = __float2half(s);
            float inv_s = 1.0f / __half2float(h_ws3[n * G3 + g]);
            uint32_t lo_w[8] = {0}, hi_w[4] = {0};
            for (int hw = 0; hw < 4; ++hw)
                for (int sl = 0; sl < 8; ++sl)
                    for (int b = 0; b < 4; ++b) {
                        int q = static_cast<int>(lrintf((wp[hw * 32 + sl * 4 + b] * inv_s + 7.0f) * 0.5f));
                        q = q < 0 ? 0 : (q > 7 ? 7 : q);
                        lo_w[hw * 2 + (sl >> 2)] |= static_cast<uint32_t>(q & 3) << (b * 8 + (sl & 3) * 2);
                        hi_w[hw] |= static_cast<uint32_t>((q >> 2) & 1) << (b * 8 + sl);
                    }
            h_qlo3[(n * G3 + g) * 2 + 0] = make_uint4(lo_w[0], lo_w[1], lo_w[2], lo_w[3]);
            h_qlo3[(n * G3 + g) * 2 + 1] = make_uint4(lo_w[4], lo_w[5], lo_w[6], lo_w[7]);
            h_qhi3[n * G3 + g] = make_uint4(hi_w[0], hi_w[1], hi_w[2], hi_w[3]);
        }

    std::vector<int> h_xq3(M_MAX * (K / 4), 0);
    std::vector<half> h_xs3(M_MAX * G3);
    std::vector<int> h_xsum3(M_MAX * G3, 0);
    for (int m = 0; m < M_MAX; ++m)
        for (int g = 0; g < G3; ++g) {
            const float* xp = &h_x[m * K + g * 128];
            float ma = 0.0f; for (int i = 0; i < 128; ++i) ma = fmaxf(ma, fabsf(xp[i]));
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

    uint4 *d_qlo3, *d_qhi3; half* d_ws3; int4* d_xq3; half* d_xs3; int* d_xsum3;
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

    gemm_q3_sm75_v3<1><<<(N + 7) / 8, 256>>>(d_qlo3, d_qhi3, d_ws3, d_xq3, d_xs3, d_xsum3, d_y, N, G3);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> y3_m1(N);
    CUDA_CHECK(cudaMemcpy(y3_m1.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost));

    printf("\n");
    bench_q3<1>(d_qlo3, d_qhi3, d_ws3, d_xq3, d_xs3, d_xsum3, d_y, N, K, y3_m1, ITERS);
    bench_q3<2>(d_qlo3, d_qhi3, d_ws3, d_xq3, d_xs3, d_xsum3, d_y, N, K, y3_m1, ITERS);
    bench_q3<4>(d_qlo3, d_qhi3, d_ws3, d_xq3, d_xs3, d_xsum3, d_y, N, K, y3_m1, ITERS);
    bench_q3<8>(d_qlo3, d_qhi3, d_ws3, d_xq3, d_xs3, d_xsum3, d_y, N, K, y3_m1, ITERS);
    bench_q3<16>(d_qlo3, d_qhi3, d_ws3, d_xq3, d_xs3, d_xsum3, d_y, N, K, y3_m1, ITERS);
    return 0;
}
