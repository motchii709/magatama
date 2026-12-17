#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <type_traits>

namespace magatama {

// Supports all __dp4a GPUs from Pascal (sm_61) through Turing (sm_75) & Ampere/Ada (sm_86/sm_89)
enum class QuantFmt : int {
    Q2_DP4A = 2, // group=64,  2.25  bpw, bias = 3
    Q3_DP4A = 3, // group=128, 3.125 bpw, bias = 7
    Q4_DP4A = 4, // group=128, 4.125 bpw, bias = 15
    Q2_SM75 = 2,
    Q3_SM75 = 3,
    Q4_SM75 = 4
};

struct WeightView {
    const uint32_t* w_q2_or_lo2;
    const uint16_t* w_q3_hi1;
    const uint2*    w_q4;
    const half*     scales;
};

template <QuantFmt FMT>
__device__ __forceinline__ void load_and_unpack_16w(
    const WeightView& W,
    int row,
    int k_tile,
    int lane,
    int K_tiles,
    int32_t w[4],
    float& scale_w
) {
    const int elem_idx = (row * K_tiles + k_tile) * 32 + lane;

    // Directly unpack signed int8x4 weights = (2 * w_unsigned - ODD_BIAS):
    //   Q2: {-3, -1, +1, +3}      (0x80 - 3  = 0x7D)
    //   Q3: {-7, -5, ..., +7}     (0x80 - 7  = 0x79)
    //   Q4: {-15, -13, ..., +15}  (0x80 - 15 = 0x71)
    // Eliminates all sumx __dp4a, ODD_BIAS*sumx, and (dot<<1)-bias in every inner loop.
    if constexpr (FMT == QuantFmt::Q2_DP4A) {
        const uint32_t p = __ldg(W.w_q2_or_lo2 + elem_idx);
        w[0] = (int32_t)((((p << 1) & 0x06060606u) + 0x7D7D7D7Du) ^ 0x80808080u);
        w[1] = (int32_t)((((p >> 1) & 0x06060606u) + 0x7D7D7D7Du) ^ 0x80808080u);
        w[2] = (int32_t)((((p >> 3) & 0x06060606u) + 0x7D7D7D7Du) ^ 0x80808080u);
        w[3] = (int32_t)((((p >> 5) & 0x06060606u) + 0x7D7D7D7Du) ^ 0x80808080u);
        const int g_idx = (row * K_tiles + k_tile) * 8 + (lane >> 2);
        scale_w = __half2float(__ldg(W.scales + g_idx));
    } else if constexpr (FMT == QuantFmt::Q3_DP4A) {
        const uint32_t lo = __ldg(W.w_q2_or_lo2 + elem_idx);
        const uint32_t hi = (uint32_t)__ldg(W.w_q3_hi1 + elem_idx);

        constexpr uint32_t MAGIC_BIT3 = 0x01020408u;
        const uint32_t h0 = (( hi        & 0xFu) * MAGIC_BIT3) & 0x08080808u;
        const uint32_t h1 = (((hi >> 4)  & 0xFu) * MAGIC_BIT3) & 0x08080808u;
        const uint32_t h2 = (((hi >> 8)  & 0xFu) * MAGIC_BIT3) & 0x08080808u;
        const uint32_t h3 = (((hi >> 12) & 0xFu) * MAGIC_BIT3) & 0x08080808u;

        w[0] = (int32_t)((((lo << 1) & 0x06060606u) + h0 + 0x79797979u) ^ 0x80808080u);
        w[1] = (int32_t)((((lo >> 1) & 0x06060606u) + h1 + 0x79797979u) ^ 0x80808080u);
        w[2] = (int32_t)((((lo >> 3) & 0x06060606u) + h2 + 0x79797979u) ^ 0x80808080u);
        w[3] = (int32_t)((((lo >> 5) & 0x06060606u) + h3 + 0x79797979u) ^ 0x80808080u);

        const int g_idx = (row * K_tiles + k_tile) * 4 + (lane >> 3);
        scale_w = __half2float(__ldg(W.scales + g_idx));
    } else {
        const uint2 p = __ldg(W.w_q4 + elem_idx);
        w[0] = (int32_t)((((p.x << 1) & 0x1E1E1E1Eu) + 0x71717171u) ^ 0x80808080u);
        w[1] = (int32_t)((((p.x >> 3) & 0x1E1E1E1Eu) + 0x71717171u) ^ 0x80808080u);
        w[2] = (int32_t)((((p.y << 1) & 0x1E1E1E1Eu) + 0x71717171u) ^ 0x80808080u);
        w[3] = (int32_t)((((p.y >> 3) & 0x1E1E1E1Eu) + 0x71717171u) ^ 0x80808080u);

        const int g_idx = (row * K_tiles + k_tile) * 4 + (lane >> 3);
        scale_w = __half2float(__ldg(W.scales + g_idx));
    }
}

template <QuantFmt FMT, int M_WIDTH, int ROW_TILE, int MIN_BLOCKS>
__global__ __launch_bounds__(128, MIN_BLOCKS)
void gemm_dp4a_multirow_kernel(
    const WeightView W,
    const int4*  __restrict__ X_q8,
    const float* __restrict__ X_s,
    float*       __restrict__ Y_out,
    int N,
    int K
) {
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int GROUPS_PER_TILE = (FMT == QuantFmt::Q2_DP4A) ? 8 : 4;
    constexpr int GROUP_SHIFT     = (FMT == QuantFmt::Q2_DP4A) ? 2 : 3;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g_in_t  = lane >> GROUP_SHIFT;

    const int base_row = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * ROW_TILE;
    const int K_tiles  = K >> 9;

    __shared__ int4  s_x[M_WIDTH][32];
    __shared__ float s_sx[M_WIDTH][GROUPS_PER_TILE];

    float acc[ROW_TILE][M_WIDTH];
    #pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        #pragma unroll
        for (int m = 0; m < M_WIDTH; ++m) {
            acc[r][m] = 0.0f;
        }
    }

    const int x_stride_i4 = K >> 4;
    const int sx_stride   = K_tiles * GROUPS_PER_TILE;
    const bool full_tile  = (base_row + ROW_TILE <= N);

    for (int kt = 0; kt < K_tiles; ++kt) {
        #pragma unroll
        for (int m = warp_id; m < M_WIDTH; m += WARPS_PER_BLOCK) {
            s_x[m][lane] = __ldg(X_q8 + m * x_stride_i4 + kt * 32 + lane);
            if (lane < GROUPS_PER_TILE) {
                s_sx[m][lane] = __ldg(X_s + m * sx_stride + kt * GROUPS_PER_TILE + lane);
            }
        }
        __syncthreads();

        if (full_tile) {
            #pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                int32_t w[4];
                float   sw;
                load_and_unpack_16w<FMT>(W, base_row + r, kt, lane, K_tiles, w, sw);

                #pragma unroll
                for (int m = 0; m < M_WIDTH; ++m) {
                    const int4  xv   = s_x[m][lane];
                    const float sx_m = s_sx[m][g_in_t];
                    int32_t dot = 0;
                    dot = __dp4a(w[0], xv.x, dot);
                    dot = __dp4a(w[1], xv.y, dot);
                    dot = __dp4a(w[2], xv.z, dot);
                    dot = __dp4a(w[3], xv.w, dot);

                    const float scale = __fmul_rn(sw, sx_m);
                    acc[r][m] = __fmaf_rn(__int2float_rn(dot), scale, acc[r][m]);
                }
            }
        } else {
            #pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                const int row = base_row + r;
                if (row < N) {
                    int32_t w[4];
                    float   sw;
                    load_and_unpack_16w<FMT>(W, row, kt, lane, K_tiles, w, sw);

                    #pragma unroll
                    for (int m = 0; m < M_WIDTH; ++m) {
                        const int4  xv   = s_x[m][lane];
                        const float sx_m = s_sx[m][g_in_t];
                        int32_t dot = 0;
                        dot = __dp4a(w[0], xv.x, dot);
                        dot = __dp4a(w[1], xv.y, dot);
                        dot = __dp4a(w[2], xv.z, dot);
                        dot = __dp4a(w[3], xv.w, dot);

                        const float scale = __fmul_rn(sw, sx_m);
                        acc[r][m] = __fmaf_rn(__int2float_rn(dot), scale, acc[r][m]);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        const int row = base_row + r;
        if (row < N) {
            #pragma unroll
            for (int m = 0; m < M_WIDTH; ++m) {
                float val = acc[r][m];
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    val = __fadd_rn(val, __shfl_down_sync(0xffffffffu, val, offset));
                }
                if (lane == 0) {
                    Y_out[m * N + row] = val;
                }
            }
        }
    }
}

// Dedicated M=1 decode GEMV kernel: zero shared memory, zero __syncthreads(),
// L1-broadcast X_q8 + unrolled K-tile loop to hide DRAM latency on sm_75.
template <QuantFmt FMT, int ROW_TILE, int MIN_BLOCKS>
__global__ __launch_bounds__(128, MIN_BLOCKS)
void gemv_dp4a_m1_kernel(
    const WeightView W,
    const int4*  __restrict__ X_q8,
    const float* __restrict__ X_s,
    float*       __restrict__ Y_out,
    int N,
    int K
) {
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int GROUPS_PER_TILE = (FMT == QuantFmt::Q2_DP4A) ? 8 : 4;
    constexpr int GROUP_SHIFT     = (FMT == QuantFmt::Q2_DP4A) ? 2 : 3;
    constexpr int ODD_BIAS        = (FMT == QuantFmt::Q2_DP4A) ? 3 :
                                    (FMT == QuantFmt::Q3_DP4A) ? 7 : 15;

    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int g_in_t   = lane >> GROUP_SHIFT;
    const int base_row = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * ROW_TILE;
    if (base_row >= N) return;
    const int K_tiles  = K >> 9;

    float acc[ROW_TILE];
    #pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) acc[r] = 0.0f;

    #pragma unroll 4
    for (int kt = 0; kt < K_tiles; ++kt) {
        const int4  xv   = __ldg(X_q8 + kt * 32 + lane);
        const float sx_m = __ldg(X_s  + kt * GROUPS_PER_TILE + g_in_t);

        #pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            const int row = base_row + r;
            if (ROW_TILE == 1 || row < N) {
                int32_t w[4];
                float sw;
                load_and_unpack_16w<FMT>(W, row, kt, lane, K_tiles, w, sw);

                int32_t dot = 0;
                dot = __dp4a(w[0], xv.x, dot);
                dot = __dp4a(w[1], xv.y, dot);
                dot = __dp4a(w[2], xv.z, dot);
                dot = __dp4a(w[3], xv.w, dot);

                const float scale = __fmul_rn(sw, sx_m);
                acc[r] = __fmaf_rn(__int2float_rn(dot), scale, acc[r]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        const int row = base_row + r;
        if (ROW_TILE == 1 || row < N) {
            float val = acc[r];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                val = __fadd_rn(val, __shfl_down_sync(0xffffffffu, val, offset));
            }
            if (lane == 0) {
                Y_out[row] = val;
            }
        }
    }
}

// Issue #157: K-split M=1 GEMV for small-N projections (e.g. k_proj/v_proj N=1024) on high-SM GPUs.
template <QuantFmt FMT, int MIN_BLOCKS>
__global__ __launch_bounds__(128, MIN_BLOCKS)
void gemv_dp4a_m1_splitk_kernel(
    const WeightView W,
    const int4*  __restrict__ X_q8,
    const float* __restrict__ X_s,
    float*       __restrict__ Y_out,
    int N,
    int K
) {
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int GROUPS_PER_TILE = (FMT == QuantFmt::Q2_DP4A) ? 8 : 4;
    constexpr int GROUP_SHIFT     = (FMT == QuantFmt::Q2_DP4A) ? 2 : 3;

    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int g_in_t   = lane >> GROUP_SHIFT;
    const int row      = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;
    const int K_tiles  = K >> 9;

    float acc = 0.0f;
    for (int kt = blockIdx.y; kt < K_tiles; kt += gridDim.y) {
        const int4  xv   = __ldg(X_q8 + kt * 32 + lane);
        const float sx_m = __ldg(X_s  + kt * GROUPS_PER_TILE + g_in_t);
        int32_t w[4];
        float sw;
        load_and_unpack_16w<FMT>(W, row, kt, lane, K_tiles, w, sw);

        int32_t dot = 0;
        dot = __dp4a(w[0], xv.x, dot);
        dot = __dp4a(w[1], xv.y, dot);
        dot = __dp4a(w[2], xv.z, dot);
        dot = __dp4a(w[3], xv.w, dot);

        const float scale = __fmul_rn(sw, sx_m);
        acc = __fmaf_rn(__int2float_rn(dot), scale, acc);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, offset));
    }
    if (lane == 0) {
        atomicAdd(&Y_out[row], acc);
    }
}

// Zero-shared-memory, zero-barrier L1-broadcast small-M GEMM kernel (M in {2, 4, 8, 16}).
// Reads quantized weights W ONCE per row per K-tile and reuses across all M tokens in registers,
// keeping ROW_TILE=1 for high SM occupancy on sm_61/sm_75/sm_86/sm_89 with 0 bytes register spill.
template <QuantFmt FMT, int M_WIDTH, int MIN_BLOCKS>
__global__ __launch_bounds__(128, MIN_BLOCKS)
void gemm_dp4a_l1_kernel(
    const WeightView W,
    const int4*  __restrict__ X_q8,
    const float* __restrict__ X_s,
    float*       __restrict__ Y_out,
    int N,
    int K
) {
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int GROUPS_PER_TILE = (FMT == QuantFmt::Q2_DP4A) ? 8 : 4;
    constexpr int GROUP_SHIFT     = (FMT == QuantFmt::Q2_DP4A) ? 2 : 3;
    constexpr int ODD_BIAS        = (FMT == QuantFmt::Q2_DP4A) ? 3 :
                                    (FMT == QuantFmt::Q3_DP4A) ? 7 : 15;

    const int tid         = threadIdx.x;
    const int warp_id     = tid >> 5;
    const int lane        = tid & 31;
    const int g_in_t      = lane >> GROUP_SHIFT;
    const int row         = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;
    const int K_tiles     = K >> 9;
    const int x_stride_i4 = K >> 4;
    const int sx_stride   = K_tiles * GROUPS_PER_TILE;

    float acc[M_WIDTH];
    #pragma unroll
    for (int m = 0; m < M_WIDTH; ++m) acc[m] = 0.0f;

    #pragma unroll 2
    for (int kt = 0; kt < K_tiles; ++kt) {
        int32_t w[4];
        float sw;
        load_and_unpack_16w<FMT>(W, row, kt, lane, K_tiles, w, sw);

        #pragma unroll
        for (int m = 0; m < M_WIDTH; ++m) {
            const int4  xv   = __ldg(X_q8 + m * x_stride_i4 + kt * 32 + lane);
            const float sx_m = __ldg(X_s  + m * sx_stride + kt * GROUPS_PER_TILE + g_in_t);

            int32_t dot = 0;
            dot = __dp4a(w[0], xv.x, dot);
            dot = __dp4a(w[1], xv.y, dot);
            dot = __dp4a(w[2], xv.z, dot);
            dot = __dp4a(w[3], xv.w, dot);

            const float scale = __fmul_rn(sw, sx_m);
            acc[m] = __fmaf_rn(__int2float_rn(dot), scale, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_WIDTH; ++m) {
        float val = acc[m];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val = __fadd_rn(val, __shfl_down_sync(0xffffffffu, val, offset));
        }
        if (lane == 0) {
            Y_out[m * N + row] = val;
        }
    }
}

// Zero-SMEM, zero-barrier L1-broadcast multirow GEMM kernel for M in {4, 8, 16}.
// Reuses xv + sumx*ODD_BIAS across ROW_TILE rows in registers without any shared-memory
// bank conflicts or __syncthreads() barriers.
template <QuantFmt FMT, int M_WIDTH, int ROW_TILE, int MIN_BLOCKS>
__global__ __launch_bounds__(128, MIN_BLOCKS)
void gemm_dp4a_l1_mr_kernel(
    const WeightView W,
    const int4*  __restrict__ X_q8,
    const float* __restrict__ X_s,
    float*       __restrict__ Y_out,
    int N,
    int K
) {
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int GROUPS_PER_TILE = (FMT == QuantFmt::Q2_DP4A) ? 8 : 4;
    constexpr int GROUP_SHIFT     = (FMT == QuantFmt::Q2_DP4A) ? 2 : 3;
    constexpr int ODD_BIAS        = (FMT == QuantFmt::Q2_DP4A) ? 3 :
                                    (FMT == QuantFmt::Q3_DP4A) ? 7 : 15;

    const int tid         = threadIdx.x;
    const int warp_id     = tid >> 5;
    const int lane        = tid & 31;
    const int g_in_t      = lane >> GROUP_SHIFT;
    const int base_row    = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * ROW_TILE;
    if (base_row >= N) return;
    const int K_tiles     = K >> 9;
    const int x_stride_i4 = K >> 4;
    const int sx_stride   = K_tiles * GROUPS_PER_TILE;

    float acc[ROW_TILE][M_WIDTH];
    #pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        #pragma unroll
        for (int m = 0; m < M_WIDTH; ++m) acc[r][m] = 0.0f;
    }

    const bool full_tile = (base_row + ROW_TILE <= N);
    if (full_tile) {
        for (int kt = 0; kt < K_tiles; ++kt) {
            int32_t w[ROW_TILE][4];
            float   sw[ROW_TILE];
            #pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                load_and_unpack_16w<FMT>(W, base_row + r, kt, lane, K_tiles, w[r], sw[r]);
            }

            #pragma unroll
            for (int m = 0; m < M_WIDTH; ++m) {
                const int4  xv   = __ldg(X_q8 + m * x_stride_i4 + kt * 32 + lane);
                const float sx_m = __ldg(X_s  + m * sx_stride + kt * GROUPS_PER_TILE + g_in_t);

                #pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    int32_t dot = 0;
                    dot = __dp4a(w[r][0], xv.x, dot);
                    dot = __dp4a(w[r][1], xv.y, dot);
                    dot = __dp4a(w[r][2], xv.z, dot);
                    dot = __dp4a(w[r][3], xv.w, dot);

                    const float scale = __fmul_rn(sw[r], sx_m);
                    acc[r][m] = __fmaf_rn(__int2float_rn(dot), scale, acc[r][m]);
                }
            }
        }
    } else {
        for (int kt = 0; kt < K_tiles; ++kt) {
            int32_t w[ROW_TILE][4];
            float   sw[ROW_TILE];
            #pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                const int row = base_row + r;
                if (row < N) {
                    load_and_unpack_16w<FMT>(W, row, kt, lane, K_tiles, w[r], sw[r]);
                } else {
                    w[r][0] = w[r][1] = w[r][2] = w[r][3] = 0;
                    sw[r] = 0.0f;
                }
            }

            #pragma unroll
            for (int m = 0; m < M_WIDTH; ++m) {
                const int4  xv   = __ldg(X_q8 + m * x_stride_i4 + kt * 32 + lane);
                const float sx_m = __ldg(X_s  + m * sx_stride + kt * GROUPS_PER_TILE + g_in_t);

                #pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    int32_t dot = 0;
                    dot = __dp4a(w[r][0], xv.x, dot);
                    dot = __dp4a(w[r][1], xv.y, dot);
                    dot = __dp4a(w[r][2], xv.z, dot);
                    dot = __dp4a(w[r][3], xv.w, dot);

                    const float scale = __fmul_rn(sw[r], sx_m);
                    acc[r][m] = __fmaf_rn(__int2float_rn(dot), scale, acc[r][m]);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROW_TILE; ++r) {
        const int row = base_row + r;
        if (row < N) {
            #pragma unroll
            for (int m = 0; m < M_WIDTH; ++m) {
                float val = acc[r][m];
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    val = __fadd_rn(val, __shfl_down_sync(0xffffffffu, val, offset));
                }
                if (lane == 0) {
                    Y_out[m * N + row] = val;
                }
            }
        }
    }
}

// SMEM-tiled cooperative DP4A GEMM for fast Prefill (M in {16, 32, 64}).
// 256 threads = 8 warps = 2 row-groups x 4 M-groups; ROW_BLK=8, M_BLK=32 -> 21.25 KiB SMEM
// (<= 24 KiB/block for 2 blocks/SM on sm_75), acc[4][8] = 32 regs/thread -> 0-byte spill.
template <QuantFmt FMT, int M_BLK, int ROW_BLK, int MIN_BLOCKS>
__global__ __launch_bounds__(256, MIN_BLOCKS)
void gemm_dp4a_smem_prefill_kernel(
    const WeightView W,
    const int4*  __restrict__ X_q8,
    const float* __restrict__ X_s,
    float*       __restrict__ Y_out,
    int N,
    int K
) {
    static_assert(ROW_BLK % 2 == 0 && M_BLK % 4 == 0, "ROW_BLK must be even and M_BLK divisible by 4");
    constexpr int WARPS_PER_BLOCK = 8;
    constexpr int R_PER_WARP      = ROW_BLK / 2;
    constexpr int M_PER_WARP      = M_BLK / 4;
    constexpr int GROUPS_PER_TILE = (FMT == QuantFmt::Q2_DP4A) ? 8 : 4;
    constexpr int GROUP_SHIFT     = (FMT == QuantFmt::Q2_DP4A) ? 2 : 3;
    constexpr int GROUP_MASK      = (1 << GROUP_SHIFT) - 1;

    const int tid        = threadIdx.x;
    const int warp_id    = tid >> 5;
    const int lane       = tid & 31;
    const int g_in_t     = lane >> GROUP_SHIFT;
    const int row_grp    = warp_id >> 2; // 0..1
    const int m_grp      = warp_id & 3;  // 0..3
    const int r_base     = row_grp * R_PER_WARP;
    const int m_base     = m_grp * M_PER_WARP;
    const int block_row0 = blockIdx.x * ROW_BLK;
    const int block_m0   = blockIdx.y * M_BLK;
    if (block_row0 >= N) return;

    const int K_tiles     = K >> 9;
    const int x_stride_i4 = K >> 4;
    const int sx_stride   = K_tiles * GROUPS_PER_TILE;

    __shared__ int4  s_x[M_BLK][32];
    __shared__ float s_sx[M_BLK][GROUPS_PER_TILE];
    __shared__ int4  s_w[ROW_BLK][32];
    __shared__ float s_sw[ROW_BLK][GROUPS_PER_TILE];

    float acc[R_PER_WARP][M_PER_WARP];
    #pragma unroll
    for (int rl = 0; rl < R_PER_WARP; ++rl) {
        #pragma unroll
        for (int ml = 0; ml < M_PER_WARP; ++ml) {
            acc[rl][ml] = 0.0f;
        }
    }

    for (int kt = 0; kt < K_tiles; ++kt) {
        // Cooperative load of X_q8 + X_s into SMEM
        #pragma unroll
        for (int m = warp_id; m < M_BLK; m += WARPS_PER_BLOCK) {
            const int gm = block_m0 + m;
            s_x[m][lane] = __ldg(X_q8 + (size_t)gm * x_stride_i4 + kt * 32 + lane);
            if (lane < GROUPS_PER_TILE) {
                s_sx[m][lane] = __ldg(X_s + (size_t)gm * sx_stride + kt * GROUPS_PER_TILE + lane);
            }
        }
        // Cooperative load + unpack of W into SMEM (each row unpacked once per block)
        #pragma unroll
        for (int r = warp_id; r < ROW_BLK; r += WARPS_PER_BLOCK) {
            const int row = block_row0 + r;
            if (row < N) {
                int32_t wv[4];
                float   swv;
                load_and_unpack_16w<FMT>(W, row, kt, lane, K_tiles, wv, swv);
                s_w[r][lane] = make_int4(wv[0], wv[1], wv[2], wv[3]);
                if ((lane & GROUP_MASK) == 0) {
                    s_sw[r][g_in_t] = swv;
                }
            } else {
                s_w[r][lane] = make_int4(0, 0, 0, 0);
                if (lane < GROUPS_PER_TILE) {
                    s_sw[r][lane] = 0.0f;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int rl = 0; rl < R_PER_WARP; ++rl) {
            const int r = r_base + rl;
            const int4  wv = s_w[r][lane];
            const float sw = s_sw[r][g_in_t];
            #pragma unroll
            for (int ml = 0; ml < M_PER_WARP; ++ml) {
                const int m = m_base + ml;
                const int4  xv = s_x[m][lane];
                const float sx = s_sx[m][g_in_t];
                int32_t d0 = __dp4a(wv.x, xv.x, 0);
                int32_t d1 = __dp4a(wv.y, xv.y, 0);
                d0 = __dp4a(wv.z, xv.z, d0);
                d1 = __dp4a(wv.w, xv.w, d1);
                const float scale = __fmul_rn(sw, sx);
                acc[rl][ml] = __fmaf_rn(__int2float_rn(d0 + d1), scale, acc[rl][ml]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int rl = 0; rl < R_PER_WARP; ++rl) {
        const int row = block_row0 + r_base + rl;
        if (row < N) {
            #pragma unroll
            for (int ml = 0; ml < M_PER_WARP; ++ml) {
                float val = acc[rl][ml];
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    val = __fadd_rn(val, __shfl_down_sync(0xffffffffu, val, offset));
                }
                if (lane == 0) {
                    const int gm = block_m0 + m_base + ml;
                    Y_out[(size_t)gm * N + row] = val;
                }
            }
        }
    }
}

// Issue #155: allow 12 blocks/SM (48 warps/SM) on >=1536-thread/SM GPUs (sm_61/86/89), keep 8 on sm_75.
inline int get_m1_min_blocks() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 8;
    static int cached_dev = -1;
    static int cached_mb = 8;
    if (dev == cached_dev) return cached_mb;
    int max_threads = 1024;
    if (cudaDeviceGetAttribute(&max_threads, cudaDevAttrMaxThreadsPerMultiProcessor, dev) == cudaSuccess) {
        cached_mb = (max_threads >= 1536) ? 12 : 8;
        cached_dev = dev;
    }
    return cached_mb;
}

inline int get_gemv_sm_count() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 14;
    static int cached_dev = -1;
    static int cached_sm = 14;
    if (dev == cached_dev) return cached_sm;
    int sm = 14;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0) {
        cached_sm = sm;
        cached_dev = dev;
    }
    return cached_sm;
}

template <QuantFmt FMT>
inline void launch_gemm_dp4a_v4(
    const WeightView& W,
    const int4* X_q8,
    const float* X_s,
    float* Y_out,
    int M, int N, int K,
    cudaStream_t stream = 0
) {
    auto launch_l1 = [&](auto m_tag, auto min_blk_tag) {
        constexpr int MW = decltype(m_tag)::value;
        constexpr int MB = decltype(min_blk_tag)::value;
        dim3 grid((N + 3) / 4);
        dim3 block(128);
        gemm_dp4a_l1_kernel<FMT, MW, MB><<<grid, block, 0, stream>>>(
            W, X_q8, X_s, Y_out, N, K
        );
    };
    auto launch_smem_mr = [&](auto row_tile_tag, auto m_tag, auto min_blk_tag) {
        constexpr int R  = decltype(row_tile_tag)::value;
        constexpr int MW = decltype(m_tag)::value;
        constexpr int MB = decltype(min_blk_tag)::value;
        dim3 grid((N + 4 * R - 1) / (4 * R));
        dim3 block(128);
        gemm_dp4a_multirow_kernel<FMT, MW, R, MB><<<grid, block, 0, stream>>>(
            W, X_q8, X_s, Y_out, N, K
        );
    };
    auto launch_l1_mr = [&](auto row_tile_tag, auto m_tag, auto min_blk_tag) {
        constexpr int R  = decltype(row_tile_tag)::value;
        constexpr int MW = decltype(m_tag)::value;
        constexpr int MB = decltype(min_blk_tag)::value;
        dim3 grid((N + 4 * R - 1) / (4 * R));
        dim3 block(128);
        gemm_dp4a_l1_mr_kernel<FMT, MW, R, MB><<<grid, block, 0, stream>>>(
            W, X_q8, X_s, Y_out, N, K
        );
    };
    auto launch_smem_prefill = [&](auto m_blk_tag, auto row_blk_tag, auto min_blk_tag) {
        constexpr int MB_K = decltype(m_blk_tag)::value;
        constexpr int RB_K = decltype(row_blk_tag)::value;
        constexpr int MINB = decltype(min_blk_tag)::value;
        dim3 grid((N + RB_K - 1) / RB_K, M / MB_K);
        dim3 block(256);
        gemm_dp4a_smem_prefill_kernel<FMT, MB_K, RB_K, MINB><<<grid, block, 0, stream>>>(
            W, X_q8, X_s, Y_out, N, K
        );
    };

    switch (M) {
        case 1: {
            constexpr int R = 1;
            const int mb = get_m1_min_blocks();
            if (N > 0 && N <= 1024 && (K >> 9) >= 4 && N < 32 * get_gemv_sm_count()) {
                constexpr int SPLIT_K = 4;
                cudaMemsetAsync(Y_out, 0, (size_t)N * sizeof(float), stream);
                dim3 grid((N + 3) / 4, SPLIT_K);
                dim3 block(128);
                if (mb >= 12) {
                    gemv_dp4a_m1_splitk_kernel<FMT, 12><<<grid, block, 0, stream>>>(
                        W, X_q8, X_s, Y_out, N, K
                    );
                } else {
                    gemv_dp4a_m1_splitk_kernel<FMT, 8><<<grid, block, 0, stream>>>(
                        W, X_q8, X_s, Y_out, N, K
                    );
                }
            } else {
                dim3 grid((N + 4 * R - 1) / (4 * R));
                dim3 block(128);
                if (mb >= 12) {
                    gemv_dp4a_m1_kernel<FMT, R, 12><<<grid, block, 0, stream>>>(
                        W, X_q8, X_s, Y_out, N, K
                    );
                } else {
                    gemv_dp4a_m1_kernel<FMT, R, 8><<<grid, block, 0, stream>>>(
                        W, X_q8, X_s, Y_out, N, K
                    );
                }
            }
            break;
        }
        case 2:  launch_l1_mr(std::integral_constant<int,2>{}, std::integral_constant<int,2>{},  std::integral_constant<int,8>{}); break;
        case 4:  launch_l1_mr(std::integral_constant<int,4>{}, std::integral_constant<int,4>{},  std::integral_constant<int,6>{}); break;
        case 8:  launch_l1_mr(std::integral_constant<int,4>{}, std::integral_constant<int,8>{},  std::integral_constant<int,4>{}); break;
        case 16: launch_smem_prefill(std::integral_constant<int,16>{}, std::integral_constant<int,8>{}, std::integral_constant<int,3>{}); break;
        case 32: launch_smem_prefill(std::integral_constant<int,32>{}, std::integral_constant<int,8>{}, std::integral_constant<int,2>{}); break;
        case 64: launch_smem_prefill(std::integral_constant<int,32>{}, std::integral_constant<int,8>{}, std::integral_constant<int,2>{}); break;
        default: break;
    }
}

// Single-pass fused LM-head GEMM + block-level argmax for M in {1, 2, 4, 8, 16}.
// Reads lm_head weights ONCE for any M, writes ZERO d_logits to VRAM, and keeps
// per-warp (best_v, best_i) in shared memory so the K-loop has 0 extra live regs.
template <QuantFmt FMT, int M_WIDTH, int ROW_TILE, int MIN_BLOCKS>
__global__ __launch_bounds__(128, MIN_BLOCKS)
void gemm_dp4a_l1_mr_argmax_kernel(
    const WeightView W,
    const int4*  __restrict__ X_q8,
    const float* __restrict__ X_s,
    float*       __restrict__ out_blk_v, // [M_WIDTH, gridDim.x]
    int32_t*     __restrict__ out_blk_i, // [M_WIDTH, gridDim.x]
    int N,
    int K
) {
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int GROUPS_PER_TILE = (FMT == QuantFmt::Q2_DP4A) ? 8 : 4;
    constexpr int GROUP_SHIFT     = (FMT == QuantFmt::Q2_DP4A) ? 2 : 3;
    constexpr int ODD_BIAS        = (FMT == QuantFmt::Q2_DP4A) ? 3 :
                                    (FMT == QuantFmt::Q3_DP4A) ? 7 : 15;

    const int tid         = threadIdx.x;
    const int warp_id     = tid >> 5;
    const int lane        = tid & 31;
    const int g_in_t      = lane >> GROUP_SHIFT;
    const int K_tiles     = K >> 9;
    const int x_stride_i4 = K >> 4;
    const int sx_stride   = K_tiles * GROUPS_PER_TILE;

    constexpr int SMEM_M = (M_WIDTH == 4) ? 4 : 1;
    __shared__ float   s_best_v[WARPS_PER_BLOCK][M_WIDTH];
    __shared__ int32_t s_best_i[WARPS_PER_BLOCK][M_WIDTH];
    __shared__ int4    s_x[SMEM_M][32];
    __shared__ float   s_sx[SMEM_M][GROUPS_PER_TILE];

    if (lane < M_WIDTH) {
        s_best_v[warp_id][lane] = -1e30f;
        s_best_i[warp_id][lane] = 0;
    }
    __syncwarp();

    const int row_step = gridDim.x * WARPS_PER_BLOCK * ROW_TILE;
    for (int blk_base_row = blockIdx.x * WARPS_PER_BLOCK * ROW_TILE;
         blk_base_row < N;
         blk_base_row += row_step)
    {
        const int base_row = blk_base_row + warp_id * ROW_TILE;
        const bool full_tile = (base_row + ROW_TILE <= N);

        float acc[ROW_TILE][M_WIDTH];
        #pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            #pragma unroll
            for (int m = 0; m < M_WIDTH; ++m) acc[r][m] = 0.0f;
        }

        for (int kt = 0; kt < K_tiles; ++kt) {
            if constexpr (M_WIDTH == 4) {
                #pragma unroll
                for (int m = warp_id; m < M_WIDTH; m += WARPS_PER_BLOCK) {
                    s_x[m][lane] = __ldg(X_q8 + m * x_stride_i4 + kt * 32 + lane);
                    if (lane < GROUPS_PER_TILE) {
                        s_sx[m][lane] = __ldg(X_s + m * sx_stride + kt * GROUPS_PER_TILE + lane);
                    }
                }
                __syncthreads();

                if (full_tile) {
                    #pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        int32_t w[4];
                        float   sw;
                        load_and_unpack_16w<FMT>(W, base_row + r, kt, lane, K_tiles, w, sw);

                        #pragma unroll
                        for (int m = 0; m < M_WIDTH; ++m) {
                            const int4  xv   = s_x[m][lane];
                            const float sx_m = s_sx[m][g_in_t];
                            int32_t dot = 0;
                            dot = __dp4a(w[0], xv.x, dot);
                            dot = __dp4a(w[1], xv.y, dot);
                            dot = __dp4a(w[2], xv.z, dot);
                            dot = __dp4a(w[3], xv.w, dot);

                            const float scale = __fmul_rn(sw, sx_m);
                            acc[r][m] = __fmaf_rn(__int2float_rn(dot), scale, acc[r][m]);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const int row = base_row + r;
                        if (row < N) {
                            int32_t w[4];
                            float   sw;
                            load_and_unpack_16w<FMT>(W, row, kt, lane, K_tiles, w, sw);

                            #pragma unroll
                            for (int m = 0; m < M_WIDTH; ++m) {
                                const int4  xv   = s_x[m][lane];
                                const float sx_m = s_sx[m][g_in_t];
                                int32_t dot = 0;
                                dot = __dp4a(w[0], xv.x, dot);
                                dot = __dp4a(w[1], xv.y, dot);
                                dot = __dp4a(w[2], xv.z, dot);
                                dot = __dp4a(w[3], xv.w, dot);

                                const float scale = __fmul_rn(sw, sx_m);
                                acc[r][m] = __fmaf_rn(__int2float_rn(dot), scale, acc[r][m]);
                            }
                        }
                    }
                }
                __syncthreads();
            } else {
                // M in {1, 2, 8, 16}: m-outer, r-inner L1 broadcast (1x LDG.128 per m, 0 syncthreads).
                int32_t w[ROW_TILE][4];
                float   sw[ROW_TILE];
                if (full_tile) {
                    #pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        load_and_unpack_16w<FMT>(W, base_row + r, kt, lane, K_tiles, w[r], sw[r]);
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        const int row = base_row + r;
                        if (row < N) {
                            load_and_unpack_16w<FMT>(W, row, kt, lane, K_tiles, w[r], sw[r]);
                        } else {
                            w[r][0] = w[r][1] = w[r][2] = w[r][3] = 0;
                            sw[r] = 0.0f;
                        }
                    }
                }

                #pragma unroll
                for (int m = 0; m < M_WIDTH; ++m) {
                    const int4  xv   = __ldg(X_q8 + m * x_stride_i4 + kt * 32 + lane);
                    const float sx_m = __ldg(X_s  + m * sx_stride + kt * GROUPS_PER_TILE + g_in_t);

                    #pragma unroll
                    for (int r = 0; r < ROW_TILE; ++r) {
                        int32_t dot = 0;
                        dot = __dp4a(w[r][0], xv.x, dot);
                        dot = __dp4a(w[r][1], xv.y, dot);
                        dot = __dp4a(w[r][2], xv.z, dot);
                        dot = __dp4a(w[r][3], xv.w, dot);

                        const float scale = __fmul_rn(sw[r], sx_m);
                        acc[r][m] = __fmaf_rn(__int2float_rn(dot), scale, acc[r][m]);
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            const int row = base_row + r;
            if (row < N) {
                #pragma unroll
                for (int m = 0; m < M_WIDTH; ++m) {
                    float val = acc[r][m];
                    #pragma unroll
                    for (int offset = 16; offset > 0; offset >>= 1) {
                        val = __fadd_rn(val, __shfl_down_sync(0xffffffffu, val, offset));
                    }
                    if (lane == 0) {
                        if (val > s_best_v[warp_id][m]) {
                            s_best_v[warp_id][m] = val;
                            s_best_i[warp_id][m] = row;
                        }
                    }
                }
            }
        }
    }

    __syncthreads();
    if (warp_id == 0 && lane < M_WIDTH) {
        float   bv = s_best_v[0][lane];
        int32_t bi = s_best_i[0][lane];
        #pragma unroll
        for (int w = 1; w < WARPS_PER_BLOCK; ++w) {
            float   v = s_best_v[w][lane];
            int32_t i = s_best_i[w][lane];
            if (v > bv || (v == bv && i < bi)) {
                bv = v;
                bi = i;
            }
        }
        out_blk_v[lane * gridDim.x + blockIdx.x] = bv;
        out_blk_i[lane * gridDim.x + blockIdx.x] = bi;
    }
}

static __global__ void argmax_stage2_batch_kernel(
    const float*   __restrict__ blk_v,   // [M, num_blocks]
    const int32_t* __restrict__ blk_i,   // [M, num_blocks]
    int num_blocks,
    int32_t*       __restrict__ out_tok  // [M]
) {
    const int m = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    float   bv = -1e30f;
    int32_t bi = 0;
    const float*   row_v = blk_v + (size_t)m * num_blocks;
    const int32_t* row_i = blk_i + (size_t)m * num_blocks;
    for (int i = lane; i < num_blocks; i += 32) {
        float   v = row_v[i];
        int32_t idx = row_i[i];
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov = __shfl_down_sync(0xffffffffu, bv, off);
        int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) out_tok[m] = bi;
}

inline constexpr int ARGMAX_MAX_BLKS = 1024;

// Issue #78: scale argmax grid with active GPU SM count (8 blocks/SM, clamped to [112, 1024])
inline int get_argmax_num_blks() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 112;
    static int cached_dev = -1;
    static int cached_blks = 112;
    if (dev == cached_dev) return cached_blks;
    int sm_count = 14;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm_count > 0) {
        int blks = sm_count * 8;
        if (blks < 112) blks = 112;
        if (blks > ARGMAX_MAX_BLKS) blks = ARGMAX_MAX_BLKS;
        cached_dev = dev;
        cached_blks = blks;
    }
    return cached_blks;
}

template <QuantFmt FMT>
inline void launch_gemm_dp4a_v4_argmax(
    const WeightView& W,
    const int4* X_q8,
    const float* X_s,
    float* tmp_blk_v,
    int32_t* tmp_blk_i,
    int32_t* out_tok,
    int M, int N, int K,
    cudaStream_t stream = 0
) {
    const int num_blks = get_argmax_num_blks();
    auto run = [&](auto row_tile_tag, auto m_tag, auto min_blk_tag) {
        constexpr int R  = decltype(row_tile_tag)::value;
        constexpr int MW = decltype(m_tag)::value;
        constexpr int MB = decltype(min_blk_tag)::value;
        gemm_dp4a_l1_mr_argmax_kernel<FMT, MW, R, MB><<<num_blks, 128, 0, stream>>>(
            W, X_q8, X_s, tmp_blk_v, tmp_blk_i, N, K
        );
    };
    switch (M) {
        case 1:
            if (get_m1_min_blocks() >= 12) {
                if constexpr (FMT == QuantFmt::Q3_DP4A) {
                    run(std::integral_constant<int,4>{}, std::integral_constant<int,1>{}, std::integral_constant<int,8>{});
                } else {
                    run(std::integral_constant<int,4>{}, std::integral_constant<int,1>{}, std::integral_constant<int,10>{});
                }
            } else {
                run(std::integral_constant<int,4>{}, std::integral_constant<int,1>{}, std::integral_constant<int,8>{});
            }
            break;
        case 2:  run(std::integral_constant<int,4>{}, std::integral_constant<int,2>{},  std::integral_constant<int,6>{}); break;
        case 4:  run(std::integral_constant<int,4>{}, std::integral_constant<int,4>{},  std::integral_constant<int,6>{}); break;
        case 8:  run(std::integral_constant<int,4>{}, std::integral_constant<int,8>{},  std::integral_constant<int,4>{}); break;
        case 16: run(std::integral_constant<int,4>{}, std::integral_constant<int,16>{}, std::integral_constant<int,2>{}); break;
        default: return;
    }
    argmax_stage2_batch_kernel<<<M, 32, 0, stream>>>(tmp_blk_v, tmp_blk_i, num_blks, out_tok);
}

// ============================================================================
// Fused LM-Head + Top-2 Argmax + Margin (Issue #33):
// Reads lm_head weights ONCE for M in {1, 2, 4, 8, 16} with 0 bytes written to
// d_logits, returning both argmax token and (top1 - top2) logit margin per row.
// ============================================================================
template <QuantFmt FMT, int M_WIDTH, int ROW_TILE, int MIN_BLOCKS>
__global__ __launch_bounds__(128, MIN_BLOCKS)
void gemm_dp4a_l1_mr_argmax_top2_kernel(
    const WeightView W,
    const int4* __restrict__ X_q8,
    const float* __restrict__ X_s,
    float* __restrict__ out_blk_v1,   // [M_WIDTH, gridDim.x]
    int32_t* __restrict__ out_blk_i1, // [M_WIDTH, gridDim.x]
    float* __restrict__ out_blk_v2,   // [M_WIDTH, gridDim.x]
    int N,
    int K
) {
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int GROUP_SIZE = (FMT == QuantFmt::Q2_DP4A || FMT == QuantFmt::Q2_SM75) ? 64 : 128;
    constexpr int K_PER_TILE = 512;
    constexpr int GROUPS_PER_TILE = K_PER_TILE / GROUP_SIZE;

    const int lane    = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int g_in_t  = (GROUP_SIZE == 64) ? (lane >> 2) : (lane >> 3);

    const int K_tiles     = K >> 9;
    const int x_stride_i4 = K >> 4;
    const int sx_stride   = K_tiles * GROUPS_PER_TILE;

    __shared__ float   s_v1[WARPS_PER_BLOCK][M_WIDTH];
    __shared__ int32_t s_i1[WARPS_PER_BLOCK][M_WIDTH];
    __shared__ float   s_v2[WARPS_PER_BLOCK][M_WIDTH];

    if (lane < M_WIDTH) {
        s_v1[warp_id][lane] = -1e30f;
        s_i1[warp_id][lane] = 0;
        s_v2[warp_id][lane] = -1e30f;
    }

    const int total_warps = gridDim.x * WARPS_PER_BLOCK;
    const int global_warp = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int row_step    = total_warps * ROW_TILE;

    for (int base_row = global_warp * ROW_TILE; base_row < N; base_row += row_step) {
        const bool full_tile = (base_row + ROW_TILE <= N);
        float acc[ROW_TILE][M_WIDTH];
        #pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            #pragma unroll
            for (int m = 0; m < M_WIDTH; ++m) acc[r][m] = 0.0f;
        }

        for (int kt = 0; kt < K_tiles; ++kt) {
            int32_t w[ROW_TILE][4];
            float   sw[ROW_TILE];
            if (full_tile) {
                #pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    load_and_unpack_16w<FMT>(W, base_row + r, kt, lane, K_tiles, w[r], sw[r]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    const int row = base_row + r;
                    if (row < N) {
                        load_and_unpack_16w<FMT>(W, row, kt, lane, K_tiles, w[r], sw[r]);
                    } else {
                        w[r][0] = w[r][1] = w[r][2] = w[r][3] = 0;
                        sw[r] = 0.0f;
                    }
                }
            }

            #pragma unroll
            for (int m = 0; m < M_WIDTH; ++m) {
                const int4  xv   = __ldg(X_q8 + m * x_stride_i4 + kt * 32 + lane);
                const float sx_m = __ldg(X_s  + m * sx_stride + kt * GROUPS_PER_TILE + g_in_t);
                #pragma unroll
                for (int r = 0; r < ROW_TILE; ++r) {
                    int32_t dot = 0;
                    dot = __dp4a(w[r][0], xv.x, dot);
                    dot = __dp4a(w[r][1], xv.y, dot);
                    dot = __dp4a(w[r][2], xv.z, dot);
                    dot = __dp4a(w[r][3], xv.w, dot);
                    acc[r][m] = __fmaf_rn(__int2float_rn(dot), __fmul_rn(sw[r], sx_m), acc[r][m]);
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            const int row = base_row + r;
            if (row < N) {
                #pragma unroll
                for (int m = 0; m < M_WIDTH; ++m) {
                    float val = acc[r][m];
                    #pragma unroll
                    for (int offset = 16; offset > 0; offset >>= 1) {
                        val = __fadd_rn(val, __shfl_down_sync(0xffffffffu, val, offset));
                    }
                    if (lane == 0) {
                        float cur1 = s_v1[warp_id][m];
                        if (val > cur1) {
                            s_v2[warp_id][m] = cur1;
                            s_v1[warp_id][m] = val;
                            s_i1[warp_id][m] = row;
                        } else if (val > s_v2[warp_id][m]) {
                            s_v2[warp_id][m] = val;
                        }
                    }
                }
            }
        }
    }

    __syncthreads();
    if (warp_id == 0 && lane < M_WIDTH) {
        float   bv1 = s_v1[0][lane];
        int32_t bi1 = s_i1[0][lane];
        float   bv2 = s_v2[0][lane];
        #pragma unroll
        for (int w = 1; w < WARPS_PER_BLOCK; ++w) {
            float   v1 = s_v1[w][lane];
            int32_t i1 = s_i1[w][lane];
            float   v2 = s_v2[w][lane];
            if (v1 > bv1 || (v1 == bv1 && i1 < bi1)) {
                bv2 = fmaxf(bv1, v2);
                bv1 = v1;
                bi1 = i1;
            } else {
                bv2 = fmaxf(bv2, v1);
            }
        }
        out_blk_v1[lane * gridDim.x + blockIdx.x] = bv1;
        out_blk_i1[lane * gridDim.x + blockIdx.x] = bi1;
        out_blk_v2[lane * gridDim.x + blockIdx.x] = bv2;
    }
}

static __global__ void argmax_top2_stage2_batch_kernel(
    const float*   __restrict__ blk_v1,    // [M, num_blocks]
    const int32_t* __restrict__ blk_i1,    // [M, num_blocks]
    const float*   __restrict__ blk_v2,    // [M, num_blocks]
    int num_blocks,
    int32_t*       __restrict__ out_tok,   // [M]
    float*         __restrict__ out_margin // [M]
) {
    const int m = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    float   bv1 = -1e30f;
    int32_t bi1 = 0;
    float   bv2 = -1e30f;
    const float*   row_v1 = blk_v1 + (size_t)m * num_blocks;
    const int32_t* row_i1 = blk_i1 + (size_t)m * num_blocks;
    const float*   row_v2 = blk_v2 + (size_t)m * num_blocks;
    for (int i = lane; i < num_blocks; i += 32) {
        float   v1 = row_v1[i];
        int32_t i1 = row_i1[i];
        float   v2 = row_v2[i];
        if (v1 > bv1 || (v1 == bv1 && i1 < bi1)) {
            bv2 = fmaxf(bv1, v2);
            bv1 = v1;
            bi1 = i1;
        } else {
            bv2 = fmaxf(bv2, v1);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov1 = __shfl_down_sync(0xffffffffu, bv1, off);
        int32_t oi1 = __shfl_down_sync(0xffffffffu, bi1, off);
        float   ov2 = __shfl_down_sync(0xffffffffu, bv2, off);
        if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) {
            bv2 = fmaxf(bv1, ov2);
            bv1 = ov1;
            bi1 = oi1;
        } else {
            bv2 = fmaxf(bv2, ov1);
        }
    }
    if (lane == 0) {
        out_tok[m] = bi1;
        if (out_margin) out_margin[m] = fmaxf(bv1 - bv2, 0.0f);
    }
}

template <QuantFmt FMT>
inline void launch_gemm_dp4a_v4_argmax_top2(
    const WeightView& W,
    const int4* X_q8,
    const float* X_s,
    float* tmp_blk_v1,
    int32_t* tmp_blk_i1,
    float* tmp_blk_v2,
    int32_t* out_tok,
    float* out_margin,
    int M, int N, int K,
    cudaStream_t stream = 0
) {
    const int num_blks = get_argmax_num_blks();
    auto run = [&](auto row_tile_tag, auto m_tag, auto min_blk_tag) {
        constexpr int R  = decltype(row_tile_tag)::value;
        constexpr int MW = decltype(m_tag)::value;
        constexpr int MB = decltype(min_blk_tag)::value;
        gemm_dp4a_l1_mr_argmax_top2_kernel<FMT, MW, R, MB><<<num_blks, 128, 0, stream>>>(
            W, X_q8, X_s, tmp_blk_v1, tmp_blk_i1, tmp_blk_v2, N, K
        );
    };
    switch (M) {
        case 1:
            if (get_m1_min_blocks() >= 12) {
                run(std::integral_constant<int,4>{}, std::integral_constant<int,1>{}, std::integral_constant<int,10>{});
            } else {
                run(std::integral_constant<int,4>{}, std::integral_constant<int,1>{}, std::integral_constant<int,8>{});
            }
            break;
        case 2:  run(std::integral_constant<int,4>{}, std::integral_constant<int,2>{},  std::integral_constant<int,6>{}); break;
        case 4:  run(std::integral_constant<int,4>{}, std::integral_constant<int,4>{},  std::integral_constant<int,6>{}); break;
        case 8:  run(std::integral_constant<int,4>{}, std::integral_constant<int,8>{},  std::integral_constant<int,4>{}); break;
        case 16: run(std::integral_constant<int,4>{}, std::integral_constant<int,16>{}, std::integral_constant<int,2>{}); break;
        default: return;
    }
    argmax_top2_stage2_batch_kernel<<<M, 32, 0, stream>>>(tmp_blk_v1, tmp_blk_i1, tmp_blk_v2, num_blks, out_tok, out_margin);
}

} // namespace magatama
