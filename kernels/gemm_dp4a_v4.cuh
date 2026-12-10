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

    if constexpr (FMT == QuantFmt::Q2_DP4A) {
        const uint32_t p = __ldg(W.w_q2_or_lo2 + elem_idx);
        w[0] = (int32_t)( p        & 0x03030303u);
        w[1] = (int32_t)((p >> 2)  & 0x03030303u);
        w[2] = (int32_t)((p >> 4)  & 0x03030303u);
        w[3] = (int32_t)((p >> 6)  & 0x03030303u);
        const int g_idx = (row * K_tiles + k_tile) * 8 + (lane >> 2);
        scale_w = __half2float(__ldg(W.scales + g_idx));
    } else if constexpr (FMT == QuantFmt::Q3_DP4A) {
        const uint32_t lo = __ldg(W.w_q2_or_lo2 + elem_idx);
        const uint32_t hi = (uint32_t)__ldg(W.w_q3_hi1 + elem_idx);

        constexpr uint32_t MAGIC_BIT2 = 0x00810204u;
        const uint32_t h0 = (( hi        & 0xFu) * MAGIC_BIT2) & 0x04040404u;
        const uint32_t h1 = (((hi >> 4)  & 0xFu) * MAGIC_BIT2) & 0x04040404u;
        const uint32_t h2 = (((hi >> 8)  & 0xFu) * MAGIC_BIT2) & 0x04040404u;
        const uint32_t h3 = (((hi >> 12) & 0xFu) * MAGIC_BIT2) & 0x04040404u;

        w[0] = (int32_t)(( lo       & 0x03030303u) | h0);
        w[1] = (int32_t)(((lo >> 2) & 0x03030303u) | h1);
        w[2] = (int32_t)(((lo >> 4) & 0x03030303u) | h2);
        w[3] = (int32_t)(((lo >> 6) & 0x03030303u) | h3);

        const int g_idx = (row * K_tiles + k_tile) * 4 + (lane >> 3);
        scale_w = __half2float(__ldg(W.scales + g_idx));
    } else {
        const uint2 p = __ldg(W.w_q4 + elem_idx);
        w[0] = (int32_t)( p.x       & 0x0F0F0F0Fu);
        w[1] = (int32_t)((p.x >> 4) & 0x0F0F0F0Fu);
        w[2] = (int32_t)( p.y       & 0x0F0F0F0Fu);
        w[3] = (int32_t)((p.y >> 4) & 0x0F0F0F0Fu);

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
    constexpr int ODD_BIAS        = (FMT == QuantFmt::Q2_DP4A) ? 3 :
                                    (FMT == QuantFmt::Q3_DP4A) ? 7 : 15;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g_in_t  = lane >> GROUP_SHIFT;

    const int base_row = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * ROW_TILE;
    const int K_tiles  = K >> 9;

    __shared__ int4    s_x[M_WIDTH][32];
    __shared__ int32_t s_sumx[M_WIDTH][32];
    __shared__ float   s_sx[M_WIDTH][GROUPS_PER_TILE];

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

    for (int kt = 0; kt < K_tiles; ++kt) {
        #pragma unroll
        for (int m = warp_id; m < M_WIDTH; m += WARPS_PER_BLOCK) {
            const int4 xv = __ldg(X_q8 + m * x_stride_i4 + kt * 32 + lane);
            s_x[m][lane] = xv;

            int32_t sx = 0;
            sx = __dp4a(0x01010101, xv.x, sx);
            sx = __dp4a(0x01010101, xv.y, sx);
            sx = __dp4a(0x01010101, xv.z, sx);
            sx = __dp4a(0x01010101, xv.w, sx);
            s_sumx[m][lane] = sx;

            if (lane < GROUPS_PER_TILE) {
                s_sx[m][lane] = __ldg(X_s + m * sx_stride + kt * GROUPS_PER_TILE + lane);
            }
        }
        __syncthreads();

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
            const int4    xv   = s_x[m][lane];
            const int32_t sumx = s_sumx[m][lane];
            const float   sx_m = s_sx[m][g_in_t];
            const int32_t bias_term = ODD_BIAS * sumx;

            #pragma unroll
            for (int r = 0; r < ROW_TILE; ++r) {
                int32_t dot_q = 0;
                dot_q = __dp4a(w[r][0], xv.x, dot_q);
                dot_q = __dp4a(w[r][1], xv.y, dot_q);
                dot_q = __dp4a(w[r][2], xv.z, dot_q);
                dot_q = __dp4a(w[r][3], xv.w, dot_q);

                const int32_t dot = (dot_q << 1) - bias_term;
                const float scale = __fmul_rn(sw[r], sx_m);
                acc[r][m] = __fmaf_rn(__int2float_rn(dot), scale, acc[r][m]);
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

        int32_t sumx = 0;
        sumx = __dp4a(0x01010101, xv.x, sumx);
        sumx = __dp4a(0x01010101, xv.y, sumx);
        sumx = __dp4a(0x01010101, xv.z, sumx);
        sumx = __dp4a(0x01010101, xv.w, sumx);
        const int32_t bias_term = ODD_BIAS * sumx;

        #pragma unroll
        for (int r = 0; r < ROW_TILE; ++r) {
            const int row = base_row + r;
            if (ROW_TILE == 1 || row < N) {
                int32_t w[4];
                float sw;
                load_and_unpack_16w<FMT>(W, row, kt, lane, K_tiles, w, sw);

                int32_t dot_q = 0;
                dot_q = __dp4a(w[0], xv.x, dot_q);
                dot_q = __dp4a(w[1], xv.y, dot_q);
                dot_q = __dp4a(w[2], xv.z, dot_q);
                dot_q = __dp4a(w[3], xv.w, dot_q);

                const int32_t dot = (dot_q << 1) - bias_term;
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

template <QuantFmt FMT>
inline void launch_gemm_dp4a_v4(
    const WeightView& W,
    const int4* X_q8,
    const float* X_s,
    float* Y_out,
    int M, int N, int K,
    cudaStream_t stream = 0
) {
    auto launch = [&](auto row_tile_tag, auto m_tag, auto min_blk_tag) {
        constexpr int R = decltype(row_tile_tag)::value;
        constexpr int MW = decltype(m_tag)::value;
        constexpr int MB = decltype(min_blk_tag)::value;
        dim3 grid((N + 4 * R - 1) / (4 * R));
        dim3 block(128);
        gemm_dp4a_multirow_kernel<FMT, MW, R, MB><<<grid, block, 0, stream>>>(
            W, X_q8, X_s, Y_out, N, K
        );
    };

    switch (M) {
        case 1: {
            constexpr int R = 1;
            constexpr int MB = 8;
            dim3 grid((N + 4 * R - 1) / (4 * R));
            dim3 block(128);
            gemv_dp4a_m1_kernel<FMT, R, MB><<<grid, block, 0, stream>>>(
                W, X_q8, X_s, Y_out, N, K
            );
            break;
        }
        case 2:  launch(std::integral_constant<int,2>{}, std::integral_constant<int,2>{},  std::integral_constant<int,4>{}); break;
        case 4:  launch(std::integral_constant<int,4>{}, std::integral_constant<int,4>{},  std::integral_constant<int,4>{}); break;
        case 8:  launch(std::integral_constant<int,4>{}, std::integral_constant<int,8>{},  std::integral_constant<int,2>{}); break;
        case 16: launch(std::integral_constant<int,4>{}, std::integral_constant<int,16>{}, std::integral_constant<int,2>{}); break;
        default: break;
    }
}

} // namespace magatama
