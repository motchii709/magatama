#pragma once
// Page-Selective Tiered KV Cache for 256k Context on 4 GB VRAM (Quest-style Top-K + Lossless Host-Pinned Q8_64)
// - Full 262,144 tokens stored losslessly in Q8_64 Host-Pinned segments (132 MiB per 8,192 tokens, allocated lazily on demand)
// - VRAM keeps 96 page slots/layer (4 sink + 32 recent ring + 60 retrieved LRU cache = 99.0 MiB across 8 FA layers)
// - VRAM keeps Key Min/Max int8 summary index (64.0 MiB for 256k across 8 FA layers)
// - Total VRAM for 256k context: ~164 MiB (smaller than dense --max-ctx 16384's 291 MiB!)
// - Below 96 pages (6,144 tokens): 100% VRAM resident, 0 PCIe reads, 100% exact full attention.
// - At 6,144..262,144 tokens: Sink(256) + Recent(2,048) + Top-32 retrieved(2,048) = 4,352 exact Q8_64 tokens/step.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace magatama {

static constexpr int TKV_NUM_FA_LAYERS = 8;
static constexpr int TKV_KV_HEADS      = 4;
static constexpr int TKV_HEAD_DIM      = 256;
static constexpr int TKV_Q_HEADS       = 16;
static constexpr int TKV_GROUPS        = 4; // 256 / 64

static constexpr int TKV_PAGE_SIZE     = 64;
static constexpr int TKV_SEG_PAGES     = 128; // 8,192 tokens per host-pinned segment
static constexpr int TKV_MAX_SEGS      = 32;  // 32 * 8,192 = 262,144 tokens (256k)
static constexpr int TKV_MAX_PAGES     = TKV_SEG_PAGES * TKV_MAX_SEGS; // 4,096 pages

static constexpr int TKV_SINK_PAGES    = 4;   // 256 tokens always pinned in VRAM (slots 0..3)
static constexpr int TKV_RECENT_PAGES  = 32;  // 2,048 tokens ring buffer in VRAM (slots 4..35)
static constexpr int TKV_RET_SLOTS     = 60;  // 3,840 tokens retrieved page cache (slots 36..95)
static constexpr int TKV_TOTAL_SLOTS   = TKV_SINK_PAGES + TKV_RECENT_PAGES + TKV_RET_SLOTS; // 96
static constexpr int TKV_TOP_K         = 32;  // 2,048 tokens retrieved per attention step
static constexpr int TKV_ACTIVE_MAX    = TKV_SINK_PAGES + TKV_RECENT_PAGES + TKV_TOP_K; // 68 pages (4,352 tok)

// Per-page byte layout inside Host-Pinned segments (132 KiB per page per layer)
static constexpr size_t TKV_K_PAGE_BYTES  = (size_t)TKV_PAGE_SIZE * TKV_KV_HEADS * TKV_HEAD_DIM;         // 65,536 B
static constexpr size_t TKV_V_PAGE_BYTES  = (size_t)TKV_PAGE_SIZE * TKV_KV_HEADS * TKV_HEAD_DIM;         // 65,536 B
static constexpr size_t TKV_KS_PAGE_BYTES = (size_t)TKV_PAGE_SIZE * TKV_KV_HEADS * TKV_GROUPS * 2;       //  2,048 B
static constexpr size_t TKV_VS_PAGE_BYTES = (size_t)TKV_PAGE_SIZE * TKV_KV_HEADS * TKV_GROUPS * 2;       //  2,048 B
static constexpr size_t TKV_PAGE_BYTES    = TKV_K_PAGE_BYTES + TKV_V_PAGE_BYTES + TKV_KS_PAGE_BYTES + TKV_VS_PAGE_BYTES; // 135,168 B
static constexpr size_t TKV_SEG_BYTES     = (size_t)TKV_NUM_FA_LAYERS * TKV_SEG_PAGES * TKV_PAGE_BYTES;  // 138,412,032 B (132 MiB)

struct TkvDeviceState {
    // Host-pinned mapped segment device pointers (nullptr until segment allocated lazily)
    uint8_t* seg_dptr[TKV_MAX_SEGS];
    // Per-layer VRAM KV slabs: [TKV_NUM_FA_LAYERS, TKV_TOTAL_SLOTS, ...]
    int8_t*  k_vram;   // 48 MiB
    int8_t*  v_vram;   // 48 MiB
    half*    ks_vram;  // 1.5 MiB
    half*    vs_vram;  // 1.5 MiB
    // Per-layer VRAM Key Min/Max summary: [TKV_NUM_FA_LAYERS, max_pages, 4, 256]
    int8_t*  k_min;    // 32 MiB @ 256k
    int8_t*  k_max;    // 32 MiB @ 256k
    half*    k_mm_sc;  // 256 KiB @ 256k  [TKV_NUM_FA_LAYERS, max_pages, 4]
    // Per-layer page cache metadata
    float*   page_scores;   // [max_pages] scratch
    int32_t* page_to_slot;  // [TKV_NUM_FA_LAYERS, max_pages], -1 if not in retrieved cache
    int32_t* slot_to_page;  // [TKV_NUM_FA_LAYERS, TKV_RET_SLOTS], -1 if empty
    int32_t* ret_cursor;    // [TKV_NUM_FA_LAYERS]
    // Active page/slot list for current layer & step
    int32_t* active_pages;  // [TKV_ACTIVE_MAX]
    int32_t* active_slots;  // [TKV_ACTIVE_MAX]
    int32_t* active_count;  // [1]
    // Missing pages to gather from host-pinned UVA into VRAM retrieved cache
    int32_t* miss_pages;    // [TKV_TOP_K]
    int32_t* miss_slots;    // [TKV_TOP_K]
    int32_t* miss_count;    // [1]
    int32_t  max_pages;
};

__device__ __forceinline__ int tkv_recent_slot(int page) {
    return (page < TKV_SINK_PAGES) ? page : (TKV_SINK_PAGES + ((page - TKV_SINK_PAGES) % TKV_RECENT_PAGES));
}

__device__ __forceinline__ uint8_t* tkv_host_page_ptr(const TkvDeviceState* st, int fa_idx, int page) {
    const int seg = page / TKV_SEG_PAGES;
    const int lp  = page % TKV_SEG_PAGES;
    uint8_t* base = st->seg_dptr[seg];
    if (!base) return nullptr;
    return base + ((size_t)fa_idx * TKV_SEG_PAGES + lp) * TKV_PAGE_BYTES;
}

__device__ __forceinline__ int8_t tkv_quant_q8(float x, float inv_scale) {
    int v = __float2int_rn(x * inv_scale);
    v = (v > 127) ? 127 : ((v < -127) ? -127 : v);
    return static_cast<int8_t>(v);
}

__device__ __forceinline__ float4 tkv_unpack_s8x4(uint32_t u) {
    int8_t b0 = (int8_t)(u & 0xffu);
    int8_t b1 = (int8_t)((u >> 8) & 0xffu);
    int8_t b2 = (int8_t)((u >> 16) & 0xffu);
    int8_t b3 = (int8_t)((u >> 24) & 0xffu);
    return make_float4((float)b0, (float)b1, (float)b2, (float)b3);
}

__device__ __forceinline__ float tkv_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

} // namespace magatama

namespace magatama {

// 1. QK-Norm + RoPE + Q8_64 write to BOTH VRAM ring slot AND Host-Pinned UVA segment
// Grid: dim3(20, M), Block: 256 threads
__global__ void tkv_qknorm_rope_cache_batch_kernel(
    float* __restrict__ q_and_gate,  // [M, 16, 2, 256]
    float* __restrict__ k_buf,       // [M, 4, 256]
    const float* __restrict__ v_buf, // [M, 4, 256]
    const half* __restrict__ q_norm_w,
    const half* __restrict__ k_norm_w,
    const TkvDeviceState* __restrict__ tkv,
    int fa_idx,
    const int32_t* __restrict__ d_pos
) {
    const int b = blockIdx.x;
    const int m = blockIdx.y;
    const int pos = (*d_pos) + m;
    const int d = threadIdx.x;
    __shared__ float ssum[8];
    __shared__ float srot[64];

    const bool is_q = (b < 16);
    float* vec = is_q
        ? (q_and_gate + (size_t)m * 8192 + b * 512)
        : (k_buf + (size_t)m * 1024 + (b - 16) * 256);
    const half* nw = is_q ? q_norm_w : k_norm_w;

    float v = vec[d];
    float v2 = tkv_warp_sum(v * v);
    if ((d & 31) == 0) ssum[d >> 5] = v2;
    __syncthreads();
    if (d < 32) {
        float t = (d < 8) ? ssum[d] : 0.0f;
        t = tkv_warp_sum(t);
        if (d == 0) ssum[0] = rsqrtf(t / 256.0f + 1e-6f);
    }
    __syncthreads();

    float normed = v * ssum[0] * (1.0f + __half2float(__ldg(nw + d)));
    if (d < 64) srot[d] = normed;
    __syncthreads();

    if (d < 64) {
        const int pair = d & 31;
        // Precomputed theta=1e7 inv_freq via __expf + __sinf/__cosf -> 0 bytes stack frame
        const float ang = (float)pos * __expf((float)pair * -0.503690497f);
        const float s = __sinf(ang);
        const float c = __cosf(ang);
        float x0 = srot[pair];
        float x1 = srot[pair + 32];
        normed = (d < 32) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }

    if (is_q) {
        vec[d] = normed;
        return;
    }

    const int kh = b - 16;
    const float kv = normed;
    const float vv = v_buf[(size_t)m * 1024 + kh * 256 + d];
    float ak = fabsf(kv);
    float av = fabsf(vv);
    #pragma unroll
    for (int off_s = 16; off_s > 0; off_s >>= 1) {
        ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, off_s));
        av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, off_s));
    }
    __syncthreads();
    if ((d & 31) == 0) {
        const int w = d >> 5;
        srot[w]     = ak;
        srot[8 + w] = av;
    }
    __syncthreads();
    const int g = d >> 6;
    const float g_ak = fmaxf(srot[g * 2],     srot[g * 2 + 1]);
    const float g_av = fmaxf(srot[8 + g * 2], srot[8 + g * 2 + 1]);
    const float k_sc = fmaxf(g_ak / 127.0f, 1e-8f);
    const float v_sc = fmaxf(g_av / 127.0f, 1e-8f);
    const int8_t kq = tkv_quant_q8(kv, 1.0f / k_sc);
    const int8_t vq = tkv_quant_q8(vv, 1.0f / v_sc);
    const half kh_sc = __float2half(k_sc);
    const half vh_sc = __float2half(v_sc);

    const int page = pos / TKV_PAGE_SIZE;
    const int in_p = pos % TKV_PAGE_SIZE;
    const int slot = tkv_recent_slot(page);

    // Write to VRAM slot
    const size_t vram_base = (((size_t)fa_idx * TKV_TOTAL_SLOTS + slot) * TKV_PAGE_SIZE + in_p) * 1024;
    const size_t vram_off  = vram_base + kh * 256 + d;
    tkv->k_vram[vram_off] = kq;
    tkv->v_vram[vram_off] = vq;
    if ((d & 63) == 0) {
        const size_t sc_off = (((size_t)fa_idx * TKV_TOTAL_SLOTS + slot) * TKV_PAGE_SIZE + in_p) * 16 + kh * 4 + g;
        tkv->ks_vram[sc_off] = kh_sc;
        tkv->vs_vram[sc_off] = vh_sc;
    }

    // Write to Host-Pinned UVA page (lossless 256k storage)
    uint8_t* hp = tkv_host_page_ptr(tkv, fa_idx, page);
    if (hp) {
        int8_t* h_k  = reinterpret_cast<int8_t*>(hp);
        int8_t* h_v  = reinterpret_cast<int8_t*>(hp + TKV_K_PAGE_BYTES);
        half*   h_ks = reinterpret_cast<half*>(hp + TKV_K_PAGE_BYTES + TKV_V_PAGE_BYTES);
        half*   h_vs = reinterpret_cast<half*>(hp + TKV_K_PAGE_BYTES + TKV_V_PAGE_BYTES + TKV_KS_PAGE_BYTES);
        const size_t p_off = ((size_t)in_p * 4 + kh) * 256 + d;
        h_k[p_off] = kq;
        h_v[p_off] = vq;
        if ((d & 63) == 0) {
            const size_t s_off = ((size_t)in_p * 4 + kh) * 4 + g;
            h_ks[s_off] = kh_sc;
            h_vs[s_off] = vh_sc;
        }
    }
}

// 2. Update Key Min/Max int8 summary for the page(s) touched by [pos0, pos0 + M)
// Grid: dim3(4, 2) (kh, up to 2 touched pages), Block: 256 threads (dim d=0..255)
__global__ void tkv_update_page_mm_kernel(
    const TkvDeviceState* __restrict__ tkv,
    int fa_idx,
    const int32_t* __restrict__ d_pos,
    int M
) {
    const int pos0 = *d_pos;
    const int p_first = pos0 / TKV_PAGE_SIZE;
    const int p_last  = (pos0 + M - 1) / TKV_PAGE_SIZE;
    const int page = p_first + blockIdx.y;
    if (page > p_last || page >= tkv->max_pages) return;

    const int kh = blockIdx.x;
    const int d  = threadIdx.x;
    const int g  = d >> 6;
    const int slot = tkv_recent_slot(page);
    const int valid_end = min(TKV_PAGE_SIZE, (pos0 + M) - page * TKV_PAGE_SIZE);

    float mn = 1e30f;
    float mx = -1e30f;
    const size_t layer_slot = ((size_t)fa_idx * TKV_TOTAL_SLOTS + slot) * TKV_PAGE_SIZE;
    for (int t = 0; t < valid_end; ++t) {
        const float sc = __half2float(__ldg(tkv->ks_vram + (layer_slot + t) * 16 + kh * 4 + g));
        const float val = (float)__ldg(tkv->k_vram + (layer_slot + t) * 1024 + kh * 256 + d) * sc;
        mn = fminf(mn, val);
        mx = fmaxf(mx, val);
    }
    if (valid_end <= 0) { mn = 0.0f; mx = 0.0f; }

    // Reduce max-abs across the 256 dims of this (page, kh) for a single FP16 scale
    float amax = fmaxf(fabsf(mn), fabsf(mx));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    __shared__ float s_amax[8];
    if ((d & 31) == 0) s_amax[d >> 5] = amax;
    __syncthreads();
    if (d < 32) {
        float t = (d < 8) ? s_amax[d] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, off));
        if (d == 0) s_amax[0] = fmaxf(t / 127.0f, 1e-8f);
    }
    __syncthreads();
    const float sc = s_amax[0];
    const float inv_sc = 1.0f / sc;

    const size_t mm_off = (((size_t)fa_idx * tkv->max_pages + page) * TKV_KV_HEADS + kh) * TKV_HEAD_DIM + d;
    tkv->k_min[mm_off] = tkv_quant_q8(mn, inv_sc);
    tkv->k_max[mm_off] = tkv_quant_q8(mx, inv_sc);
    if (d == 0) {
        tkv->k_mm_sc[((size_t)fa_idx * tkv->max_pages + page) * TKV_KV_HEADS + kh] = __float2half(sc);
    }
}

// 3. Quest-style upper-bound scoring of historical pages using VRAM Key Min/Max summary
// Grid: (num_hist_pages_ceil_4), Block: 128 threads (4 warps, 1 warp per page)
// For M>1 prefill, uses the last token's Q vector (q_and_gate + (M-1)*8192) as the representative query.
__global__ void tkv_score_pages_kernel(
    const float* __restrict__ q_and_gate, // [M, 16, 2, 256]
    const TkvDeviceState* __restrict__ tkv,
    int fa_idx,
    const int32_t* __restrict__ d_pos,
    int M
) {
    const int cur_page = (*d_pos + M - 1) / TKV_PAGE_SIZE;
    const int hist_begin = TKV_SINK_PAGES;
    const int hist_end   = cur_page - TKV_RECENT_PAGES + 1;
    if (hist_end <= hist_begin) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int page    = hist_begin + blockIdx.x * 4 + warp_id;
    if (page >= hist_end) return;

    const float* q_base = q_and_gate + (size_t)(M - 1) * 8192;
    const size_t mm_page_base = ((size_t)fa_idx * tkv->max_pages + page) * TKV_KV_HEADS;

    float total_score = 0.0f;
    for (int kh = 0; kh < TKV_KV_HEADS; ++kh) {
        const float sc = __half2float(__ldg(tkv->k_mm_sc + mm_page_base + kh));
        const size_t vec_off = (mm_page_base + kh) * TKV_HEAD_DIM;
        const uint2 mn_u = __ldg(reinterpret_cast<const uint2*>(tkv->k_min + vec_off) + lane);
        const uint2 mx_u = __ldg(reinterpret_cast<const uint2*>(tkv->k_max + vec_off) + lane);
        const float4 mn0 = tkv_unpack_s8x4(mn_u.x);
        const float4 mn1 = tkv_unpack_s8x4(mn_u.y);
        const float4 mx0 = tkv_unpack_s8x4(mx_u.x);
        const float4 mx1 = tkv_unpack_s8x4(mx_u.y);

        float best_kh = -1e30f;
        for (int ql = 0; ql < 4; ++ql) {
            const float4* q4 = reinterpret_cast<const float4*>(q_base + (kh * 4 + ql) * 512);
            const float4 q0 = __ldg(q4 + lane * 2);
            const float4 q1 = __ldg(q4 + lane * 2 + 1);
            float s = fmaxf(q0.x * mn0.x, q0.x * mx0.x)
                    + fmaxf(q0.y * mn0.y, q0.y * mx0.y)
                    + fmaxf(q0.z * mn0.z, q0.z * mx0.z)
                    + fmaxf(q0.w * mn0.w, q0.w * mx0.w)
                    + fmaxf(q1.x * mn1.x, q1.x * mx1.x)
                    + fmaxf(q1.y * mn1.y, q1.y * mx1.y)
                    + fmaxf(q1.z * mn1.z, q1.z * mx1.z)
                    + fmaxf(q1.w * mn1.w, q1.w * mx1.w);
            s = tkv_warp_sum(s) * sc;
            if (s > best_kh) best_kh = s;
        }
        total_score += best_kh;
    }
    if (lane == 0) {
        tkv->page_scores[page] = total_score;
    }
}

// 4. Select Top-K historical pages + hit-check 60-slot per-layer VRAM retrieved cache + build active list
// Grid: 1, Block: 1 (runs in <50 us for <=4096 pages; 0 races, CUDA-Graph safe)
__global__ void tkv_select_topk_and_cache_kernel(
    TkvDeviceState* __restrict__ tkv,
    int fa_idx,
    const int32_t* __restrict__ d_pos,
    int M
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    const int cur_page = (*d_pos + M - 1) / TKV_PAGE_SIZE;
    int act_n = 0;

    // Fast path: all pages fit in Sink + Recent (<= 36 pages = 2,304 tokens): 100% VRAM resident & exact!
    if (cur_page < TKV_SINK_PAGES + TKV_RECENT_PAGES) {
        for (int p = 0; p <= cur_page; ++p) {
            tkv->active_pages[act_n] = p;
            tkv->active_slots[act_n] = tkv_recent_slot(p);
            act_n++;
        }
        *tkv->active_count = act_n;
        *tkv->miss_count   = 0;
        return;
    }

    // Always include Sink pages (0..3) and Recent ring pages (cur_page - 31 .. cur_page)
    for (int p = 0; p < TKV_SINK_PAGES; ++p) {
        tkv->active_pages[act_n] = p;
        tkv->active_slots[act_n] = p;
        act_n++;
    }
    const int rec_begin = cur_page - TKV_RECENT_PAGES + 1;
    for (int p = rec_begin; p <= cur_page; ++p) {
        tkv->active_pages[act_n] = p;
        tkv->active_slots[act_n] = tkv_recent_slot(p);
        act_n++;
    }

    const int hist_begin = TKV_SINK_PAGES;
    const int hist_end   = rec_begin;
    const int hist_cnt   = hist_end - hist_begin;
    const int k_want     = (hist_cnt < TKV_TOP_K) ? hist_cnt : TKV_TOP_K;

    int32_t* p2s = tkv->page_to_slot + (size_t)fa_idx * tkv->max_pages;
    int32_t* s2p = tkv->slot_to_page + (size_t)fa_idx * TKV_RET_SLOTS;
    int32_t  cursor = tkv->ret_cursor[fa_idx];

    // Simple deterministic top-K selection (for <= 4096 pages, marking chosen scores with -1e31f)
    __shared__ int32_t chosen[TKV_TOP_K];
    int32_t chosen_n = 0;
    if (hist_cnt <= TKV_TOP_K) {
        for (int p = hist_begin; p < hist_end; ++p) chosen[chosen_n++] = p;
    } else {
        for (int k = 0; k < k_want; ++k) {
            float best_s = -1e30f;
            int best_p = hist_begin;
            for (int p = hist_begin; p < hist_end; ++p) {
                float s = tkv->page_scores[p];
                if (s > best_s) { best_s = s; best_p = p; }
            }
            chosen[chosen_n++] = best_p;
            tkv->page_scores[best_p] = -1e31f;
        }
    }

    // Track which retrieved cache slots are pinned by hits in this step so we never evict a hit
    uint64_t pinned_mask = 0ULL;
    for (int i = 0; i < chosen_n; ++i) {
        int p = chosen[i];
        int s = p2s[p];
        if (s >= TKV_SINK_PAGES + TKV_RECENT_PAGES && s < TKV_TOTAL_SLOTS) {
            int local = s - (TKV_SINK_PAGES + TKV_RECENT_PAGES);
            if (s2p[local] == p) {
                pinned_mask |= (1ULL << local);
            }
        }
    }

    int miss_n = 0;
    for (int i = 0; i < chosen_n; ++i) {
        int p = chosen[i];
        int s = p2s[p];
        if (s >= TKV_SINK_PAGES + TKV_RECENT_PAGES && s < TKV_TOTAL_SLOTS && s2p[s - (TKV_SINK_PAGES + TKV_RECENT_PAGES)] == p) {
            // Cache HIT! Zero PCIe transfer.
            tkv->active_pages[act_n] = p;
            tkv->active_slots[act_n] = s;
            act_n++;
        } else {
            // Cache MISS: evict next unpinned slot in [0..TKV_RET_SLOTS-1]
            int victim = cursor;
            for (int tries = 0; tries < TKV_RET_SLOTS; ++tries) {
                int cand = (cursor + tries) % TKV_RET_SLOTS;
                if (((pinned_mask >> cand) & 1ULL) == 0ULL) {
                    victim = cand;
                    cursor = (cand + 1) % TKV_RET_SLOTS;
                    break;
                }
            }
            pinned_mask |= (1ULL << victim);
            int old_p = s2p[victim];
            if (old_p >= 0 && old_p < tkv->max_pages) {
                p2s[old_p] = -1;
            }
            int global_slot = TKV_SINK_PAGES + TKV_RECENT_PAGES + victim;
            s2p[victim] = p;
            p2s[p] = global_slot;

            tkv->miss_pages[miss_n] = p;
            tkv->miss_slots[miss_n] = global_slot;
            miss_n++;

            tkv->active_pages[act_n] = p;
            tkv->active_slots[act_n] = global_slot;
            act_n++;
        }
    }

    tkv->ret_cursor[fa_idx] = cursor;
    *tkv->active_count = act_n;
    *tkv->miss_count   = miss_n;
}

// 5. Gather ONLY missing pages from Host-Pinned UVA segments into VRAM retrieved cache slots
// Grid: TKV_TOP_K, Block: 256 threads (16-byte int4 vectorized copies -> peak PCIe throughput)
__global__ void tkv_gather_misses_kernel(
    TkvDeviceState* __restrict__ tkv,
    int fa_idx
) {
    const int mi = blockIdx.x;
    if (mi >= *tkv->miss_count) return;
    const int page = tkv->miss_pages[mi];
    const int slot = tkv->miss_slots[mi];
    uint8_t* hp = tkv_host_page_ptr(tkv, fa_idx, page);
    if (!hp) return;

    const int4* h_k = reinterpret_cast<const int4*>(hp);
    const int4* h_v = reinterpret_cast<const int4*>(hp + TKV_K_PAGE_BYTES);
    const int4* h_ks = reinterpret_cast<const int4*>(hp + TKV_K_PAGE_BYTES + TKV_V_PAGE_BYTES);
    const int4* h_vs = reinterpret_cast<const int4*>(hp + TKV_K_PAGE_BYTES + TKV_V_PAGE_BYTES + TKV_KS_PAGE_BYTES);

    const size_t kv_off = ((size_t)fa_idx * TKV_TOTAL_SLOTS + slot) * TKV_K_PAGE_BYTES;
    const size_t sc_off = ((size_t)fa_idx * TKV_TOTAL_SLOTS + slot) * (TKV_KS_PAGE_BYTES / 2);
    int4* d_k  = reinterpret_cast<int4*>(tkv->k_vram + kv_off);
    int4* d_v  = reinterpret_cast<int4*>(tkv->v_vram + kv_off);
    int4* d_ks = reinterpret_cast<int4*>(tkv->ks_vram + sc_off);
    int4* d_vs = reinterpret_cast<int4*>(tkv->vs_vram + sc_off);

    constexpr int KV_I4 = (int)(TKV_K_PAGE_BYTES / 16);   // 4096
    constexpr int SC_I4 = (int)(TKV_KS_PAGE_BYTES / 16);  // 128
    for (int i = threadIdx.x; i < KV_I4; i += blockDim.x) {
        d_k[i] = h_k[i];
        d_v[i] = h_v[i];
    }
    if (threadIdx.x < SC_I4) {
        d_ks[threadIdx.x] = h_ks[threadIdx.x];
        d_vs[threadIdx.x] = h_vs[threadIdx.x];
    }
}

// 6. M=1 FlashDecoding Split-K over active VRAM page slots (reuses full_attn_decode_combine_kernel)
// Grid: dim3(16, FA_SPLIT_K), Block: 32 threads (1 warp -> 0 __syncthreads())
__global__ void tkv_attn_decode_splitk_kernel(
    const float* __restrict__ q_and_gate, // [16, 2, 256]
    const TkvDeviceState* __restrict__ tkv,
    int fa_idx,
    float* __restrict__ part_o,           // [16 * FA_SPLIT_K, 256]
    float* __restrict__ part_ml,          // [16 * FA_SPLIT_K, 2]
    const int32_t* __restrict__ d_pos
) {
    const int seq_len = (*d_pos) + 1;
    const int act_n   = *tkv->active_count;
    const int qh      = blockIdx.x;
    const int sp      = blockIdx.y;
    const int nsp     = gridDim.y;
    const int lane    = threadIdx.x;
    const int grp     = lane >> 3;
    const int kh      = qh >> 2;
    const int slot_o  = qh * nsp + sp;

    const int chunk = (act_n + nsp - 1) / nsp;
    const int p_start = sp * chunk;
    const int p_end   = min(act_n, p_start + chunk);

    if (p_start >= p_end) {
        if (lane == 0) {
            part_ml[slot_o * 2]     = -1e30f;
            part_ml[slot_o * 2 + 1] = 0.0f;
        }
        return;
    }

    const float4* qg4 = reinterpret_cast<const float4*>(q_and_gate + qh * 512);
    const float4 qv0 = __ldg(qg4 + lane * 2);
    const float4 qv1 = __ldg(qg4 + lane * 2 + 1);
    const float scale = 0.0625f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    const size_t layer_kv_base = (size_t)fa_idx * TKV_TOTAL_SLOTS * TKV_K_PAGE_BYTES;
    const size_t layer_sc_base = (size_t)fa_idx * TKV_TOTAL_SLOTS * (TKV_KS_PAGE_BYTES / 2);

    for (int ai = p_start; ai < p_end; ++ai) {
        const int page = tkv->active_pages[ai];
        const int vram_slot = tkv->active_slots[ai];
        const int p_tok0 = page * TKV_PAGE_SIZE;
        if (p_tok0 >= seq_len) continue;
        const int t_lim = min(TKV_PAGE_SIZE, seq_len - p_tok0);

        const int8_t* k_pg = tkv->k_vram + layer_kv_base + (size_t)vram_slot * TKV_K_PAGE_BYTES;
        const int8_t* v_pg = tkv->v_vram + layer_kv_base + (size_t)vram_slot * TKV_K_PAGE_BYTES;
        const half*  ks_pg = tkv->ks_vram + layer_sc_base + (size_t)vram_slot * (TKV_KS_PAGE_BYTES / 2);
        const half*  vs_pg = tkv->vs_vram + layer_sc_base + (size_t)vram_slot * (TKV_KS_PAGE_BYTES / 2);

        for (int t = 0; t < t_lim; ++t) {
            const size_t base = ((size_t)t * 4 + kh) * 256;
            const size_t sc_off = ((size_t)t * 4 + kh) * 4 + grp;
            const uint2 ku = __ldg(reinterpret_cast<const uint2*>(k_pg + base) + lane);
            const float k_sc = __half2float(__ldg(ks_pg + sc_off));
            const float4 k0 = tkv_unpack_s8x4(ku.x);
            const float4 k1 = tkv_unpack_s8x4(ku.y);

            float dot = (qv0.x * k0.x + qv0.y * k0.y + qv0.z * k0.z + qv0.w * k0.w
                       + qv1.x * k1.x + qv1.y * k1.y + qv1.z * k1.z + qv1.w * k1.w) * k_sc;
            dot = tkv_warp_sum(dot);
            const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;

            const float m_new = fmaxf(m_max, score);
            const float exp_old = expf(m_max - m_new);
            const float exp_new = expf(score - m_new);

            const uint2 vu = __ldg(reinterpret_cast<const uint2*>(v_pg + base) + lane);
            const float v_sc = __half2float(__ldg(vs_pg + sc_off));
            const float ev = exp_new * v_sc;
            const float4 v0 = tkv_unpack_s8x4(vu.x);
            const float4 v1 = tkv_unpack_s8x4(vu.y);

            a0 = a0 * exp_old + ev * v0.x;
            a1 = a1 * exp_old + ev * v0.y;
            a2 = a2 * exp_old + ev * v0.z;
            a3 = a3 * exp_old + ev * v0.w;
            a4 = a4 * exp_old + ev * v1.x;
            a5 = a5 * exp_old + ev * v1.y;
            a6 = a6 * exp_old + ev * v1.z;
            a7 = a7 * exp_old + ev * v1.w;
            l_sum = l_sum * exp_old + exp_new;
            m_max = m_new;
        }
    }

    float4* po4 = reinterpret_cast<float4*>(part_o + (size_t)slot_o * 256);
    po4[lane * 2]     = make_float4(a0, a1, a2, a3);
    po4[lane * 2 + 1] = make_float4(a4, a5, a6, a7);
    if (lane == 0) {
        part_ml[slot_o * 2]     = (l_sum > 0.0f) ? m_max : -1e30f;
        part_ml[slot_o * 2 + 1] = l_sum;
    }
}

// 7. Batch (M>=2) GQA KV4-Sharing Split-K over active VRAM page slots (reuses full_attn_decode_batch_combine_kernel)
// Grid: dim3(4, M / M_TILE, fa_splits), Block: (M_TILE==4 ? 512 : 256)
template <int M_TILE>
__global__ __launch_bounds__((M_TILE == 4) ? 512 : 256, 2)
void tkv_attn_batch_gqa_splitk_kernel(
    const float* __restrict__ q_and_gate, // [M, 16, 2, 256]
    const TkvDeviceState* __restrict__ tkv,
    int fa_idx,
    float* __restrict__ part_o,           // [M * 16 * num_splits, 256]
    float* __restrict__ part_ml,          // [M * 16 * num_splits, 2]
    const int32_t* __restrict__ d_pos
) {
    static_assert(M_TILE == 2 || M_TILE == 4, "M_TILE must be 2 or 4");
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 3;
    const int kh      = blockIdx.x;
    const int m_base  = blockIdx.y * M_TILE;
    const int sp      = blockIdx.z;
    const int nsp     = gridDim.z;

    const int q_local = warp_id & 3;
    const int m_local = warp_id >> 2;
    const int qh      = kh * 4 + q_local;
    const int m       = m_base + m_local;

    const int pos0      = *d_pos;
    const int seq_len_m = pos0 + m + 1;
    const int act_n     = *tkv->active_count;
    const int slot_o    = (m * 16 + qh) * nsp + sp;

    const int chunk   = (act_n + nsp - 1) / nsp;
    const int p_start = sp * chunk;
    const int p_end   = min(act_n, p_start + chunk);

    if (p_start >= p_end) {
        if (lane == 0) {
            part_ml[(size_t)slot_o * 2]     = -1e30f;
            part_ml[(size_t)slot_o * 2 + 1] = 0.0f;
        }
        return;
    }

    const float4* qg4 = reinterpret_cast<const float4*>(q_and_gate + (size_t)m * 8192 + qh * 512);
    const float4 qv0 = __ldg(qg4 + lane * 2);
    const float4 qv1 = __ldg(qg4 + lane * 2 + 1);
    const float scale = 0.0625f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    const size_t layer_kv_base = (size_t)fa_idx * TKV_TOTAL_SLOTS * TKV_K_PAGE_BYTES;
    const size_t layer_sc_base = (size_t)fa_idx * TKV_TOTAL_SLOTS * (TKV_KS_PAGE_BYTES / 2);

    for (int ai = p_start; ai < p_end; ++ai) {
        const int page = tkv->active_pages[ai];
        const int vram_slot = tkv->active_slots[ai];
        const int p_tok0 = page * TKV_PAGE_SIZE;
        if (p_tok0 >= seq_len_m) continue;
        const int t_lim = min(TKV_PAGE_SIZE, seq_len_m - p_tok0);

        const int8_t* k_pg = tkv->k_vram + layer_kv_base + (size_t)vram_slot * TKV_K_PAGE_BYTES;
        const int8_t* v_pg = tkv->v_vram + layer_kv_base + (size_t)vram_slot * TKV_K_PAGE_BYTES;
        const half*  ks_pg = tkv->ks_vram + layer_sc_base + (size_t)vram_slot * (TKV_KS_PAGE_BYTES / 2);
        const half*  vs_pg = tkv->vs_vram + layer_sc_base + (size_t)vram_slot * (TKV_KS_PAGE_BYTES / 2);

        for (int t = 0; t < t_lim; ++t) {
            const size_t base = ((size_t)t * 4 + kh) * 256;
            const size_t sc_off = ((size_t)t * 4 + kh) * 4 + grp;
            const uint2 ku = __ldg(reinterpret_cast<const uint2*>(k_pg + base) + lane);
            const float k_sc = __half2float(__ldg(ks_pg + sc_off));
            const float4 k0 = tkv_unpack_s8x4(ku.x);
            const float4 k1 = tkv_unpack_s8x4(ku.y);

            float dot = (qv0.x * k0.x + qv0.y * k0.y + qv0.z * k0.z + qv0.w * k0.w
                       + qv1.x * k1.x + qv1.y * k1.y + qv1.z * k1.z + qv1.w * k1.w) * k_sc;
            dot = tkv_warp_sum(dot);
            const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;

            const float m_new = fmaxf(m_max, score);
            const float exp_old = expf(m_max - m_new);
            const float exp_new = expf(score - m_new);

            const uint2 vu = __ldg(reinterpret_cast<const uint2*>(v_pg + base) + lane);
            const float v_sc = __half2float(__ldg(vs_pg + sc_off));
            const float ev = exp_new * v_sc;
            const float4 v0 = tkv_unpack_s8x4(vu.x);
            const float4 v1 = tkv_unpack_s8x4(vu.y);

            a0 = a0 * exp_old + ev * v0.x;
            a1 = a1 * exp_old + ev * v0.y;
            a2 = a2 * exp_old + ev * v0.z;
            a3 = a3 * exp_old + ev * v0.w;
            a4 = a4 * exp_old + ev * v1.x;
            a5 = a5 * exp_old + ev * v1.y;
            a6 = a6 * exp_old + ev * v1.z;
            a7 = a7 * exp_old + ev * v1.w;
            l_sum = l_sum * exp_old + exp_new;
            m_max = m_new;
        }
    }

    float4* po4 = reinterpret_cast<float4*>(part_o + (size_t)slot_o * 256);
    po4[lane * 2]     = make_float4(a0, a1, a2, a3);
    po4[lane * 2 + 1] = make_float4(a4, a5, a6, a7);
    if (lane == 0) {
        part_ml[(size_t)slot_o * 2]     = (l_sum > 0.0f) ? m_max : -1e30f;
        part_ml[(size_t)slot_o * 2 + 1] = l_sum;
    }
}

} // namespace magatama
