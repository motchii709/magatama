#pragma once

// Native CUDA DFlash (z-lab/Qwen3.5-9B-DFlash) parallel block-diffusion drafter.
// Designed to be #included at the bottom of src/magatama_model.cu right after mtp_impl.cuh
// so it has zero-copy access to magatama::Qwen35Model, target->lm_head, target->h_embed_q/s,
// target->d_tap_buf, target->stream, launch_linear_prequant_m, swiglu_quant_q8_batch_kernel,
// and argmax_top2_stage1/stage2_kernel.

namespace magatama {

#include "../kernels/dflash_kernels.cuh"

struct DFlashLayer {
    const half* input_layernorm     = nullptr; // [4096] FP16 (standard RMSNorm)
    const half* post_attn_layernorm = nullptr; // [4096] FP16 (standard RMSNorm)

    QuantLinear q_proj;                        // [4096, 4096] (32 heads x 128, NO Q-gate)
    QuantLinear k_proj;                        // [1024, 4096] (8 heads x 128)
    QuantLinear v_proj;                        // [1024, 4096] (8 heads x 128)
    QuantLinear o_proj;                        // [4096, 4096]
    const half* q_norm              = nullptr; // [128] FP16 (standard RMSNorm)
    const half* k_norm              = nullptr; // [128] FP16 (standard RMSNorm)

    QuantLinear gate_proj;                     // [12288, 4096]
    QuantLinear up_proj;                       // [12288, 4096]
    QuantLinear down_proj;                     // [4096, 12288]

    // Per-layer FP16 KV cache views into DFlashDrafter::d_kv_slab ([max_ctx, 8, 128])
    half* k_cache = nullptr;
    half* v_cache = nullptr;
};

struct DFlashDrafter {
    static constexpr int   NUM_LAYERS     = 6;
    static constexpr int   HIDDEN         = 4096;
    static constexpr int   INTER          = 12288;
    static constexpr int   Q_HEADS        = 32;
    static constexpr int   KV_HEADS       = 8;
    static constexpr int   HEAD_DIM       = 128;
    static constexpr int   NUM_TAPS       = 8;
    static constexpr int   FC_IN          = 32768; // 8 * 4096
    static constexpr int   MAX_BLOCK      = 16;
    static constexpr int   MASK_TOKEN_ID  = 248077;
    static constexpr int   SLIDING_WINDOW = 4096;
    static constexpr float RMS_EPS        = 1e-6f;

    int max_ctx = 2048;
    int kv_len  = 0;

    Qwen35Model* target_ref = nullptr;
    uint8_t* d_global_slab = nullptr;
    uint8_t* d_layer_slab[NUM_LAYERS] = {};     // Resident per-layer GDDR6 slabs (nullptr if swapped)
    uint8_t* h_layer_swap_src[NUM_LAYERS] = {}; // Pinned Host slabs for swapped layers 0..swap_k-1
    int      swap_k = 0;
    uint64_t vram_slab_bytes = 0;

    // 69 DFlash weights (3 global + 6 * 11 per-layer)
    QuantLinear fc;                        // [4096, 32768]
    const half* hidden_norm = nullptr;     // [4096] FP16 (standard RMSNorm)
    const half* norm        = nullptr;     // [4096] FP16 (standard RMSNorm)
    DFlashLayer layers[NUM_LAYERS];

    // 6-layer FP16 KV cache slab: 6 * 2 * max_ctx * 8 * 128 * sizeof(half)
    // (24 MiB @ max_ctx=1024, 48 MiB @ max_ctx=2048)
    half* d_kv_slab = nullptr;

    // Dedicated DFlash scratch buffers (large MLP/logits/Q8 buffers reused from target)
    float* d_ctx_feat       = nullptr; // [16, 4096]
    int4*  d_fc_q8          = nullptr; // [16, 32768 / 16]
    float* d_fc_s           = nullptr; // [16, 32768 / 64] = [16, 512]
    float* d_df_x           = nullptr; // [16, 4096]
    float* d_df_q           = nullptr; // [16, 4096]
    float* d_df_k           = nullptr; // [16, 1024]
    float* d_df_v           = nullptr; // [16, 1024]
    float* d_arg_v2         = nullptr; // [32]
    float* d_out_margins    = nullptr; // [16]
    float* h_margins_pinned = nullptr; // [16]
    int32_t* d_pos_kv       = nullptr; // [3] = {pos, kv_len, total_kv_len}
    int32_t* h_pos_kv_pin   = nullptr; // [3]
    cudaGraphExec_t draft_graph_exec[3][2] = {};                // [b_idx: 4/8/16][has_margins: 0/1]
    cudaGraphExec_t draft_swap_layer_graph[3][NUM_LAYERS] = {}; // [b_idx][l] for l < swap_k
    cudaGraphExec_t draft_swap_suffix_graph[3][2] = {};         // [b_idx][has_margins] for l >= swap_k + lm_head
    cudaGraphExec_t ingest_graph_exec[5] = {};                  // [m_idx: 1/2/4/8/16] (swap_k == 0)
    cudaGraphExec_t ingest_swap_prefix_graph[5] = {};           // [m_idx] resident fc + hidden_norm
    cudaGraphExec_t ingest_swap_layer_graph[5][NUM_LAYERS] = {};// [m_idx][l] per-layer k_proj + v_proj + kv_store
    bool            draft_graph_failed[3][2] = {};              // Issue #99: avoid retrying failed capture every call
    bool            ingest_graph_failed[5]   = {};

    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
};

static inline int dflash_pad_m(int n) {
    if (n <= 1) return 1;
    if (n <= 2) return 2;
    if (n <= 4) return 4;
    if (n <= 8) return 8;
    return 16;
}

static inline void launch_dflash_concat8_quant(
    Qwen35Model* target,
    DFlashDrafter* df,
    int M_pad,
    int G
) {
    if (G == 64) {
        dim3 grid(DFlashDrafter::FC_IN / 64, M_pad);
        dflash_concat8_quant_kernel<64><<<grid, 64, 0, target->stream>>>(
            target->d_tap_buf,
            reinterpret_cast<int8_t*>(df->d_fc_q8),
            df->d_fc_s,
            df->d_pos_kv,
            Qwen35Model::MAX_BATCH
        );
    } else {
        dim3 grid(DFlashDrafter::FC_IN / 128, M_pad);
        dflash_concat8_quant_kernel<128><<<grid, 128, 0, target->stream>>>(
            target->d_tap_buf,
            reinterpret_cast<int8_t*>(df->d_fc_q8),
            df->d_fc_s,
            df->d_pos_kv,
            Qwen35Model::MAX_BATCH
        );
    }
}

static inline void launch_dflash_rmsnorm_std_quant_batch(
    Qwen35Model* target,
    float* d_x,
    const float* add_y,
    const half* w,
    float* out_fp32,
    int M,
    int G
) {
    if (G == 64) {
        dflash_rmsnorm_std_quant_batch_kernel<64><<<M, 256, 0, target->stream>>>(
            d_x, add_y, w, out_fp32,
            reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s,
            DFlashDrafter::HIDDEN, DFlashDrafter::RMS_EPS
        );
    } else {
        dflash_rmsnorm_std_quant_batch_kernel<128><<<M, 256, 0, target->stream>>>(
            d_x, add_y, w, out_fp32,
            reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s,
            DFlashDrafter::HIDDEN, DFlashDrafter::RMS_EPS
        );
    }
}

static inline void dflash_dequant_embed_row(
    const Qwen35Model* target,
    int32_t token_id,
    float* dst_row
) {
    const int8_t* qrow   = target->h_embed_q + (size_t)token_id * (size_t)target->hidden;
    const uint16_t* srow = target->h_embed_s + (size_t)token_id * (size_t)(target->hidden / 32);
    for (int g = 0; g < target->hidden / 32; ++g) {
        float sc = fp16_bits_to_f32(srow[g]);
        const int base = g * 32;
        for (int i = 0; i < 32; ++i) {
            dst_row[base + i] = (float)qrow[base + i] * sc;
        }
    }
}

} // namespace magatama

extern "C" {

MGTM_API void magatama_dflash_free(void* dflash_handle) {
    using namespace magatama;
    if (!dflash_handle) return;
    auto* df = static_cast<DFlashDrafter*>(dflash_handle);
    if (df->target_ref && df->swap_k > 0) {
        swap_ensure_target_all(df->target_ref);
        cudaStreamSynchronize(df->target_ref->stream);
        df->target_ref->swap_k = 0;
        df->target_ref->swap_base = 0;
        df->target_ref->dflash_owns_swap = false;
        df->target_ref->dflash_prefetch_inflight = false;
        df->target_ref->target_restore_inflight = false;
        for (int s = 0; s < Qwen35Model::MAX_SWAP_LAYERS; ++s) {
            df->target_ref->h_dflash_swap_src[s] = nullptr;
            df->target_ref->swap_dflash_bytes[s] = 0;
        }
        swap_destroy_batch_graphs(df->target_ref);
    }
    if (df->ev0) cudaEventDestroy(df->ev0);
    if (df->ev1) cudaEventDestroy(df->ev1);
    if (df->d_global_slab) cudaFree(df->d_global_slab);
    for (int l = 0; l < DFlashDrafter::NUM_LAYERS; ++l) {
        if (df->d_layer_slab[l]) cudaFree(df->d_layer_slab[l]);
        if (df->h_layer_swap_src[l]) cudaFreeHost(df->h_layer_swap_src[l]);
    }
    if (df->d_kv_slab) cudaFree(df->d_kv_slab);
    if (df->d_ctx_feat) cudaFree(df->d_ctx_feat);
    if (df->d_fc_q8) cudaFree(df->d_fc_q8);
    if (df->d_fc_s) cudaFree(df->d_fc_s);
    if (df->d_df_x) cudaFree(df->d_df_x);
    if (df->d_df_q) cudaFree(df->d_df_q);
    if (df->d_df_k) cudaFree(df->d_df_k);
    if (df->d_df_v) cudaFree(df->d_df_v);
    if (df->d_arg_v2) cudaFree(df->d_arg_v2);
    if (df->d_out_margins) cudaFree(df->d_out_margins);
    if (df->h_margins_pinned) cudaFreeHost(df->h_margins_pinned);
    if (df->d_pos_kv) cudaFree(df->d_pos_kv);
    if (df->h_pos_kv_pin) cudaFreeHost(df->h_pos_kv_pin);
    for (int b = 0; b < 3; ++b) {
        for (int m = 0; m < 2; ++m) {
            if (df->draft_graph_exec[b][m]) cudaGraphExecDestroy(df->draft_graph_exec[b][m]);
            if (df->draft_swap_suffix_graph[b][m]) cudaGraphExecDestroy(df->draft_swap_suffix_graph[b][m]);
        }
        for (int l = 0; l < DFlashDrafter::NUM_LAYERS; ++l) {
            if (df->draft_swap_layer_graph[b][l]) cudaGraphExecDestroy(df->draft_swap_layer_graph[b][l]);
        }
    }
    for (int mi = 0; mi < 5; ++mi) {
        if (df->ingest_graph_exec[mi]) cudaGraphExecDestroy(df->ingest_graph_exec[mi]);
        if (df->ingest_swap_prefix_graph[mi]) cudaGraphExecDestroy(df->ingest_swap_prefix_graph[mi]);
        for (int l = 0; l < DFlashDrafter::NUM_LAYERS; ++l) {
            if (df->ingest_swap_layer_graph[mi][l]) cudaGraphExecDestroy(df->ingest_swap_layer_graph[mi][l]);
        }
    }
    delete df;
}

MGTM_API int32_t magatama_dflash_reset(void* dflash_handle) {
    using namespace magatama;
    if (!dflash_handle) return -1;
    auto* df = static_cast<DFlashDrafter*>(dflash_handle);
    df->kv_len = 0;
    return 0;
}

MGTM_API int32_t magatama_dflash_crop_kv(void* dflash_handle, int32_t new_kv_len) {
    using namespace magatama;
    if (!dflash_handle) return -1;
    auto* df = static_cast<DFlashDrafter*>(dflash_handle);
    if (new_kv_len < 0 || new_kv_len > df->max_ctx) return -2;
    df->kv_len = new_kv_len;
    return 0;
}

MGTM_API int32_t magatama_dflash_get_kv_pos(void* dflash_handle) {
    using namespace magatama;
    if (!dflash_handle) return -1;
    return static_cast<DFlashDrafter*>(dflash_handle)->kv_len;
}

MGTM_API size_t magatama_dflash_kv_bytes(void* dflash_handle, int32_t prefix_len) {
    using namespace magatama;
    if (!dflash_handle || prefix_len < 0) return 0;
    auto* df = static_cast<DFlashDrafter*>(dflash_handle);
    if (prefix_len > df->max_ctx) return 0;
    const size_t num_subslabs = (size_t)DFlashDrafter::NUM_LAYERS * 2ULL;
    const size_t tok_bytes = (size_t)DFlashDrafter::KV_HEADS * DFlashDrafter::HEAD_DIM * sizeof(half);
    return num_subslabs * (size_t)prefix_len * tok_bytes;
}

MGTM_API int32_t magatama_dflash_export_kv(
    void* dflash_handle,
    int32_t prefix_len,
    void* host_dst,
    size_t dst_bytes
) {
    using namespace magatama;
    if (!dflash_handle) return -1;
    auto* df = static_cast<DFlashDrafter*>(dflash_handle);
    if (!df->d_kv_slab || !df->target_ref) return -1;
    if (prefix_len < 0 || prefix_len > df->max_ctx) return -2;
    if (prefix_len == 0) return 0;
    const size_t need = magatama_dflash_kv_bytes(dflash_handle, prefix_len);
    if (!host_dst || dst_bytes < need) return -3;

    const size_t num_subslabs = (size_t)DFlashDrafter::NUM_LAYERS * 2ULL;
    const size_t tok_bytes    = (size_t)DFlashDrafter::KV_HEADS * DFlashDrafter::HEAD_DIM * sizeof(half);
    const size_t width_bytes  = (size_t)prefix_len * tok_bytes;
    const size_t dev_pitch    = (size_t)df->max_ctx * tok_bytes;
    cudaStream_t stream       = df->target_ref->stream;

    if (cudaMemcpy2DAsync(host_dst, width_bytes, df->d_kv_slab, dev_pitch,
                          width_bytes, num_subslabs, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return -4;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        return -5;
    }
    return 0;
}

MGTM_API int32_t magatama_dflash_import_kv(
    void* dflash_handle,
    int32_t prefix_len,
    const void* host_src,
    size_t src_bytes
) {
    using namespace magatama;
    if (!dflash_handle) return -1;
    auto* df = static_cast<DFlashDrafter*>(dflash_handle);
    if (!df->d_kv_slab || !df->target_ref) return -1;
    if (prefix_len < 0 || prefix_len > df->max_ctx) return -2;
    if (prefix_len == 0) {
        df->kv_len = 0;
        return 0;
    }
    const size_t need = magatama_dflash_kv_bytes(dflash_handle, prefix_len);
    if (!host_src || src_bytes < need) return -3;

    const size_t num_subslabs = (size_t)DFlashDrafter::NUM_LAYERS * 2ULL;
    const size_t tok_bytes    = (size_t)DFlashDrafter::KV_HEADS * DFlashDrafter::HEAD_DIM * sizeof(half);
    const size_t width_bytes  = (size_t)prefix_len * tok_bytes;
    const size_t dev_pitch    = (size_t)df->max_ctx * tok_bytes;
    cudaStream_t stream       = df->target_ref->stream;

    if (cudaMemcpy2DAsync(df->d_kv_slab, dev_pitch, host_src, width_bytes,
                          width_bytes, num_subslabs, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return -4;
    }
    df->kv_len = prefix_len;
    return 0;
}

MGTM_API int32_t magatama_dflash_load(
    void* target_handle,
    const char* dflash_mgtm_path,
    int32_t max_ctx,
    void** out_dflash_handle
) {
    using namespace magatama;
    if (!target_handle || !dflash_mgtm_path || !out_dflash_handle) return -1;
    auto* target = static_cast<Qwen35Model*>(target_handle);
    if (max_ctx <= 0) max_ctx = target->max_ctx;
    if (max_ctx < 64) max_ctx = 64;
    if (max_ctx > 65536) max_ctx = 65536;

    FILE* fp = mgtm_fopen_utf8(dflash_mgtm_path, "rb");
    if (!fp) return -2;

    if (mgtm_fseek64(fp, 0, SEEK_END) != 0) { std::fclose(fp); return -3; }
    int64_t fsz_raw = mgtm_ftell64(fp);
    if (fsz_raw < (int64_t)sizeof(MgtmHeaderRaw) || mgtm_fseek64(fp, 0, SEEK_SET) != 0) {
        std::fclose(fp); return -3;
    }
    const uint64_t file_size = (uint64_t)fsz_raw;

    MgtmHeaderRaw hdr;
    if (std::fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) { std::fclose(fp); return -3; }
    if (std::memcmp(hdr.magic, "MGTM\0\0\0\0", 8) != 0 || hdr.version != 1 || hdr.vram_size == 0) {
        std::fclose(fp); return -4;
    }
    if (hdr.tensor_count == 0 || hdr.tensor_count > 65536 || hdr.strtab_size > (64ULL << 20)) {
        std::fclose(fp); return -4;
    }
    const uint64_t dir_bytes = (uint64_t)hdr.tensor_count * sizeof(MgtmTensorDescRaw);
    if (!mgtm_range_in_file(hdr.dir_offset, dir_bytes, file_size) ||
        !mgtm_range_in_file(hdr.strtab_offset, hdr.strtab_size, file_size) ||
        !mgtm_range_in_file(hdr.vram_offset, hdr.vram_size, file_size)) {
        std::fclose(fp); return -4;
    }

    std::vector<MgtmTensorDescRaw> descs(hdr.tensor_count);
    if (mgtm_fseek64(fp, (int64_t)hdr.dir_offset, SEEK_SET) != 0 ||
        std::fread(descs.data(), sizeof(MgtmTensorDescRaw), hdr.tensor_count, fp) != hdr.tensor_count) {
        std::fclose(fp); return -5;
    }

    std::vector<char> strtab(hdr.strtab_size);
    if (hdr.strtab_size > 0 &&
        (mgtm_fseek64(fp, (int64_t)hdr.strtab_offset, SEEK_SET) != 0 ||
         std::fread(strtab.data(), 1, hdr.strtab_size, fp) != hdr.strtab_size)) {
        std::fclose(fp); return -6;
    }

    for (const auto& d : descs) {
        if ((uint64_t)d.name_offset > hdr.strtab_size ||
            (uint64_t)d.name_len > hdr.strtab_size - (uint64_t)d.name_offset) {
            std::fclose(fp); return -6;
        }
        uint64_t sz = d.padded_bytes ? d.padded_bytes : d.data_bytes;
        if (d.data_bytes > sz || !mgtm_range_in_file(d.data_offset, sz, file_size)) {
            std::fclose(fp); return -6;
        }
    }

    auto* df = new DFlashDrafter();
    df->max_ctx = max_ctx;
    df->kv_len  = 0;
    df->vram_slab_bytes = hdr.vram_size;
    df->target_ref = target;

    // 1. Allocate KV cache & scratch buffers FIRST so free VRAM reflects real GDDR6 headroom
    constexpr size_t MB = DFlashDrafter::MAX_BLOCK;
    const size_t kv_per_side = (size_t)max_ctx * DFlashDrafter::KV_HEADS * DFlashDrafter::HEAD_DIM;
    const size_t kv_total    = (size_t)DFlashDrafter::NUM_LAYERS * 2ULL * kv_per_side;

    if (cudaMalloc(&df->d_kv_slab, kv_total * sizeof(half)) != cudaSuccess ||
        cudaMalloc(&df->d_ctx_feat, MB * DFlashDrafter::HIDDEN * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&df->d_fc_q8, MB * (DFlashDrafter::FC_IN / 16) * sizeof(int4)) != cudaSuccess ||
        cudaMalloc(&df->d_fc_s, MB * (DFlashDrafter::FC_IN / 64) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&df->d_df_x, MB * DFlashDrafter::HIDDEN * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&df->d_df_q, MB * DFlashDrafter::HIDDEN * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&df->d_df_k, MB * (DFlashDrafter::KV_HEADS * DFlashDrafter::HEAD_DIM) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&df->d_df_v, MB * (DFlashDrafter::KV_HEADS * DFlashDrafter::HEAD_DIM) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&df->d_arg_v2, 32 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&df->d_out_margins, MB * sizeof(float)) != cudaSuccess ||
        cudaMallocHost(&df->h_margins_pinned, MB * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&df->d_pos_kv, 3 * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&df->h_pos_kv_pin, 6 * sizeof(int32_t)) != cudaSuccess ||
        cudaEventCreate(&df->ev0) != cudaSuccess ||
        cudaEventCreate(&df->ev1) != cudaSuccess) {
        magatama_dflash_free(df); std::fclose(fp); return -14;
    }
    for (int l = 0; l < DFlashDrafter::NUM_LAYERS; ++l) {
        df->layers[l].k_cache = df->d_kv_slab + (size_t)(l * 2)     * kv_per_side;
        df->layers[l].v_cache = df->d_kv_slab + (size_t)(l * 2 + 1) * kv_per_side;
    }

    // 2. Partition DFlash tensors into 7 independent groups: 0..5 = per-layer, 6 = global (fc/norms)
    struct GroupEntry {
        size_t   desc_idx;
        uint64_t group_off;
        uint64_t bytes;
    };
    std::vector<GroupEntry> groups[DFlashDrafter::NUM_LAYERS + 1];
    uint64_t group_bytes[DFlashDrafter::NUM_LAYERS + 1] = {};
    for (size_t i = 0; i < descs.size(); ++i) {
        const auto& d = descs[i];
        if (d.location != 0) continue;
        std::string name(strtab.data() + d.name_offset, d.name_len);
        int g = DFlashDrafter::NUM_LAYERS; // default: global group 6
        if (name.rfind("layers.", 0) == 0) {
            const char* p = name.c_str() + 7;
            char* endp = nullptr;
            int l = (int)std::strtol(p, &endp, 10);
            if (l >= 0 && l < DFlashDrafter::NUM_LAYERS && endp && *endp == '.') g = l;
        }
        uint64_t off = (group_bytes[g] + 255ULL) & ~255ULL;
        uint64_t sz  = d.padded_bytes ? d.padded_bytes : d.data_bytes;
        groups[g].push_back({i, off, sz});
        group_bytes[g] = off + sz;
    }

    // Allocate staging buffer (max single tensor or 32 MiB)
    uint64_t max_tensor_sz = 0;
    for (const auto& d : descs) {
        uint64_t sz = d.padded_bytes ? d.padded_bytes : d.data_bytes;
        if (sz > max_tensor_sz) max_tensor_sz = sz;
    }
    const size_t stage_sz = (size_t)std::max<uint64_t>(4ULL << 20, std::min<uint64_t>(64ULL << 20, max_tensor_sz));
    uint8_t* stage = nullptr;
    if (cudaMallocHost(&stage, stage_sz) != cudaSuccess) {
        magatama_dflash_free(df); std::fclose(fp); return -9;
    }

    auto read_group_to_device = [&](int g, uint8_t* d_dst) -> bool {
        for (const auto& e : groups[g]) {
            const auto& d = descs[e.desc_idx];
            if (mgtm_fseek64(fp, (int64_t)d.data_offset, SEEK_SET) != 0) return false;
            uint64_t done = 0;
            while (done < e.bytes) {
                size_t chunk = (size_t)std::min<uint64_t>(stage_sz, e.bytes - done);
                if (std::fread(stage, 1, chunk, fp) != chunk) return false;
                if (cudaMemcpy(d_dst + e.group_off + done, stage, chunk, cudaMemcpyHostToDevice) != cudaSuccess) return false;
                done += chunk;
            }
        }
        return true;
    };

    auto read_group_to_host = [&](int g, uint8_t* h_dst) -> bool {
        for (const auto& e : groups[g]) {
            const auto& d = descs[e.desc_idx];
            if (mgtm_fseek64(fp, (int64_t)d.data_offset, SEEK_SET) != 0) return false;
            if (std::fread(h_dst + e.group_off, 1, (size_t)e.bytes, fp) != (size_t)e.bytes) return false;
        }
        return true;
    };

    // 3. Allocate global slab (fc + hidden_norm + norm, ~36-50 MiB) in GDDR6
    if (group_bytes[DFlashDrafter::NUM_LAYERS] == 0 ||
        cudaMalloc(&df->d_global_slab, (size_t)group_bytes[DFlashDrafter::NUM_LAYERS]) != cudaSuccess ||
        !read_group_to_device(DFlashDrafter::NUM_LAYERS, df->d_global_slab)) {
        cudaFreeHost(stage); magatama_dflash_free(df); std::fclose(fp); return -8;
    }

    // 4. Per-layer GDDR6 allocation from back (l=5 down to 0) so any swapped layers are 0..swap_k-1.
    //    Auto-policy: if all 6 layers fit in free GDDR6, keep 6/6 resident (swap_k=0).
    //    On tight <=6 GiB GPUs (e.g. 4 GB GTX 1650 under WDDM), cap swap_k at NUM_LAYERS-1 (5/6)
    //    so at least 1 layer stays resident and Target restore overlaps cleanly without stalling verify.
    //    Override anytime via MAGATAMA_DFLASH_SWAP_K=0..6.
    int forced_swap_k = -1;
    if (const char* env_sk = std::getenv("MAGATAMA_DFLASH_SWAP_K")) {
        forced_swap_k = std::atoi(env_sk);
        if (forced_swap_k < 0) forced_swap_k = 0;
        if (forced_swap_k > DFlashDrafter::NUM_LAYERS) forced_swap_k = DFlashDrafter::NUM_LAYERS;
    }
    if (forced_swap_k < 0) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        uint64_t total_layers_bytes = 0;
        for (int l = 0; l < DFlashDrafter::NUM_LAYERS; ++l) total_layers_bytes += group_bytes[l];
        const int32_t margin_mb = magatama_get_vram_margin_mb();
        const uint64_t margin_b = (uint64_t)(margin_mb > 0 ? margin_mb : 64) << 20;
        if (free_b >= total_layers_bytes + margin_b) {
            forced_swap_k = 0;
        } else {
            // Proactive WDDM VRAM budget guard (Issue #28): keep at least margin_b free by swapping overflow layers
            int fit_layers = 0;
            uint64_t acc = margin_b;
            for (int l = DFlashDrafter::NUM_LAYERS - 1; l >= 0; --l) {
                if (acc + group_bytes[l] <= free_b) { acc += group_bytes[l]; fit_layers++; }
                else break;
            }
            forced_swap_k = DFlashDrafter::NUM_LAYERS - fit_layers;
            std::fprintf(stderr,
                "[VRAM-GUARD][DFLASH] free=%.1f MiB, margin=%d MiB -> auto swap_k=%d/%d layers\n",
                (double)free_b / (1024.0 * 1024.0), margin_mb, forced_swap_k, DFlashDrafter::NUM_LAYERS);
        }
    }
    uint8_t* layer_gpu_base[DFlashDrafter::NUM_LAYERS] = {};
    int swap_k = forced_swap_k;
    for (int l = DFlashDrafter::NUM_LAYERS - 1; l >= forced_swap_k; --l) {
        if (cudaMalloc(&df->d_layer_slab[l], (size_t)group_bytes[l]) == cudaSuccess) {
            if (!read_group_to_device(l, df->d_layer_slab[l])) {
                cudaFreeHost(stage); magatama_dflash_free(df); std::fclose(fp); return -10;
            }
            layer_gpu_base[l] = df->d_layer_slab[l];
        } else {
            swap_k = l + 1;
            break;
        }
    }

    // 5. Bind contiguous overflow prefix 0..effective_swap_k-1 to Target layers swap_base..swap_base+swap_k-1
    //    (Bidirectional Ping-Pong): placing swap_base=6 overlaps Target restore during Target prefix layers 0..5
    //    while keeping 20+ suffix layers + lm_head so DFlash H2D prefetch finishes cleanly before draft under WDDM.
    int swap_base = (swap_k > 0) ? (std::min)(6, Qwen35Model::NUM_LAYERS - swap_k) : 0;
    if (const char* env_sb = std::getenv("MAGATAMA_DFLASH_SWAP_BASE")) {
        swap_base = std::atoi(env_sb);
        if (swap_base < 0) swap_base = 0;
        if (swap_base + swap_k > Qwen35Model::NUM_LAYERS) swap_base = Qwen35Model::NUM_LAYERS - swap_k;
    }
    auto window_fits = [&](int base_l, int count) -> int {
        int fit = 0;
        for (int s = 0; s < count && s < Qwen35Model::MAX_SWAP_LAYERS && (base_l + s) < Qwen35Model::NUM_LAYERS; ++s) {
            int tl = base_l + s;
            uint64_t t_span = target->layer_vram_exclusive[tl]
                ? (target->layer_vram_end[tl] - target->layer_vram_begin[tl]) : 0;
            if (t_span >= group_bytes[s] && group_bytes[s] > 0) fit++;
            else break;
        }
        return fit;
    };
    int effective_swap_k = window_fits(swap_base, swap_k);
    if (effective_swap_k < swap_k && swap_base != 0) {
        int fit0 = window_fits(0, swap_k);
        if (fit0 > effective_swap_k) {
            swap_base = 0;
            effective_swap_k = fit0;
        }
    }
    int shared_count = 0;
    for (int s = 0; s < swap_k; ++s) {
        if (s < effective_swap_k) {
            const int tl = swap_base + s;
            const size_t copy_bytes = (size_t)group_bytes[s]; // only save/restore bytes overwritten by DFlash
            if (!target->h_target_swap_src[s]) {
                if (cudaMallocHost(&target->h_target_swap_src[s], copy_bytes) != cudaSuccess) {
                    cudaFreeHost(stage); magatama_dflash_free(df); std::fclose(fp); return -11;
                }
                if (cudaMemcpy(target->h_target_swap_src[s], target->d_vram_slab + target->layer_vram_begin[tl],
                               copy_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    cudaFreeHost(stage); magatama_dflash_free(df); std::fclose(fp); return -11;
                }
            }
            if (cudaMallocHost(&df->h_layer_swap_src[s], copy_bytes) != cudaSuccess ||
                !read_group_to_host(s, df->h_layer_swap_src[s])) {
                cudaFreeHost(stage); magatama_dflash_free(df); std::fclose(fp); return -11;
            }
            layer_gpu_base[s]            = target->d_vram_slab + target->layer_vram_begin[tl];
            target->swap_vram[s]         = layer_gpu_base[s];
            target->swap_target_bytes[s] = copy_bytes;
            target->h_dflash_swap_src[s] = df->h_layer_swap_src[s];
            target->swap_dflash_bytes[s] = copy_bytes;
            shared_count++;
        } else {
            // Fallback: allocate directly in VRAM if Target layer cannot be shared
            if (cudaMalloc(&df->d_layer_slab[s], (size_t)group_bytes[s]) != cudaSuccess ||
                !read_group_to_device(s, df->d_layer_slab[s])) {
                cudaFreeHost(stage); magatama_dflash_free(df); std::fclose(fp); return -11;
            }
            layer_gpu_base[s] = df->d_layer_slab[s];
        }
    }
    cudaFreeHost(stage);
    std::fclose(fp);

    if (shared_count == effective_swap_k && effective_swap_k > 0) {
        // Keep tiny DeltaNet rollback weights (conv1d_w 64 KiB + A_log 128 B + dt_bias 128 B)
        // permanently resident so rollback_deltanet never reads swapped VRAM!
        if (!target->d_swap_dn_tiny) {
            constexpr size_t CONV_B = 8192 * 4 * sizeof(half);  // 65536 B
            constexpr size_t VEC_B  = 256;                      // 128 B aligned to 256 B
            constexpr size_t PER_L  = CONV_B + 2 * VEC_B;       // 66048 B (~64.5 KiB)
            if (cudaMalloc(&target->d_swap_dn_tiny, (size_t)Qwen35Model::MAX_SWAP_LAYERS * PER_L) == cudaSuccess) {
                for (int s = 0; s < effective_swap_k; ++s) {
                    auto& TL = target->layers[swap_base + s];
                    if (TL.is_full_attn) continue;
                    uint8_t* base = target->d_swap_dn_tiny + (size_t)s * PER_L;
                    cudaMemcpy(base,                  TL.conv1d_w, CONV_B,             cudaMemcpyDeviceToDevice);
                    cudaMemcpy(base + CONV_B,         TL.A_log,    32 * sizeof(float), cudaMemcpyDeviceToDevice);
                    cudaMemcpy(base + CONV_B + VEC_B, TL.dt_bias,  32 * sizeof(float), cudaMemcpyDeviceToDevice);
                    TL.conv1d_w = reinterpret_cast<const half*>(base);
                    TL.A_log    = reinterpret_cast<const float*>(base + CONV_B);
                    TL.dt_bias  = reinterpret_cast<const float*>(base + CONV_B + VEC_B);
                }
            }
        }
        df->swap_k = effective_swap_k;
        target->swap_k = effective_swap_k;
        target->swap_base = swap_base;
        target->dflash_owns_swap = false;
        target->dflash_prefetch_inflight = false;
        target->target_restore_inflight = false;
        swap_destroy_batch_graphs(target);
    }

    // 6. Resolve all 69 DFlash tensor GPU pointers inside their respective slabs
    for (int g = 0; g <= DFlashDrafter::NUM_LAYERS; ++g) {
        const uint8_t* base_ptr = (g == DFlashDrafter::NUM_LAYERS) ? df->d_global_slab : layer_gpu_base[g];
        for (const auto& e : groups[g]) {
            const auto& d = descs[e.desc_idx];
            std::string name(strtab.data() + d.name_offset, d.name_len);
            const uint8_t* ptr = base_ptr + e.group_off;
            int N = (int)d.shape[0];
            int K = (d.ndim >= 2) ? (int)d.shape[1] : 1;

            if (name == "fc.weight") {
                df->fc = make_quant_linear(ptr, d.dtype, N, K);
            } else if (name == "hidden_norm.weight") {
                df->hidden_norm = reinterpret_cast<const half*>(ptr);
            } else if (name == "norm.weight") {
                df->norm = reinterpret_cast<const half*>(ptr);
            } else if (name.rfind("layers.", 0) == 0) {
                const char* p = name.c_str() + 7;
                char* endp = nullptr;
                int l = (int)std::strtol(p, &endp, 10);
                if (l < 0 || l >= DFlashDrafter::NUM_LAYERS || !endp || *endp != '.') continue;
                std::string sub(endp + 1);
                auto& L = df->layers[l];
                if      (sub == "input_layernorm.weight")          L.input_layernorm     = reinterpret_cast<const half*>(ptr);
                else if (sub == "post_attention_layernorm.weight") L.post_attn_layernorm = reinterpret_cast<const half*>(ptr);
                else if (sub == "self_attn.q_proj.weight")         L.q_proj              = make_quant_linear(ptr, d.dtype, N, K);
                else if (sub == "self_attn.k_proj.weight")         L.k_proj              = make_quant_linear(ptr, d.dtype, N, K);
                else if (sub == "self_attn.v_proj.weight")         L.v_proj              = make_quant_linear(ptr, d.dtype, N, K);
                else if (sub == "self_attn.o_proj.weight")         L.o_proj              = make_quant_linear(ptr, d.dtype, N, K);
                else if (sub == "self_attn.q_norm.weight")         L.q_norm              = reinterpret_cast<const half*>(ptr);
                else if (sub == "self_attn.k_norm.weight")         L.k_norm              = reinterpret_cast<const half*>(ptr);
                else if (sub == "mlp.gate_proj.weight")            L.gate_proj           = make_quant_linear(ptr, d.dtype, N, K);
                else if (sub == "mlp.up_proj.weight")              L.up_proj             = make_quant_linear(ptr, d.dtype, N, K);
                else if (sub == "mlp.down_proj.weight")            L.down_proj           = make_quant_linear(ptr, d.dtype, N, K);
            }
        }
    }

    // Verify all 69 required DFlash tensors were resolved
    bool ok = (df->fc.dtype != 0 && df->hidden_norm != nullptr && df->norm != nullptr);
    for (int l = 0; l < DFlashDrafter::NUM_LAYERS && ok; ++l) {
        const auto& L = df->layers[l];
        ok = (L.input_layernorm != nullptr && L.post_attn_layernorm != nullptr &&
              L.q_proj.dtype != 0 && L.k_proj.dtype != 0 && L.v_proj.dtype != 0 && L.o_proj.dtype != 0 &&
              L.q_norm != nullptr && L.k_norm != nullptr &&
              L.gate_proj.dtype != 0 && L.up_proj.dtype != 0 && L.down_proj.dtype != 0);
    }
    if (!ok) {
        magatama_dflash_free(df);
        return -15;
    }

    size_t free_after = 0, total_after = 0;
    cudaMemGetInfo(&free_after, &total_after);
    std::printf(
        "[DFLASH-MEM] resident=%d/%d layers, shared_swap=%d/%d layers (target_layers=%d..%d, free_vram=%.1f MiB)\n",
        DFlashDrafter::NUM_LAYERS - df->swap_k, DFlashDrafter::NUM_LAYERS,
        df->swap_k, DFlashDrafter::NUM_LAYERS,
        df->swap_k > 0 ? target->swap_base : -1,
        df->swap_k > 0 ? (target->swap_base + df->swap_k - 1) : -1,
        (double)free_after / (1024.0 * 1024.0)
    );

    *out_dflash_handle = df;
    return 0;
}

static inline void dflash_emit_ingest_prefix(
    magatama::Qwen35Model* target,
    magatama::DFlashDrafter* df,
    int M_pad
) {
    using namespace magatama;
    const int g_fc = (df->fc.dtype == 10) ? 64 : 128;

    // 1. Concat 8 target taps [8, MAX_BATCH, 4096] -> [M_pad, 32768] Q8 -> fc [4096, 32768] (resident)
    launch_dflash_concat8_quant(target, df, M_pad, g_fc);
    launch_linear_prequant_m(target, df->fc, df->d_fc_q8, df->d_fc_s, df->d_ctx_feat, M_pad);

    // 2. Standard RMSNorm (hidden_norm) -> target_hidden (FP32 in target->d_norm + Q8 in target->d_x_q8/s)
    int g_cur = (df->layers[0].k_proj.dtype == 10) ? 64 : 128;
    launch_dflash_rmsnorm_std_quant_batch(
        target, df->d_ctx_feat, nullptr, df->hidden_norm, target->d_norm, M_pad, g_cur
    );
}

static inline void dflash_emit_ingest_layer(
    magatama::Qwen35Model* target,
    magatama::DFlashDrafter* df,
    int M_pad,
    int l
) {
    using namespace magatama;
    cudaStream_t stream = target->stream;
    const auto& L = df->layers[l];
    int g_cur = (l == 0)
        ? ((df->layers[0].k_proj.dtype == 10) ? 64 : 128)
        : ((df->layers[l - 1].v_proj.dtype == 10) ? 64 : 128);

    const int g_k = (L.k_proj.dtype == 10) ? 64 : 128;
    if (g_k != g_cur) {
        quantize_x_batch(target, target->d_norm, M_pad, DFlashDrafter::HIDDEN, g_k);
        g_cur = g_k;
    }
    launch_linear_prequant_m(target, L.k_proj, target->d_x_q8, target->d_x_s, df->d_df_k, M_pad);

    const int g_v = (L.v_proj.dtype == 10) ? 64 : 128;
    if (g_v != g_cur) {
        quantize_x_batch(target, target->d_norm, M_pad, DFlashDrafter::HIDDEN, g_v);
        g_cur = g_v;
    }
    launch_linear_prequant_m(target, L.v_proj, target->d_x_q8, target->d_x_s, df->d_df_v, M_pad);

    dflash_kv_norm_rope_store_kernel<<<dim3(DFlashDrafter::KV_HEADS, M_pad), DFlashDrafter::HEAD_DIM, 0, stream>>>(
        df->d_df_k, df->d_df_v, L.k_norm, L.k_cache, L.v_cache, df->d_pos_kv
    );
}

static inline void dflash_emit_ingest_body(
    magatama::Qwen35Model* target,
    magatama::DFlashDrafter* df,
    int M_pad
) {
    dflash_emit_ingest_prefix(target, df, M_pad);
    for (int l = 0; l < magatama::DFlashDrafter::NUM_LAYERS; ++l) {
        dflash_emit_ingest_layer(target, df, M_pad, l);
    }
}

static inline void dflash_emit_draft_layer(
    magatama::Qwen35Model* target,
    magatama::DFlashDrafter* df,
    int block_size,
    int l
) {
    using namespace magatama;
    cudaStream_t stream = target->stream;
    const auto& L = df->layers[l];
    const float* prev_proj = (l == 0) ? nullptr : target->d_proj;

    const int g_q = (L.q_proj.dtype == 10) ? 64 : 128;
    const bool kv_diff = (L.k_proj.dtype != L.q_proj.dtype) || (L.v_proj.dtype != L.q_proj.dtype);
    launch_dflash_rmsnorm_std_quant_batch(
        target, df->d_df_x, prev_proj, L.input_layernorm,
        kv_diff ? target->d_norm : nullptr, block_size, g_q
    );
    launch_linear_prequant_m(target, L.q_proj, target->d_x_q8, target->d_x_s, df->d_df_q, block_size);
    if (L.k_proj.dtype != L.q_proj.dtype) {
        quantize_x_batch(target, target->d_norm, block_size, DFlashDrafter::HIDDEN, (L.k_proj.dtype == 10) ? 64 : 128);
    }
    launch_linear_prequant_m(target, L.k_proj, target->d_x_q8, target->d_x_s, df->d_df_k, block_size);
    if (L.v_proj.dtype != L.k_proj.dtype) {
        quantize_x_batch(target, target->d_norm, block_size, DFlashDrafter::HIDDEN, (L.v_proj.dtype == 10) ? 64 : 128);
    }
    launch_linear_prequant_m(target, L.v_proj, target->d_x_q8, target->d_x_s, df->d_df_v, block_size);

    dflash_qknorm_rope_cache_noise_kernel<<<dim3(DFlashDrafter::Q_HEADS + DFlashDrafter::KV_HEADS, block_size), DFlashDrafter::HEAD_DIM, 0, stream>>>(
        df->d_df_q, df->d_df_k, df->d_df_v,
        L.q_norm, L.k_norm, L.k_cache, L.v_cache,
        df->d_pos_kv
    );

    const int g_o = (L.o_proj.dtype == 10) ? 64 : 128;
    const int sw  = (l < 5) ? DFlashDrafter::SLIDING_WINDOW : 0;
    dflash_noncausal_attn_quant_kernel<<<dim3(DFlashDrafter::Q_HEADS, block_size), DFlashDrafter::HEAD_DIM, 0, stream>>>(
        df->d_df_q, L.k_cache, L.v_cache,
        reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s,
        g_o, df->d_pos_kv, sw
    );
    launch_linear_prequant_m(target, L.o_proj, target->d_x_q8, target->d_x_s, target->d_proj, block_size);

    // SwiGLU MLP (fused residual add of o_proj into df->d_df_x)
    const int g_mlp = (L.gate_proj.dtype == 10) ? 64 : 128;
    const bool up_diff = (L.up_proj.dtype != L.gate_proj.dtype);
    launch_dflash_rmsnorm_std_quant_batch(
        target, df->d_df_x, target->d_proj, L.post_attn_layernorm,
        up_diff ? target->d_norm : nullptr, block_size, g_mlp
    );
    launch_linear_prequant_m(target, L.gate_proj, target->d_x_q8, target->d_x_s, target->d_mlp_gate, block_size);
    if (up_diff) {
        quantize_x_batch(target, target->d_norm, block_size, DFlashDrafter::HIDDEN, (L.up_proj.dtype == 10) ? 64 : 128);
    }
    launch_linear_prequant_m(target, L.up_proj, target->d_x_q8, target->d_x_s, target->d_mlp_up, block_size);

    const int g_dn = (L.down_proj.dtype == 10) ? 64 : 128;
    swiglu_quant_q8_batch_kernel<<<dim3(DFlashDrafter::INTER / 1024, block_size), 256, 0, stream>>>(
        target->d_mlp_gate, target->d_mlp_up,
        reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s, DFlashDrafter::INTER, g_dn
    );
    launch_linear_prequant_m(target, L.down_proj, target->d_x_q8, target->d_x_s, target->d_proj, block_size);
}

static inline void dflash_emit_draft_tail(
    magatama::Qwen35Model* target,
    magatama::DFlashDrafter* df,
    int block_size,
    int has_margins,
    int start_layer
) {
    using namespace magatama;
    for (int l = start_layer; l < DFlashDrafter::NUM_LAYERS; ++l) {
        dflash_emit_draft_layer(target, df, block_size, l);
    }

    // 3. Final standard RMSNorm (fused residual add) -> target->lm_head
    const int g_lm = (target->lm_head.dtype == 10) ? 64 : 128;
    launch_dflash_rmsnorm_std_quant_batch(
        target, df->d_df_x, target->d_proj, df->norm, nullptr, block_size, g_lm
    );

    if (!has_margins) {
        launch_linear_prequant_m_argmax(target, target->lm_head, target->d_x_q8, target->d_x_s, target->d_next_tok, block_size);
    } else {
        // Issue #33: 1-pass fused lm_head + top-2 margin (zero d_logits global writes)
        launch_linear_prequant_m_argmax_top2(
            target, target->lm_head, target->d_x_q8, target->d_x_s,
            target->d_next_tok, df->d_out_margins, block_size
        );
    }
}

MGTM_API int32_t magatama_dflash_ingest_ctx(
    void* target_handle,
    void* dflash_handle,
    int32_t num_tokens,
    int32_t pos0
) {
    using namespace magatama;
    if (!target_handle || !dflash_handle) return -1;
    if (num_tokens < 1 || num_tokens > DFlashDrafter::MAX_BLOCK) return -2;
    if (pos0 < 0) return -3;

    auto* target = static_cast<Qwen35Model*>(target_handle);
    auto* df     = static_cast<DFlashDrafter*>(dflash_handle);

    if (!target->d_tap_buf || target->num_taps < DFlashDrafter::NUM_TAPS) return -4;
    if (df->kv_len + num_tokens > df->max_ctx) return -5;

    cudaStream_t stream = target->stream;
    const int M_pad = dflash_pad_m(num_tokens);
    const int m_idx = (M_pad == 1) ? 0 : (M_pad == 2 ? 1 : (M_pad == 4 ? 2 : (M_pad == 8 ? 3 : 4)));

    if (df->swap_k <= 0) {
        if (!df->ingest_graph_exec[m_idx] && !df->ingest_graph_failed[m_idx]) {
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                dflash_emit_ingest_body(target, df, M_pad);
                if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr) {
                    if (cudaGraphInstantiate(&df->ingest_graph_exec[m_idx], graph, nullptr, nullptr, 0) != cudaSuccess) {
                        df->ingest_graph_exec[m_idx] = nullptr;
                        df->ingest_graph_failed[m_idx] = true;
                    }
                    cudaGraphDestroy(graph);
                } else {
                    df->ingest_graph_failed[m_idx] = true;
                }
            } else {
                df->ingest_graph_failed[m_idx] = true;
            }
        }
        dflash_set_pos_kv_kernel<<<1, 1, 0, stream>>>(df->d_pos_kv, pos0, df->kv_len, num_tokens);
        if (df->ingest_graph_exec[m_idx]) {
            cudaGraphLaunch(df->ingest_graph_exec[m_idx], stream);
        } else {
            dflash_emit_ingest_body(target, df, M_pad);
        }
    } else {
        if (!df->ingest_swap_prefix_graph[m_idx]) {
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                dflash_emit_ingest_prefix(target, df, M_pad);
                if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr) {
                    cudaGraphInstantiate(&df->ingest_swap_prefix_graph[m_idx], graph, nullptr, nullptr, 0);
                    cudaGraphDestroy(graph);
                }
            }
        }
        for (int l = 0; l < DFlashDrafter::NUM_LAYERS; ++l) {
            if (!df->ingest_swap_layer_graph[m_idx][l]) {
                cudaGraph_t graph = nullptr;
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    dflash_emit_ingest_layer(target, df, M_pad, l);
                    if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr) {
                        cudaGraphInstantiate(&df->ingest_swap_layer_graph[m_idx][l], graph, nullptr, nullptr, 0);
                        cudaGraphDestroy(graph);
                    }
                }
            }
        }

        // If DFlash layers are not yet on GPU or in-flight (e.g. during Prefill), bring them in now
        if (!target->dflash_prefetch_inflight && !target->dflash_owns_swap) {
            swap_ensure_dflash_all(target);
        }

        // Run resident fc + hidden_norm immediately without waiting on DFlash layer H2D!
        dflash_set_pos_kv_kernel<<<1, 1, 0, stream>>>(df->d_pos_kv, pos0, df->kv_len, num_tokens);
        if (df->ingest_swap_prefix_graph[m_idx]) {
            cudaGraphLaunch(df->ingest_swap_prefix_graph[m_idx], stream);
        } else {
            dflash_emit_ingest_prefix(target, df, M_pad);
        }

        // Per-layer wait for H2D prefetch before k_proj/v_proj
        for (int l = 0; l < DFlashDrafter::NUM_LAYERS; ++l) {
            if (l < df->swap_k && target->dflash_prefetch_inflight) {
                cudaStreamWaitEvent(stream, target->ev_dflash_layer_ready[l], 0);
            }
            if (df->ingest_swap_layer_graph[m_idx][l]) {
                cudaGraphLaunch(df->ingest_swap_layer_graph[m_idx][l], stream);
            } else {
                dflash_emit_ingest_layer(target, df, M_pad, l);
            }
        }
        target->dflash_prefetch_inflight = false;
    }

    df->kv_len += num_tokens;
    return 0;
}

MGTM_API int32_t magatama_dflash_draft(
    void* target_handle,
    void* dflash_handle,
    int32_t anchor_token,
    int32_t pos,
    int32_t block_size,
    int32_t* out_draft_tokens,
    float* out_draft_margins,
    float* out_draft_ms
) {
    using namespace magatama;
    if (!target_handle || !dflash_handle || !out_draft_tokens) return -1;
    if (anchor_token < 0 || anchor_token >= Qwen35Model::VOCAB) return -2;
    if (pos < 0) return -3;
    if (block_size <= 0) block_size = DFlashDrafter::MAX_BLOCK;
    if (!(block_size == 4 || block_size == 8 || block_size == 16)) return -4;

    auto* target = static_cast<Qwen35Model*>(target_handle);
    auto* df     = static_cast<DFlashDrafter*>(dflash_handle);

    if (df->kv_len + block_size > df->max_ctx) return -5;

    cudaStream_t stream = target->stream;
    const int num_drafts  = block_size - 1;
    const int b_idx       = (block_size == 4) ? 0 : (block_size == 8 ? 1 : 2);
    const int has_margins = out_draft_margins ? 1 : 0;

    if (df->swap_k <= 0) {
        if (!df->draft_graph_exec[b_idx][has_margins] && !df->draft_graph_failed[b_idx][has_margins]) {
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                dflash_emit_draft_tail(target, df, block_size, has_margins, 0);
                if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr) {
                    if (cudaGraphInstantiate(&df->draft_graph_exec[b_idx][has_margins], graph, nullptr, nullptr, 0) != cudaSuccess) {
                        df->draft_graph_exec[b_idx][has_margins] = nullptr;
                        df->draft_graph_failed[b_idx][has_margins] = true;
                    }
                    cudaGraphDestroy(graph);
                } else {
                    df->draft_graph_failed[b_idx][has_margins] = true;
                }
            } else {
                df->draft_graph_failed[b_idx][has_margins] = true;
            }
        }
    } else {
        for (int l = 0; l < df->swap_k; ++l) {
            if (!df->draft_swap_layer_graph[b_idx][l]) {
                cudaGraph_t graph = nullptr;
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    dflash_emit_draft_layer(target, df, block_size, l);
                    if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr) {
                        cudaGraphInstantiate(&df->draft_swap_layer_graph[b_idx][l], graph, nullptr, nullptr, 0);
                        cudaGraphDestroy(graph);
                    }
                }
            }
        }
        if (!df->draft_swap_suffix_graph[b_idx][has_margins]) {
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                dflash_emit_draft_tail(target, df, block_size, has_margins, df->swap_k);
                if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr) {
                    cudaGraphInstantiate(&df->draft_swap_suffix_graph[b_idx][has_margins], graph, nullptr, nullptr, 0);
                    cudaGraphDestroy(graph);
                }
            }
        }
    }

    // 1. Build noise block token IDs [anchor_token, MASK, ..., MASK] for compact Q8_0 H2D + GPU dequant (Issue #94)
    int32_t noise_tids[Qwen35Model::MAX_BATCH];
    noise_tids[0] = anchor_token;
    for (int m = 1; m < block_size; ++m) noise_tids[m] = DFlashDrafter::MASK_TOKEN_ID;

    // Kick full-duplex async D2H state snapshot on snap_stream now so it
    // overlaps 100% with DFlash draft compute & H2D weight swap!
    snapshot_kick_async(target);

    if (df->swap_k > 0 && !target->dflash_prefetch_inflight && !target->dflash_owns_swap) {
        swap_ensure_dflash_all(target);
    }

    cudaEventRecord(df->ev0, stream);
    dflash_set_pos_kv_kernel<<<1, 1, 0, stream>>>(df->d_pos_kv, pos, df->kv_len, df->kv_len + block_size);
    launch_embed_q8_async(target, noise_tids, block_size, df->d_df_x, stream);

    if (df->swap_k <= 0) {
        if (df->draft_graph_exec[b_idx][has_margins]) {
            cudaGraphLaunch(df->draft_graph_exec[b_idx][has_margins], stream);
        } else {
            dflash_emit_draft_tail(target, df, block_size, has_margins, 0);
        }
    } else {
        // Run swapped DFlash layers 0..swap_k-1 with per-layer prefetch wait, immediately pipelining Target restore!
        for (int l = 0; l < df->swap_k; ++l) {
            if (target->dflash_prefetch_inflight) {
                cudaStreamWaitEvent(stream, target->ev_dflash_layer_ready[l], 0);
            }
            if (df->draft_swap_layer_graph[b_idx][l]) {
                cudaGraphLaunch(df->draft_swap_layer_graph[b_idx][l], stream);
            } else {
                dflash_emit_draft_layer(target, df, block_size, l);
            }
            cudaEventRecord(target->ev_dflash_layer_done[l], stream);
            cudaStreamWaitEvent(target->copy_stream, target->ev_dflash_layer_done[l], 0);
            cudaMemcpyAsync(
                target->swap_vram[l], target->h_target_swap_src[l],
                target->swap_target_bytes[l], cudaMemcpyHostToDevice, target->copy_stream
            );
            cudaEventRecord(target->ev_target_layer_ready[l], target->copy_stream);
        }
        target->dflash_prefetch_inflight = false;
        target->target_restore_inflight = true;

        // Run remaining resident DFlash layers swap_k..5 + lm_head (overlaps with Target restore!)
        if (df->draft_swap_suffix_graph[b_idx][has_margins]) {
            cudaGraphLaunch(df->draft_swap_suffix_graph[b_idx][has_margins], stream);
        } else {
            dflash_emit_draft_tail(target, df, block_size, has_margins, df->swap_k);
        }
    }

    cudaMemcpyAsync(target->h_tok_pinned, target->d_next_tok + 1, (size_t)num_drafts * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    if (has_margins) {
        cudaMemcpyAsync(df->h_margins_pinned, df->d_out_margins + 1, (size_t)num_drafts * sizeof(float), cudaMemcpyDeviceToHost, stream);
    }

    cudaEventRecord(df->ev1, stream);
    cudaEventSynchronize(df->ev1);

    for (int i = 0; i < num_drafts; ++i) {
        out_draft_tokens[i] = target->h_tok_pinned[i];
        if (out_draft_margins) out_draft_margins[i] = df->h_margins_pinned[i];
    }
    if (out_draft_ms) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, df->ev0, df->ev1);
        *out_draft_ms = ms;
    }
    return 0;
}

MGTM_API int32_t magatama_dflash_warmup(
    void* target_handle,
    void* dflash_handle,
    int32_t has_margins
) {
    using namespace magatama;
    if (!target_handle || !dflash_handle) return -1;
    auto* target = static_cast<Qwen35Model*>(target_handle);
    auto* df     = static_cast<DFlashDrafter*>(dflash_handle);
    cudaStream_t stream = target->stream;
    const int hm = has_margins ? 1 : 0;

    // 1. Pre-capture Target batch graphs for M in {1, 2, 4, 8, 16} (both wl=0 for prefill/rollback and wl=1 for verify)
    const int ht_i = (target->num_taps > 0 && target->d_tap_buf != nullptr) ? 1 : 0;
    const int sd_i = (target->d_dn_qkv_save != nullptr && target->d_dn_ab_save != nullptr) ? 1 : 0;
    const int m_list[5]  = {1, 2, 4, 8, 16};
    const int mi_list[5] = {0, 1, 2, 3, 4};
    for (int k = 0; k < 5; ++k) {
        int M = m_list[k];
        int m_idx = mi_list[k];
        const int wl_max = (M == 16) ? 1 : 2;
        for (int wl_i = 0; wl_i < wl_max; ++wl_i) {
            const bool want_l = (wl_i != 0);
            if (target->swap_k <= 0) {
                cudaGraphExec_t& exec_ref = target->batch_graph_exec[m_idx][wl_i][ht_i][sd_i];
                if (!exec_ref) {
                    cudaGraph_t graph = nullptr;
                    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        record_forward_batch_range(target, 0, Qwen35Model::NUM_LAYERS, M, want_l, sd_i != 0);
                        if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph) {
                            cudaGraphInstantiate(&exec_ref, graph, nullptr, nullptr, 0);
                            cudaGraphDestroy(graph);
                        }
                    }
                }
            } else {
                const int sb = target->swap_base;
                const int se = sb + target->swap_k;
                if (sb > 0) {
                    cudaGraphExec_t& pg = target->batch_swap_prefix_graph[m_idx][ht_i][sd_i];
                    if (!pg) {
                        cudaGraph_t graph = nullptr;
                        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                            record_forward_batch_range(target, 0, sb, M, false, sd_i != 0);
                            if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph) {
                                cudaGraphInstantiate(&pg, graph, nullptr, nullptr, 0);
                                cudaGraphDestroy(graph);
                            }
                        }
                    }
                }
                for (int s = 0; s < target->swap_k; ++s) {
                    cudaGraphExec_t& lg = target->batch_swap_layer_graph[m_idx][s][ht_i][sd_i];
                    if (!lg) {
                        cudaGraph_t graph = nullptr;
                        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                            record_forward_batch_range(target, sb + s, sb + s + 1, M, false, sd_i != 0);
                            if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph) {
                                cudaGraphInstantiate(&lg, graph, nullptr, nullptr, 0);
                                cudaGraphDestroy(graph);
                            }
                        }
                    }
                }
                cudaGraphExec_t& sg = target->batch_swap_suffix_graph[m_idx][wl_i][ht_i][sd_i];
                if (!sg) {
                    cudaGraph_t graph = nullptr;
                    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        record_forward_batch_range(target, se, Qwen35Model::NUM_LAYERS, M, want_l, sd_i != 0);
                        if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph) {
                            cudaGraphInstantiate(&sg, graph, nullptr, nullptr, 0);
                            cudaGraphDestroy(graph);
                        }
                    }
                }
            }
        }
    }

    // 2. Pre-capture DFlash ingest graphs for M_pad in {1, 2, 4, 8, 16}
    if (target->d_tap_buf && target->num_taps >= DFlashDrafter::NUM_TAPS) {
        const int mp_list[5] = {1, 2, 4, 8, 16};
        for (int m_idx = 0; m_idx < 5; ++m_idx) {
            if (df->swap_k <= 0) {
                if (!df->ingest_graph_exec[m_idx]) {
                    cudaGraph_t graph = nullptr;
                    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        dflash_emit_ingest_body(target, df, mp_list[m_idx]);
                        if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr) {
                            cudaGraphInstantiate(&df->ingest_graph_exec[m_idx], graph, nullptr, nullptr, 0);
                            cudaGraphDestroy(graph);
                        }
                    }
                }
            } else {
                if (!df->ingest_swap_prefix_graph[m_idx]) {
                    cudaGraph_t graph = nullptr;
                    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        dflash_emit_ingest_prefix(target, df, mp_list[m_idx]);
                        if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr) {
                            cudaGraphInstantiate(&df->ingest_swap_prefix_graph[m_idx], graph, nullptr, nullptr, 0);
                            cudaGraphDestroy(graph);
                        }
                    }
                }
                for (int l = 0; l < DFlashDrafter::NUM_LAYERS; ++l) {
                    if (!df->ingest_swap_layer_graph[m_idx][l]) {
                        cudaGraph_t graph = nullptr;
                        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                            dflash_emit_ingest_layer(target, df, mp_list[m_idx], l);
                            if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr) {
                                cudaGraphInstantiate(&df->ingest_swap_layer_graph[m_idx][l], graph, nullptr, nullptr, 0);
                                cudaGraphDestroy(graph);
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Pre-capture DFlash draft graphs for block_size in {4, 8, 16} (Issue #77)
    const int bs_list[3] = {4, 8, 16};
    for (int b_idx = 0; b_idx < 3; ++b_idx) {
        int block_size = bs_list[b_idx];
        if (df->swap_k <= 0) {
            if (!df->draft_graph_exec[b_idx][hm]) {
                cudaGraph_t graph = nullptr;
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    dflash_emit_draft_tail(target, df, block_size, hm, 0);
                    if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr) {
                        cudaGraphInstantiate(&df->draft_graph_exec[b_idx][hm], graph, nullptr, nullptr, 0);
                        cudaGraphDestroy(graph);
                    }
                }
            }
        } else {
            for (int l = 0; l < df->swap_k; ++l) {
                if (!df->draft_swap_layer_graph[b_idx][l]) {
                    cudaGraph_t graph = nullptr;
                    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        dflash_emit_draft_layer(target, df, block_size, l);
                        if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr) {
                            cudaGraphInstantiate(&df->draft_swap_layer_graph[b_idx][l], graph, nullptr, nullptr, 0);
                            cudaGraphDestroy(graph);
                        }
                    }
                }
            }
            if (!df->draft_swap_suffix_graph[b_idx][hm]) {
                cudaGraph_t graph = nullptr;
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    dflash_emit_draft_tail(target, df, block_size, hm, df->swap_k);
                    if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr) {
                        cudaGraphInstantiate(&df->draft_swap_suffix_graph[b_idx][hm], graph, nullptr, nullptr, 0);
                        cudaGraphDestroy(graph);
                    }
                }
            }
        }
    }
    return 0;
}

} // extern "C"
