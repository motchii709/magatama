#pragma once

// Native CUDA MTP (Multi-Token Prediction) Drafter implementation for Magatama.
// Designed to be #included at the bottom of src/magatama_model.cu so it has
// zero-copy access to magatama::Qwen35Model, target->lm_head, target->h_embed_q/s,
// target->d_tap_buf, target->stream, and existing 0-spill kernels.

namespace magatama {

#include "../kernels/mtp_kernels.cuh"

struct MtpDrafter {
    int device_id = 0;
    int max_ctx = 2048;
    int kv_len  = 0;

    uint8_t* d_vram_slab = nullptr;
    uint64_t vram_slab_bytes = 0;

    // 15 MTP weights
    const half* pre_fc_norm_embedding = nullptr; // [4096]
    const half* pre_fc_norm_hidden    = nullptr; // [4096]
    QuantLinear fc;                              // [4096, 8192]

    const half* input_layernorm       = nullptr; // [4096]
    const half* post_attn_layernorm   = nullptr; // [4096]
    QuantLinear q_proj;                          // [8192, 4096]
    QuantLinear k_proj;                          // [1024, 4096]
    QuantLinear v_proj;                          // [1024, 4096]
    QuantLinear o_proj;                          // [4096, 4096]
    const half* q_norm                = nullptr; // [256]
    const half* k_norm                = nullptr; // [256]

    QuantLinear gate_proj;                       // [12288, 4096]
    QuantLinear up_proj;                         // [12288, 4096]
    QuantLinear down_proj;                       // [4096, 12288]
    const half* norm                  = nullptr; // [4096]

    // 1-layer Q8_64 KV cache ([2, max_ctx, 4, 256] INT8 + scales = 4.125 MiB @ max_ctx=2048)
    int8_t* d_kv_slab = nullptr;
    int8_t* d_k_cache = nullptr;
    int8_t* d_v_cache = nullptr;
    half*   d_kv_scale_slab = nullptr;
    half*   d_k_scale = nullptr;
    half*   d_v_scale = nullptr;

    // Tiny dedicated scratch (~32 KiB; all large buffers reused from target)
    float* d_mtp_emb         = nullptr; // [4096]
    float* d_mtp_x           = nullptr; // [4096]
    float* d_arg_v2          = nullptr; // [32]
    float* d_out_margin      = nullptr; // [1]
    float* h_margin_pinned   = nullptr; // [1]
    int32_t* d_pos_pair      = nullptr; // [2]: {rope_pos, cache_pos}
    int32_t* h_pos_pair_pin  = nullptr; // [2] pinned

    // Cached CUDA Graphs for 1-step MTP draft: [0]=no margin, [1]=with margin (Issue #70)
    cudaGraphExec_t graph_exec[2] = {nullptr, nullptr};
    bool            graph_failed[2] = {false, false};

    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
};

static inline void launch_mtp_concat_norm_quant(
    Qwen35Model* target,
    const float* d_emb,
    const float* d_hid,
    const half* w_emb,
    const half* w_hid,
    int G
) {
    if (G == 64) {
        mtp_concat_norm_quant_kernel<64><<<1, 256, 0, target->stream>>>(
            d_emb, d_hid, w_emb, w_hid,
            reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s,
            Qwen35Model::HIDDEN, Qwen35Model::RMS_EPS
        );
    } else {
        mtp_concat_norm_quant_kernel<128><<<1, 256, 0, target->stream>>>(
            d_emb, d_hid, w_emb, w_hid,
            reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s,
            Qwen35Model::HIDDEN, Qwen35Model::RMS_EPS
        );
    }
}

static inline void launch_mtp_rmsnorm_quant(
    Qwen35Model* target,
    float* d_x,
    const float* add_src,
    const half* w,
    float* y_fp32,
    int G
) {
    if (G == 64) {
        rmsnorm_gemma_quant_q8_kernel<64><<<1, 256, 0, target->stream>>>(
            d_x, add_src, w, y_fp32,
            reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s,
            Qwen35Model::HIDDEN, Qwen35Model::RMS_EPS
        );
    } else {
        rmsnorm_gemma_quant_q8_kernel<128><<<1, 256, 0, target->stream>>>(
            d_x, add_src, w, y_fp32,
            reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s,
            Qwen35Model::HIDDEN, Qwen35Model::RMS_EPS
        );
    }
}

} // namespace magatama

extern "C" {

MGTM_API void magatama_mtp_free(void* mtp_handle) {
    using namespace magatama;
    if (!mtp_handle) return;
    auto* mtp = static_cast<MtpDrafter*>(mtp_handle);
    cudaSetDevice(mtp->device_id);
    for (int i = 0; i < 2; ++i) {
        if (mtp->graph_exec[i]) cudaGraphExecDestroy(mtp->graph_exec[i]);
    }
    if (mtp->ev0) cudaEventDestroy(mtp->ev0);
    if (mtp->ev1) cudaEventDestroy(mtp->ev1);
    if (mtp->d_vram_slab) cudaFree(mtp->d_vram_slab);
    if (mtp->d_kv_slab) cudaFree(mtp->d_kv_slab);
    if (mtp->d_kv_scale_slab) cudaFree(mtp->d_kv_scale_slab);
    if (mtp->d_mtp_emb) cudaFree(mtp->d_mtp_emb);
    if (mtp->d_mtp_x) cudaFree(mtp->d_mtp_x);
    if (mtp->d_arg_v2) cudaFree(mtp->d_arg_v2);
    if (mtp->d_out_margin) cudaFree(mtp->d_out_margin);
    if (mtp->h_margin_pinned) cudaFreeHost(mtp->h_margin_pinned);
    if (mtp->d_pos_pair) cudaFree(mtp->d_pos_pair);
    if (mtp->h_pos_pair_pin) cudaFreeHost(mtp->h_pos_pair_pin);
    delete mtp;
}

MGTM_API int32_t magatama_mtp_reset(void* mtp_handle) {
    using namespace magatama;
    if (!mtp_handle) return -1;
    auto* mtp = static_cast<MtpDrafter*>(mtp_handle);
    mtp->kv_len = 0;
    return 0;
}

MGTM_API int32_t magatama_mtp_sync_kv_pos(void* mtp_handle, int32_t kv_len) {
    using namespace magatama;
    if (!mtp_handle) return -1;
    auto* mtp = static_cast<MtpDrafter*>(mtp_handle);
    if (kv_len < 0 || kv_len > mtp->max_ctx) return -2;
    mtp->kv_len = kv_len;
    return 0;
}

MGTM_API int32_t magatama_mtp_get_kv_pos(void* mtp_handle) {
    using namespace magatama;
    if (!mtp_handle) return -1;
    return static_cast<MtpDrafter*>(mtp_handle)->kv_len;
}

MGTM_API int32_t magatama_mtp_load(
    void* target_handle,
    const char* mtp_mgtm_path,
    int32_t max_ctx,
    void** out_mtp_handle
) {
    using namespace magatama;
    if (!target_handle || !mtp_mgtm_path || !out_mtp_handle) return -1;
    auto* target = static_cast<Qwen35Model*>(target_handle);
    if (max_ctx <= 0) max_ctx = target->max_ctx;
    if (max_ctx < 64) max_ctx = 64;
    if (max_ctx > 65536) max_ctx = 65536;

    FILE* fp = mgtm_fopen_utf8(mtp_mgtm_path, "rb");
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

    auto is_known_mgtm_dtype = [](uint16_t dt) -> bool {
        return dt == 0 || dt == 1 || dt == 2 || dt == 3 || dt == 10 || dt == 11 || dt == 12;
    };
    auto is_quant_dp4a_dtype = [](uint16_t dt) -> bool {
        return dt == 10 || dt == 11 || dt == 12;
    };

    for (const auto& d : descs) {
        if ((uint64_t)d.name_offset > hdr.strtab_size ||
            (uint64_t)d.name_len > hdr.strtab_size - (uint64_t)d.name_offset) {
            std::fclose(fp); return -6;
        }
        // Issue #90: validate dtype, location, ndim, 128B alignment, and VRAM/Host section bounds
        if (!is_known_mgtm_dtype(d.dtype) || d.ndim == 0 || d.ndim > 4 || d.location > 1) {
            std::fclose(fp); return -6;
        }
        uint64_t expected_pad = (d.data_bytes + 127ULL) & ~127ULL;
        if (d.padded_bytes != 0 && ((d.padded_bytes & 127ULL) != 0 || d.padded_bytes < expected_pad)) {
            std::fclose(fp); return -6;
        }
        uint64_t sz = d.padded_bytes ? d.padded_bytes : d.data_bytes;
        if (d.data_bytes > sz || !mgtm_range_in_file(d.data_offset, sz, file_size)) {
            std::fclose(fp); return -6;
        }
        if (d.location == 0) {
            if (d.data_offset < hdr.vram_offset) { std::fclose(fp); return -6; }
            uint64_t rel = d.data_offset - hdr.vram_offset;
            if (rel > hdr.vram_size || sz > hdr.vram_size - rel) {
                std::fclose(fp); return -6;
            }
        } else {
            if (hdr.host_size == 0 || d.data_offset < hdr.host_offset) { std::fclose(fp); return -6; }
            uint64_t rel = d.data_offset - hdr.host_offset;
            if (rel > hdr.host_size || sz > hdr.host_size - rel) {
                std::fclose(fp); return -6;
            }
        }
    }

    auto* mtp = new MtpDrafter();
    mtp->device_id = target->device_id;
    mtp->max_ctx = max_ctx;
    mtp->kv_len  = 0;
    mtp->vram_slab_bytes = hdr.vram_size;
    cudaSetDevice(mtp->device_id);

    if (cudaMalloc(&mtp->d_vram_slab, (size_t)hdr.vram_size) != cudaSuccess) {
        delete mtp; std::fclose(fp); return -8;
    }

    const size_t chunk_sz = (size_t)std::min<uint64_t>(32ULL * 1024 * 1024, hdr.vram_size);
    uint8_t* stage = nullptr;
    if (cudaMallocHost(&stage, chunk_sz) != cudaSuccess) {
        magatama_mtp_free(mtp); std::fclose(fp); return -9;
    }
    if (mgtm_fseek64(fp, (int64_t)hdr.vram_offset, SEEK_SET) != 0) {
        cudaFreeHost(stage); magatama_mtp_free(mtp); std::fclose(fp); return -10;
    }
    uint64_t copied = 0;
    while (copied < hdr.vram_size) {
        size_t to_read = (size_t)std::min<uint64_t>(chunk_sz, hdr.vram_size - copied);
        if (std::fread(stage, 1, to_read, fp) != to_read) {
            cudaFreeHost(stage); magatama_mtp_free(mtp); std::fclose(fp); return -10;
        }
        if (cudaMemcpy(mtp->d_vram_slab + copied, stage, to_read, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFreeHost(stage); magatama_mtp_free(mtp); std::fclose(fp); return -11;
        }
        copied += to_read;
    }
    cudaFreeHost(stage);
    std::fclose(fp);

    auto check_mtp_1d = [&](const MgtmTensorDescRaw& d, uint64_t exp0) -> bool {
        return d.dtype == 1 && d.ndim == 1 && d.shape[0] == exp0;
    };
    auto check_mtp_2d = [&](const MgtmTensorDescRaw& d, uint64_t exp0, uint64_t exp1) -> bool {
        return is_quant_dp4a_dtype(d.dtype) && d.ndim == 2 && d.shape[0] == exp0 && d.shape[1] == exp1;
    };
    bool shape_ok = true;
    for (const auto& d : descs) {
        if (d.location != 0) continue;
        std::string name(strtab.data() + d.name_offset, d.name_len);
        const uint8_t* ptr = mtp->d_vram_slab + (d.data_offset - hdr.vram_offset);
        int N = (int)d.shape[0];
        int K = (d.ndim >= 2) ? (int)d.shape[1] : 1;

        if (name == "mtp.pre_fc_norm_embedding.weight") {
            if (!check_mtp_1d(d, Qwen35Model::HIDDEN)) { shape_ok = false; break; }
            mtp->pre_fc_norm_embedding = reinterpret_cast<const half*>(ptr);
        } else if (name == "mtp.pre_fc_norm_hidden.weight") {
            if (!check_mtp_1d(d, Qwen35Model::HIDDEN)) { shape_ok = false; break; }
            mtp->pre_fc_norm_hidden = reinterpret_cast<const half*>(ptr);
        } else if (name == "mtp.fc.weight") {
            if (!check_mtp_2d(d, Qwen35Model::HIDDEN, Qwen35Model::HIDDEN * 2)) { shape_ok = false; break; }
            mtp->fc = make_quant_linear(ptr, d.dtype, N, K);
        } else if (name == "mtp.layers.0.input_layernorm.weight") {
            if (!check_mtp_1d(d, Qwen35Model::HIDDEN)) { shape_ok = false; break; }
            mtp->input_layernorm = reinterpret_cast<const half*>(ptr);
        } else if (name == "mtp.layers.0.post_attention_layernorm.weight") {
            if (!check_mtp_1d(d, Qwen35Model::HIDDEN)) { shape_ok = false; break; }
            mtp->post_attn_layernorm = reinterpret_cast<const half*>(ptr);
        } else if (name == "mtp.layers.0.self_attn.q_proj.weight") {
            if (!check_mtp_2d(d, Qwen35Model::Q_HEADS * Qwen35Model::HEAD_DIM * 2, Qwen35Model::HIDDEN)) { shape_ok = false; break; }
            mtp->q_proj = make_quant_linear(ptr, d.dtype, N, K);
        } else if (name == "mtp.layers.0.self_attn.k_proj.weight") {
            if (!check_mtp_2d(d, Qwen35Model::KV_HEADS * Qwen35Model::HEAD_DIM, Qwen35Model::HIDDEN)) { shape_ok = false; break; }
            mtp->k_proj = make_quant_linear(ptr, d.dtype, N, K);
        } else if (name == "mtp.layers.0.self_attn.v_proj.weight") {
            if (!check_mtp_2d(d, Qwen35Model::KV_HEADS * Qwen35Model::HEAD_DIM, Qwen35Model::HIDDEN)) { shape_ok = false; break; }
            mtp->v_proj = make_quant_linear(ptr, d.dtype, N, K);
        } else if (name == "mtp.layers.0.self_attn.o_proj.weight") {
            if (!check_mtp_2d(d, Qwen35Model::HIDDEN, Qwen35Model::Q_HEADS * Qwen35Model::HEAD_DIM)) { shape_ok = false; break; }
            mtp->o_proj = make_quant_linear(ptr, d.dtype, N, K);
        } else if (name == "mtp.layers.0.self_attn.q_norm.weight") {
            if (!check_mtp_1d(d, Qwen35Model::HEAD_DIM)) { shape_ok = false; break; }
            mtp->q_norm = reinterpret_cast<const half*>(ptr);
        } else if (name == "mtp.layers.0.self_attn.k_norm.weight") {
            if (!check_mtp_1d(d, Qwen35Model::HEAD_DIM)) { shape_ok = false; break; }
            mtp->k_norm = reinterpret_cast<const half*>(ptr);
        } else if (name == "mtp.layers.0.mlp.gate_proj.weight") {
            if (!check_mtp_2d(d, Qwen35Model::INTER, Qwen35Model::HIDDEN)) { shape_ok = false; break; }
            mtp->gate_proj = make_quant_linear(ptr, d.dtype, N, K);
        } else if (name == "mtp.layers.0.mlp.up_proj.weight") {
            if (!check_mtp_2d(d, Qwen35Model::INTER, Qwen35Model::HIDDEN)) { shape_ok = false; break; }
            mtp->up_proj = make_quant_linear(ptr, d.dtype, N, K);
        } else if (name == "mtp.layers.0.mlp.down_proj.weight") {
            if (!check_mtp_2d(d, Qwen35Model::HIDDEN, Qwen35Model::INTER)) { shape_ok = false; break; }
            mtp->down_proj = make_quant_linear(ptr, d.dtype, N, K);
        } else if (name == "mtp.norm.weight") {
            if (!check_mtp_1d(d, Qwen35Model::HIDDEN)) { shape_ok = false; break; }
            mtp->norm = reinterpret_cast<const half*>(ptr);
        }
    }
    if (!shape_ok) {
        magatama_mtp_free(mtp);
        return -15;
    }

    // Verify all 15 required MTP tensors were resolved
    if (!mtp->pre_fc_norm_embedding || !mtp->pre_fc_norm_hidden || mtp->fc.dtype == 0 ||
        !mtp->input_layernorm || !mtp->post_attn_layernorm ||
        mtp->q_proj.dtype == 0 || mtp->k_proj.dtype == 0 || mtp->v_proj.dtype == 0 || mtp->o_proj.dtype == 0 ||
        !mtp->q_norm || !mtp->k_norm ||
        mtp->gate_proj.dtype == 0 || mtp->up_proj.dtype == 0 || mtp->down_proj.dtype == 0 ||
        !mtp->norm) {
        magatama_mtp_free(mtp);
        return -15;
    }

    size_t kv_per_side = (size_t)max_ctx * Qwen35Model::KV_HEADS * Qwen35Model::HEAD_DIM;
    size_t kv_scale_per_side = (size_t)max_ctx * Qwen35Model::KV_HEADS * 4;
    if (cudaMalloc(&mtp->d_kv_slab, 2ULL * kv_per_side * sizeof(int8_t)) != cudaSuccess ||
        cudaMalloc(&mtp->d_kv_scale_slab, 2ULL * kv_scale_per_side * sizeof(half)) != cudaSuccess ||
        cudaMalloc(&mtp->d_mtp_emb, Qwen35Model::HIDDEN * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&mtp->d_mtp_x, Qwen35Model::HIDDEN * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&mtp->d_arg_v2, 32 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&mtp->d_out_margin, sizeof(float)) != cudaSuccess ||
        cudaMallocHost(&mtp->h_margin_pinned, sizeof(float)) != cudaSuccess ||
        cudaMalloc(&mtp->d_pos_pair, 2 * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&mtp->h_pos_pair_pin, 2 * sizeof(int32_t)) != cudaSuccess ||
        cudaEventCreate(&mtp->ev0) != cudaSuccess ||
        cudaEventCreate(&mtp->ev1) != cudaSuccess) {
        magatama_mtp_free(mtp);
        return -14;
    }
    mtp->d_k_cache = mtp->d_kv_slab;
    mtp->d_v_cache = mtp->d_kv_slab + kv_per_side;
    mtp->d_k_scale = mtp->d_kv_scale_slab;
    mtp->d_v_scale = mtp->d_kv_scale_slab + kv_scale_per_side;

    *out_mtp_handle = mtp;
    return 0;
}

MGTM_API int32_t magatama_mtp_draft(
    void* target_handle,
    void* mtp_handle,
    int32_t last_token,
    int32_t pos,
    int32_t tap_row_idx,
    int32_t num_drafts,
    int32_t* out_draft_tokens,
    float* out_draft_margins,
    float* out_draft_ms
) {
    using namespace magatama;
    if (!target_handle || !mtp_handle || !out_draft_tokens) return -1;
    if (last_token < 0 || last_token >= Qwen35Model::VOCAB) return -2;
    if (pos < 0 || num_drafts < 1) return -3;

    auto* target = static_cast<Qwen35Model*>(target_handle);
    auto* mtp    = static_cast<MtpDrafter*>(mtp_handle);

    if (!target->d_tap_buf || target->num_taps <= 0) return -4;
    if (tap_row_idx < 0 || tap_row_idx >= Qwen35Model::MAX_BATCH) return -5;
    if (mtp->kv_len + num_drafts > mtp->max_ctx) return -6;

    // Resolve hidden-state tap pointer (prefer layer 31 slot, fallback to slot 0)
    int slot = target->tap_layer_to_slot[Qwen35Model::NUM_LAYERS - 1];
    if (slot < 0) slot = 0;
    const float* d_hid0 = target->d_tap_buf
        + ((size_t)slot * Qwen35Model::MAX_BATCH + (size_t)tap_row_idx) * Qwen35Model::HIDDEN;

    cudaSetDevice(target->device_id);
    cudaStream_t stream = target->stream;
    cudaEventRecord(mtp->ev0, stream);

    const int g_fc  = (mtp->fc.dtype == 10) ? 64 : 128;
    const int g_q   = (mtp->q_proj.dtype == 10) ? 64 : 128;
    const int g_o   = (mtp->o_proj.dtype == 10) ? 64 : 128;
    const int g_mlp = (mtp->gate_proj.dtype == 10) ? 64 : 128;
    const int g_dn  = (mtp->down_proj.dtype == 10) ? 64 : 128;
    const int g_lm  = (target->lm_head.dtype == 10) ? 64 : 128;
    const bool kv_diff = (mtp->k_proj.dtype != mtp->q_proj.dtype) || (mtp->v_proj.dtype != mtp->q_proj.dtype);
    const bool up_diff = (mtp->up_proj.dtype != mtp->gate_proj.dtype);
    const bool want_margins = (out_draft_margins != nullptr);
    const int  gidx = want_margins ? 1 : 0;

    auto emit_mtp_step_body = [&]() {
        // 2. Concat(RMSNorm(emb), RMSNorm(hid)) -> Q8 -> mtp.fc [K=8192, N=4096]
        launch_mtp_concat_norm_quant(
            target, mtp->d_mtp_emb, mtp->d_mtp_x,
            mtp->pre_fc_norm_embedding, mtp->pre_fc_norm_hidden, g_fc
        );
        launch_linear_prequant(target, mtp->fc, mtp->d_mtp_x);

        // 3. mtp.layers.0 Full Attention (GQA 16:4 + Partial RoPE @ d_pos_pair[0] + MTP KV cache @ d_pos_pair[1])
        launch_mtp_rmsnorm_quant(
            target, mtp->d_mtp_x, nullptr, mtp->input_layernorm,
            kv_diff ? target->d_norm : nullptr, g_q
        );
        launch_linear_prequant(target, mtp->q_proj, target->d_qkv);
        if (mtp->k_proj.dtype != mtp->q_proj.dtype) {
            quantize_x(target, target->d_norm, Qwen35Model::HIDDEN, (mtp->k_proj.dtype == 10) ? 64 : 128);
        }
        launch_linear_prequant(target, mtp->k_proj, target->d_k);
        if (mtp->v_proj.dtype != mtp->k_proj.dtype) {
            quantize_x(target, target->d_norm, Qwen35Model::HIDDEN, (mtp->v_proj.dtype == 10) ? 64 : 128);
        }
        launch_linear_prequant(target, mtp->v_proj, target->d_v);

        full_attn_qknorm_rope_cache_mtp_kernel<<<20, 256, 0, stream>>>(
            target->d_qkv, target->d_k, target->d_v,
            mtp->q_norm, mtp->k_norm,
            mtp->d_k_cache, mtp->d_v_cache,
            mtp->d_k_scale, mtp->d_v_scale,
            mtp->d_pos_pair
        );
        // Issue #79: use 8K Split-KV FlashDecoding for long contexts (matching target decode),
        // and barrier-free 1-warp/head full_attn_decode_kernel for short contexts.
        if (mtp->max_ctx >= 8192 && target->d_fa_part_o && target->d_fa_part_ml) {
            full_attn_decode_splitk_kernel<<<dim3(16, Qwen35Model::FA_SPLIT_K), 32, 0, stream>>>(
                target->d_qkv, mtp->d_k_cache, mtp->d_v_cache,
                mtp->d_k_scale, mtp->d_v_scale,
                target->d_fa_part_o, target->d_fa_part_ml,
                mtp->d_pos_pair + 1
            );
            full_attn_decode_combine_kernel<<<16, 32, 0, stream>>>(
                target->d_qkv, target->d_fa_part_o, target->d_fa_part_ml, Qwen35Model::FA_SPLIT_K,
                reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s, g_o
            );
        } else {
            full_attn_decode_kernel<<<16, 32, 0, stream>>>(
                target->d_qkv, mtp->d_k_cache, mtp->d_v_cache,
                mtp->d_k_scale, mtp->d_v_scale,
                reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s,
                g_o, mtp->d_pos_pair + 1
            );
        }
        launch_linear_prequant(target, mtp->o_proj, target->d_proj);

        // 4. mtp.layers.0 SwiGLU MLP (fused residual add into mtp->d_mtp_x)
        launch_mtp_rmsnorm_quant(
            target, mtp->d_mtp_x, target->d_proj, mtp->post_attn_layernorm,
            up_diff ? target->d_norm : nullptr, g_mlp
        );
        launch_linear_prequant(target, mtp->gate_proj, target->d_mlp_gate);
        if (up_diff) {
            quantize_x(target, target->d_norm, Qwen35Model::HIDDEN, (mtp->up_proj.dtype == 10) ? 64 : 128);
        }
        launch_linear_prequant(target, mtp->up_proj, target->d_mlp_up);
        swiglu_quant_q8_kernel<<<Qwen35Model::INTER / g_dn, g_dn, 0, stream>>>(
            target->d_mlp_gate, target->d_mlp_up,
            reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s, g_dn
        );
        launch_linear_prequant(target, mtp->down_proj, target->d_proj);

        // 5. Fused post-MLP residual add (keeps pre-norm hidden in mtp->d_mtp_x for step s+1)
        //    + mtp.norm + fused 1-pass target->lm_head + top-2 margin (Issue #18: zero d_logits writes)
        launch_mtp_rmsnorm_quant(target, mtp->d_mtp_x, target->d_proj, mtp->norm, nullptr, g_lm);
        if (want_margins) {
            launch_linear_prequant_m_argmax_top2(
                target, target->lm_head, target->d_x_q8, target->d_x_s,
                target->d_next_tok, mtp->d_out_margin, 1
            );
            cudaMemcpyAsync(mtp->h_margin_pinned, mtp->d_out_margin, sizeof(float), cudaMemcpyDeviceToHost, stream);
        } else {
            launch_linear_prequant_m_argmax(
                target, target->lm_head, target->d_x_q8, target->d_x_s,
                target->d_next_tok, 1
            );
        }
        cudaMemcpyAsync(target->h_tok_pinned, target->d_next_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    };

    int32_t cur_token = last_token;
    for (int32_t s = 0; s < num_drafts; ++s) {
        // 1. Dequantize cur_token embedding from target host Q8_0 table -> H2D
        const int8_t* qrow = target->h_embed_q + (size_t)cur_token * Qwen35Model::HIDDEN;
        const uint16_t* srow = target->h_embed_s + (size_t)cur_token * (Qwen35Model::HIDDEN / 32);
        for (int g = 0; g < Qwen35Model::HIDDEN / 32; ++g) {
            float sc = fp16_bits_to_f32(srow[g]);
            const int base = g * 32;
            for (int i = 0; i < 32; ++i) {
                target->h_embed_pinned[base + i] = (float)qrow[base + i] * sc;
            }
        }
        cudaMemcpyAsync(
            mtp->d_mtp_emb, target->h_embed_pinned,
            Qwen35Model::HIDDEN * sizeof(float),
            cudaMemcpyHostToDevice, stream
        );

        if (s == 0) {
            cudaMemcpyAsync(
                mtp->d_mtp_x, d_hid0,
                Qwen35Model::HIDDEN * sizeof(float),
                cudaMemcpyDeviceToDevice, stream
            );
        }

        const int rope_pos  = pos + s;
        const int cache_pos = mtp->kv_len;
        mtp->h_pos_pair_pin[0] = rope_pos;
        mtp->h_pos_pair_pin[1] = cache_pos;
        cudaMemcpyAsync(mtp->d_pos_pair, mtp->h_pos_pair_pin, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

        // Issue #70: Capture & replay entire ~18-kernel MTP step as a single CUDA Graph
        if (!mtp->graph_exec[gidx] && !mtp->graph_failed[gidx]) {
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                emit_mtp_step_body();
                if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr) {
                    if (cudaGraphInstantiate(&mtp->graph_exec[gidx], graph, nullptr, nullptr, 0) != cudaSuccess) {
                        mtp->graph_exec[gidx] = nullptr;
                        mtp->graph_failed[gidx] = true;
                    }
                    cudaGraphDestroy(graph);
                } else {
                    mtp->graph_failed[gidx] = true;
                }
            } else {
                mtp->graph_failed[gidx] = true;
            }
        }
        if (mtp->graph_exec[gidx]) {
            cudaGraphLaunch(mtp->graph_exec[gidx], stream);
        } else {
            emit_mtp_step_body();
        }
        mtp->kv_len = cache_pos + 1;

        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            return -20;
        }

        cur_token = *(target->h_tok_pinned);
        if (cur_token < 0 || cur_token >= Qwen35Model::VOCAB) cur_token = 0;
        out_draft_tokens[s] = cur_token;
        if (out_draft_margins) out_draft_margins[s] = *(mtp->h_margin_pinned);
    }

    cudaEventRecord(mtp->ev1, stream);
    cudaEventSynchronize(mtp->ev1);
    if (out_draft_ms) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, mtp->ev0, mtp->ev1);
        *out_draft_ms = ms;
    }
    return 0;
}

} // extern "C"
