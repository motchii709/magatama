// Native CUDA EAGLE-3 Compatible Drafter implementation (included by src/magatama_model.cu).
// Supports standard HuggingFace / SpecForge EAGLE-3 checkpoints (3-layer hidden tap + 1-layer
// midlayer + Top-K Draft Vocab lm_head + d2t mapping) as well as compact custom heads
// (e.g. draft_hidden=1024/2048, draft_vocab=16384/32000) with Q8_64 KV cache & CUDA Graphs.

#pragma once

#include "../kernels/eagle3_kernels.cuh"

namespace magatama {

struct Eagle3Drafter {
    int device_id = 0;
    int max_ctx = 4096;
    int kv_len = 0;

    // Architecture parameters (parsed from .mgtm meta_json + tensor shapes)
    int target_hidden = Qwen35Model::MAX_HIDDEN;
    int draft_hidden = Qwen35Model::MAX_HIDDEN;
    int num_q_heads = 16;
    int num_kv_heads = 4;
    int head_dim = 128;
    int inter_size = 4096;
    int draft_vocab_size = 0; // 0 => share target lm_head (requires draft_hidden == target_hidden)
    int rotary_dim = 128;
    float rope_theta = 10000000.0f;
    float rms_eps = 1e-6f;
    int gemma_norm = 0;
    int32_t tap_layers[3] = { 2, 16, 29 };

    uint8_t* d_vram_slab = nullptr;
    uint64_t vram_slab_bytes = 0;

    // VRAM Shared Ping-Pong state (reuses Target layers swap_base..swap_base+swap_k-1 when VRAM is tight)
    Qwen35Model* target_ref = nullptr;
    uint8_t*     h_slab_swap_src = nullptr; // Pinned Host slab when swap_k > 0
    int          swap_k = 0;                // 0 = dedicated VRAM slab, >0 = shared Target layer window

    // Weights inside d_vram_slab
    QuantLinear fc;                              // [draft_hidden, 3 * target_hidden]
    QuantLinear embed_proj;                      // optional [draft_hidden, target_hidden]
    const half* input_layernorm = nullptr;       // [draft_hidden]
    const half* hidden_norm = nullptr;           // [draft_hidden]
    QuantLinear q_proj;                          // [num_q_heads * head_dim, 2 * draft_hidden]
    QuantLinear k_proj;                          // [num_kv_heads * head_dim, 2 * draft_hidden]
    QuantLinear v_proj;                          // [num_kv_heads * head_dim, 2 * draft_hidden]
    QuantLinear o_proj;                          // [draft_hidden, num_q_heads * head_dim]
    const half* q_norm = nullptr;                // optional [head_dim]
    const half* k_norm = nullptr;                // optional [head_dim]
    const half* post_attn_layernorm = nullptr;   // [draft_hidden]
    QuantLinear gate_proj;                       // [inter_size, draft_hidden]
    QuantLinear up_proj;                         // [inter_size, draft_hidden]
    QuantLinear down_proj;                       // [draft_hidden, inter_size]
    const half* norm = nullptr;                  // [draft_hidden]
    QuantLinear lm_head;                         // optional [draft_vocab_size, draft_hidden]
    const int32_t* d_d2t = nullptr;              // optional [draft_vocab_size]
    int d2t_absolute = 0;                        // Issue #139: 0=offset (d_id + d2t[d_id]), 1=absolute (d2t[d_id])

    // 1-layer Q8_64 KV cache
    int8_t* d_kv_slab = nullptr;
    int8_t* d_k_cache = nullptr;
    int8_t* d_v_cache = nullptr;
    half*   d_kv_scale_slab = nullptr;
    half*   d_k_scale = nullptr;
    half*   d_v_scale = nullptr;

    // Small dedicated scratch (~48 KiB)
    float*   d_emb_raw = nullptr;      // [target_hidden]
    float*   d_emb     = nullptr;      // [draft_hidden]
    float*   d_hid     = nullptr;      // [draft_hidden]
    float*   d_out_margin = nullptr;   // [1]
    float*   h_margin_pin = nullptr;   // [1]
    int32_t* d_pos_pair = nullptr;     // [2]: {rope_pos, cache_pos}
    int32_t* h_pos_pair_pin = nullptr; // [2]
    float*   d_rope_inv_freq = nullptr; // [rotary_dim / 2] precomputed RoPE inv_freq (Issue #95)

    // Cached CUDA Graphs for 1-step EAGLE-3 draft: [0]=no margin, [1]=with margin
    cudaGraphExec_t graph_exec[2] = { nullptr, nullptr };
    bool            graph_failed[2] = { false, false };

    // Cached CUDA Graphs for 1-step EAGLE-3 tree draft: [0]=top-1 child, [1]=top-2 children
    cudaGraphExec_t tree_graph_exec[2] = { nullptr, nullptr };
    bool            tree_graph_failed[2] = { false, false };

    // Lazy Tree Drafting scratch (~256 KiB, allocated only on first draft_tree call)
    float*       d_tree_hid = nullptr;        // [16, draft_hidden]
    int32_t*     d_tree_kv_src = nullptr;     // [16]
    int32_t*     d_tree_params = nullptr;     // [5]: {rope_pos, cache_pos, prefix_len, tree_slot_mask, num_tree_slots}
    int32_t*     h_tree_params_pin = nullptr; // [5]
    int32_t      tree_node_kv_slot[16] = {};
    cudaStream_t tree_stream = nullptr;

    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
};

static inline bool e3_parse_json_int(const std::string& js, const char* key, int& out_val) {
    std::string pat = std::string("\"") + key + "\"";
    size_t p = js.find(pat);
    if (p == std::string::npos) return false;
    p = js.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < js.size() && (js[p] == ' ' || js[p] == '\t')) ++p;
    char* endp = nullptr;
    long v = std::strtol(js.c_str() + p, &endp, 10);
    if (endp == js.c_str() + p) return false;
    out_val = static_cast<int>(v);
    return true;
}

static inline bool e3_parse_json_float(const std::string& js, const char* key, float& out_val) {
    std::string pat = std::string("\"") + key + "\"";
    size_t p = js.find(pat);
    if (p == std::string::npos) return false;
    p = js.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < js.size() && (js[p] == ' ' || js[p] == '\t')) ++p;
    char* endp = nullptr;
    float v = std::strtof(js.c_str() + p, &endp);
    if (endp == js.c_str() + p) return false;
    out_val = v;
    return true;
}

static inline bool e3_parse_json_bool(const std::string& js, const char* key, int& out_val) {
    std::string pat = std::string("\"") + key + "\"";
    size_t p = js.find(pat);
    if (p == std::string::npos) return false;
    p = js.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < js.size() && (js[p] == ' ' || js[p] == '\t')) ++p;
    if (js.compare(p, 4, "true") == 0) { out_val = 1; return true; }
    if (js.compare(p, 5, "false") == 0) { out_val = 0; return true; }
    return false;
}

static inline void e3_parse_tap_layers(const std::string& js, int32_t out_taps[3]) {
    const std::string pat = "\"tap_layers\"";
    size_t p = js.find(pat);
    if (p == std::string::npos) return;
    p = js.find('[', p + pat.size());
    if (p == std::string::npos) return;
    ++p;
    int idx = 0;
    while (p < js.size() && js[p] != ']' && idx < 3) {
        while (p < js.size() && (js[p] == ' ' || js[p] == ',' || js[p] == '\t')) ++p;
        char* endp = nullptr;
        long v = std::strtol(js.c_str() + p, &endp, 10);
        if (endp == js.c_str() + p) break;
        out_taps[idx++] = static_cast<int32_t>(v);
        p = static_cast<size_t>(endp - js.c_str());
    }
}

static inline void launch_e3_concat3_quant(
    Qwen35Model* target, const float* h0, const float* h1, const float* h2, int G
) {
    if (G == 64) {
        eagle3_concat3_quant_kernel<64><<<1, 256, 0, target->stream>>>(
            h0, h1, h2, reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s, target->hidden
        );
    } else {
        eagle3_concat3_quant_kernel<128><<<1, 256, 0, target->stream>>>(
            h0, h1, h2, reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s, target->hidden
        );
    }
}

static inline void launch_e3_dual_norm_concat_quant(
    Qwen35Model* target, const Eagle3Drafter* e3,
    const float* d_emb, const float* d_hid, int G
) {
    if (G == 64) {
        eagle3_dual_norm_concat_quant_kernel<64><<<1, 256, 0, target->stream>>>(
            d_emb, d_hid, e3->input_layernorm, e3->hidden_norm,
            reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s,
            e3->draft_hidden, e3->rms_eps, e3->gemma_norm
        );
    } else {
        eagle3_dual_norm_concat_quant_kernel<128><<<1, 256, 0, target->stream>>>(
            d_emb, d_hid, e3->input_layernorm, e3->hidden_norm,
            reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s,
            e3->draft_hidden, e3->rms_eps, e3->gemma_norm
        );
    }
}

static inline void launch_e3_rmsnorm_quant(
    Qwen35Model* target, const Eagle3Drafter* e3,
    float* d_x, const float* add_src, const half* w, float* y_fp32, int G
) {
    if (G == 64) {
        eagle3_rmsnorm_quant_kernel<64><<<1, 256, 0, target->stream>>>(
            d_x, add_src, w, y_fp32,
            reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s,
            e3->draft_hidden, e3->rms_eps, e3->gemma_norm
        );
    } else {
        eagle3_rmsnorm_quant_kernel<128><<<1, 256, 0, target->stream>>>(
            d_x, add_src, w, y_fp32,
            reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s,
            e3->draft_hidden, e3->rms_eps, e3->gemma_norm
        );
    }
}

} // namespace magatama

extern "C" {

MGTM_API void magatama_eagle3_free(void* eagle3_handle) {
    using namespace magatama;
    if (!eagle3_handle) return;
    auto* e3 = static_cast<Eagle3Drafter*>(eagle3_handle);
    cudaSetDevice(e3->device_id);
    if (e3->target_ref && e3->swap_k > 0) {
        swap_ensure_target_all(e3->target_ref);
        cudaStreamSynchronize(e3->target_ref->stream);
        e3->target_ref->swap_k = 0;
        e3->target_ref->dflash_owns_swap = false;
        e3->target_ref->dflash_prefetch_inflight = false;
        e3->target_ref->target_restore_inflight = false;
        for (int s = 0; s < Qwen35Model::MAX_SWAP_LAYERS; ++s) {
            e3->target_ref->h_dflash_swap_src[s] = nullptr;
            e3->target_ref->swap_dflash_bytes[s] = 0;
        }
        swap_destroy_batch_graphs(e3->target_ref);
    }
    for (int i = 0; i < 2; ++i) {
        if (e3->graph_exec[i]) cudaGraphExecDestroy(e3->graph_exec[i]);
        if (e3->tree_graph_exec[i]) cudaGraphExecDestroy(e3->tree_graph_exec[i]);
    }
    if (e3->ev0) cudaEventDestroy(e3->ev0);
    if (e3->ev1) cudaEventDestroy(e3->ev1);
    if (e3->swap_k == 0 && e3->d_vram_slab) cudaFree(e3->d_vram_slab);
    if (e3->h_slab_swap_src) cudaFreeHost(e3->h_slab_swap_src);
    if (e3->d_kv_slab) cudaFree(e3->d_kv_slab);
    if (e3->d_kv_scale_slab) cudaFree(e3->d_kv_scale_slab);
    if (e3->d_emb_raw) cudaFree(e3->d_emb_raw);
    if (e3->d_emb) cudaFree(e3->d_emb);
    if (e3->d_hid) cudaFree(e3->d_hid);
    if (e3->d_out_margin) cudaFree(e3->d_out_margin);
    if (e3->h_margin_pin) cudaFreeHost(e3->h_margin_pin);
    if (e3->d_pos_pair) cudaFree(e3->d_pos_pair);
    if (e3->h_pos_pair_pin) cudaFreeHost(e3->h_pos_pair_pin);
    if (e3->d_rope_inv_freq) cudaFree(e3->d_rope_inv_freq);
    if (e3->d_tree_hid) cudaFree(e3->d_tree_hid);
    if (e3->d_tree_kv_src) cudaFree(e3->d_tree_kv_src);
    if (e3->d_tree_params) cudaFree(e3->d_tree_params);
    if (e3->h_tree_params_pin) cudaFreeHost(e3->h_tree_params_pin);
    delete e3;
}

MGTM_API int32_t magatama_eagle3_reset(void* eagle3_handle) {
    using namespace magatama;
    if (!eagle3_handle) return -1;
    auto* e3 = static_cast<Eagle3Drafter*>(eagle3_handle);
    e3->kv_len = 0;
    return 0;
}

MGTM_API int32_t magatama_eagle3_sync_kv_pos(void* eagle3_handle, int32_t kv_len) {
    using namespace magatama;
    if (!eagle3_handle) return -1;
    auto* e3 = static_cast<Eagle3Drafter*>(eagle3_handle);
    if (kv_len < 0) kv_len = 0;
    if (kv_len > e3->max_ctx) kv_len = e3->max_ctx;
    e3->kv_len = kv_len;
    return 0;
}

MGTM_API int32_t magatama_eagle3_get_kv_pos(void* eagle3_handle) {
    using namespace magatama;
    if (!eagle3_handle) return -1;
    return static_cast<Eagle3Drafter*>(eagle3_handle)->kv_len;
}

MGTM_API int32_t magatama_eagle3_get_info(
    void* eagle3_handle,
    int32_t* out_tap_layers_3,
    int32_t* out_draft_hidden,
    int32_t* out_draft_vocab,
    uint64_t* out_vram_bytes
) {
    using namespace magatama;
    if (!eagle3_handle) return -1;
    auto* e3 = static_cast<Eagle3Drafter*>(eagle3_handle);
    if (out_tap_layers_3) {
        out_tap_layers_3[0] = e3->tap_layers[0];
        out_tap_layers_3[1] = e3->tap_layers[1];
        out_tap_layers_3[2] = e3->tap_layers[2];
    }
    if (out_draft_hidden) *out_draft_hidden = e3->draft_hidden;
    if (out_draft_vocab)  *out_draft_vocab  = e3->draft_vocab_size;
    if (out_vram_bytes)   *out_vram_bytes   = e3->vram_slab_bytes;
    return 0;
}

MGTM_API int32_t magatama_eagle3_load(
    void* target_handle,
    const char* eagle3_mgtm_path,
    int32_t max_ctx,
    void** out_eagle3_handle
) {
    using namespace magatama;
    if (!target_handle || !eagle3_mgtm_path || !out_eagle3_handle) return -1;
    if (max_ctx <= 0) return -2;

    auto* target = static_cast<Qwen35Model*>(target_handle);
    if (max_ctx > target->max_ctx) max_ctx = target->max_ctx;

    FILE* fp = std::fopen(eagle3_mgtm_path, "rb");
    if (!fp) return -3;

    MgtmHeaderRaw hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1) { std::fclose(fp); return -4; }
    if (std::memcmp(hdr.magic, "MGTM\0\0\0\0", 8) != 0 || hdr.version != 1) {
        std::fclose(fp);
        return -5;
    }
    if (hdr.tensor_count == 0 || hdr.tensor_count > 512) { std::fclose(fp); return -6; }
    // Issue #139: Validate file & section bounds before allocating buffers.
    if (mgtm_fseek64(fp, 0, SEEK_END) != 0) { std::fclose(fp); return -6; }
    const int64_t actual_sz = mgtm_ftell64(fp);
    const uint64_t file_size = (actual_sz > 0) ? static_cast<uint64_t>(actual_sz) : 0ULL;
    const uint64_t dir_bytes = static_cast<uint64_t>(hdr.tensor_count) * sizeof(MgtmTensorDescRaw);
    if (file_size < sizeof(MgtmHeaderRaw) || hdr.meta_size > (64ULL << 20) || hdr.strtab_size > (64ULL << 20) ||
        !mgtm_range_in_file(hdr.meta_offset, hdr.meta_size, file_size) ||
        !mgtm_range_in_file(hdr.dir_offset, dir_bytes, file_size) ||
        !mgtm_range_in_file(hdr.strtab_offset, hdr.strtab_size, file_size) ||
        !mgtm_range_in_file(hdr.vram_offset, hdr.vram_size, file_size)) {
        std::fclose(fp);
        return -6;
    }

    // Read meta_json
    std::string meta_json;
    if (hdr.meta_size > 0 && hdr.meta_size <= 65536) {
        meta_json.resize(static_cast<size_t>(hdr.meta_size));
        if (mgtm_fseek64(fp, hdr.meta_offset, SEEK_SET) != 0 ||
            std::fread(&meta_json[0], 1, meta_json.size(), fp) != meta_json.size()) {
            std::fclose(fp);
            return -7;
        }
    }

    std::vector<MgtmTensorDescRaw> descs(hdr.tensor_count);
    if (mgtm_fseek64(fp, hdr.dir_offset, SEEK_SET) != 0 ||
        std::fread(descs.data(), sizeof(MgtmTensorDescRaw), hdr.tensor_count, fp) != hdr.tensor_count) {
        std::fclose(fp);
        return -7;
    }

    std::vector<char> strtab(hdr.strtab_size + 1, 0);
    if (hdr.strtab_size > 0 &&
        (mgtm_fseek64(fp, hdr.strtab_offset, SEEK_SET) != 0 ||
         std::fread(strtab.data(), 1, hdr.strtab_size, fp) != hdr.strtab_size)) {
        std::fclose(fp);
        return -8;
    }

    auto* e3 = new Eagle3Drafter();
    e3->target_ref = target;
    e3->device_id = target->device_id;
    e3->max_ctx = max_ctx;
    e3->vram_slab_bytes = hdr.vram_size;

    // Parse optional architecture metadata
    e3_parse_json_int(meta_json, "head_dim", e3->head_dim);
    e3_parse_json_int(meta_json, "rotary_dim", e3->rotary_dim);
    e3_parse_json_float(meta_json, "rope_theta", e3->rope_theta);
    e3_parse_json_float(meta_json, "rms_eps", e3->rms_eps);
    e3_parse_json_bool(meta_json, "gemma_norm", e3->gemma_norm);
    e3_parse_tap_layers(meta_json, e3->tap_layers);
    if (meta_json.find("\"d2t_mode\":\"absolute\"") != std::string::npos ||
        meta_json.find("\"d2t_mode\": \"absolute\"") != std::string::npos) {
        e3->d2t_absolute = 1;
    }
    for (int t = 0; t < 3; ++t) {
        if (e3->tap_layers[t] < 0 || e3->tap_layers[t] >= Qwen35Model::NUM_LAYERS) {
            std::fclose(fp);
            magatama_eagle3_free(e3);
            return -21;
        }
    }

    cudaSetDevice(e3->device_id);

    // Decide whether to share Target layer VRAM via async PCIe ping-pong (swap_k)
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const size_t margin_mb = (total_b <= 6ULL * 1024 * 1024 * 1024) ? 160 : 64;
    bool want_swap = (free_b < hdr.vram_size + margin_mb * 1024ULL * 1024ULL);
    if (const char* env_sw = std::getenv("MAGATAMA_EAGLE3_SWAP")) {
        want_swap = (std::atoi(env_sw) != 0);
    }

    int chosen_sb = -1;
    int chosen_k = 0;
    if (want_swap && target->swap_k == 0 && target->d_vram_slab && hdr.vram_size > 0) {
        auto find_contiguous_window = [&](int sb) -> int {
            if (sb < 0 || sb >= Qwen35Model::NUM_LAYERS) return 0;
            uint64_t base_off = target->layer_vram_begin[sb];
            for (int k = 1; k <= Qwen35Model::MAX_SWAP_LAYERS && (sb + k) <= Qwen35Model::NUM_LAYERS; ++k) {
                int tl = sb + k - 1;
                if (!target->layer_vram_exclusive[tl] || target->layer_vram_end[tl] <= target->layer_vram_begin[tl]) {
                    return 0;
                }
                if (k > 1) {
                    uint64_t prev_end = target->layer_vram_end[tl - 1];
                    uint64_t cur_beg  = target->layer_vram_begin[tl];
                    if (cur_beg < prev_end || (cur_beg - prev_end) > 4096) return 0;
                }
                if (target->layer_vram_end[tl] - base_off >= hdr.vram_size) return k;
            }
            return 0;
        };
        int pref_sb = 8; // Layers 0..7 hide Target restore (~13-15ms), layers 10..31+lm_head hide EAGLE-3 H2D (~12-13ms)
        if (const char* env_sb = std::getenv("MAGATAMA_EAGLE3_SWAP_BASE")) {
            pref_sb = std::atoi(env_sb);
            if (pref_sb < 0) pref_sb = 0;
            if (pref_sb >= Qwen35Model::NUM_LAYERS) pref_sb = Qwen35Model::NUM_LAYERS - 1;
        }
        chosen_k = find_contiguous_window(pref_sb);
        if (chosen_k > 0) {
            chosen_sb = pref_sb;
        } else if (pref_sb != 0) {
            chosen_k = find_contiguous_window(0);
            if (chosen_k > 0) chosen_sb = 0;
        }
    }

    if (chosen_k > 0 && chosen_sb >= 0) {
        if (cudaMallocHost(&e3->h_slab_swap_src, static_cast<size_t>(hdr.vram_size)) != cudaSuccess) {
            std::fclose(fp);
            magatama_eagle3_free(e3);
            return -10;
        }
        if (mgtm_fseek64(fp, hdr.vram_offset, SEEK_SET) != 0 ||
            std::fread(e3->h_slab_swap_src, 1, static_cast<size_t>(hdr.vram_size), fp) != static_cast<size_t>(hdr.vram_size)) {
            std::fclose(fp);
            magatama_eagle3_free(e3);
            return -12;
        }
        std::fclose(fp);

        const uint64_t win_base_off = target->layer_vram_begin[chosen_sb];
        e3->d_vram_slab = target->d_vram_slab + win_base_off;

        for (int s = 0; s < chosen_k; ++s) {
            const int tl = chosen_sb + s;
            const uint64_t chunk_off = target->layer_vram_begin[tl] - win_base_off;
            const uint64_t chunk_cap = (s + 1 < chosen_k)
                ? (target->layer_vram_begin[tl + 1] - target->layer_vram_begin[tl])
                : (target->layer_vram_end[tl] - target->layer_vram_begin[tl]);
            const size_t copy_bytes = (chunk_off < hdr.vram_size)
                ? static_cast<size_t>((std::min)(chunk_cap, hdr.vram_size - chunk_off))
                : 0;
            if (target->h_target_swap_src[s]) {
                cudaFreeHost(target->h_target_swap_src[s]);
                target->h_target_swap_src[s] = nullptr;
            }
            if (copy_bytes > 0) {
                if (cudaMallocHost(&target->h_target_swap_src[s], copy_bytes) != cudaSuccess ||
                    cudaMemcpy(target->h_target_swap_src[s], target->d_vram_slab + target->layer_vram_begin[tl],
                               copy_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    magatama_eagle3_free(e3);
                    return -13;
                }
            }
            target->swap_vram[s]         = target->d_vram_slab + target->layer_vram_begin[tl];
            target->swap_target_bytes[s] = copy_bytes;
            target->h_dflash_swap_src[s] = e3->h_slab_swap_src + chunk_off;
            target->swap_dflash_bytes[s] = copy_bytes;
        }

        // Keep tiny DeltaNet rollback weights resident so rollback_deltanet never reads swapped VRAM
        if (!target->d_swap_dn_tiny) {
            constexpr size_t CONV_B = 8192 * 4 * sizeof(half);
            constexpr size_t VEC_B  = 256;
            constexpr size_t PER_L  = CONV_B + 2 * VEC_B;
            if (cudaMalloc(&target->d_swap_dn_tiny, (size_t)Qwen35Model::MAX_SWAP_LAYERS * PER_L) == cudaSuccess) {
                for (int s = 0; s < chosen_k; ++s) {
                    auto& TL = target->layers[chosen_sb + s];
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

        e3->swap_k = chosen_k;
        target->swap_k = chosen_k;
        target->swap_base = chosen_sb;
        target->dflash_owns_swap = false;
        target->dflash_prefetch_inflight = false;
        target->target_restore_inflight = false;
        swap_destroy_batch_graphs(target);

        std::fprintf(stderr,
            "[VRAM-GUARD][EAGLE3] free=%.1f MiB, slab=%.1f MiB -> shared swap_k=%d (Target layers %d..%d, extra_vram=0.0 MiB)\n",
            (double)free_b / (1024.0 * 1024.0), (double)hdr.vram_size / (1024.0 * 1024.0),
            chosen_k, chosen_sb, chosen_sb + chosen_k - 1);
    } else {
        if (cudaMalloc(&e3->d_vram_slab, static_cast<size_t>(hdr.vram_size)) != cudaSuccess) {
            std::fclose(fp);
            delete e3;
            return -9;
        }

        // Stream VRAM slab from disk -> GPU
        const size_t chunk_sz = 16 * 1024 * 1024;
        void* h_stage = nullptr;
        if (cudaMallocHost(&h_stage, chunk_sz) != cudaSuccess) {
            std::fclose(fp);
            magatama_eagle3_free(e3);
            return -10;
        }
        if (mgtm_fseek64(fp, hdr.vram_offset, SEEK_SET) != 0) {
            cudaFreeHost(h_stage);
            std::fclose(fp);
            magatama_eagle3_free(e3);
            return -11;
        }
        uint64_t rem = hdr.vram_size;
        uint64_t done = 0;
        while (rem > 0) {
            size_t n = static_cast<size_t>(std::min<uint64_t>(rem, chunk_sz));
            if (std::fread(h_stage, 1, n, fp) != n) {
                cudaFreeHost(h_stage);
                std::fclose(fp);
                magatama_eagle3_free(e3);
                return -12;
            }
            if (cudaMemcpy(e3->d_vram_slab + done, h_stage, n, cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaFreeHost(h_stage);
                std::fclose(fp);
                magatama_eagle3_free(e3);
                return -13;
            }
            done += n;
            rem -= n;
        }
        cudaFreeHost(h_stage);
        std::fclose(fp);
    }

    // Resolve tensors
    for (uint32_t i = 0; i < hdr.tensor_count; ++i) {
        const auto& d = descs[i];
        if (d.name_offset > hdr.strtab_size || d.name_len > hdr.strtab_size - d.name_offset) continue;
        std::string name(strtab.data() + d.name_offset, d.name_len);
        if (d.data_offset < hdr.vram_offset || d.data_offset >= hdr.vram_offset + hdr.vram_size) continue;
        const uint8_t* ptr = e3->d_vram_slab + (d.data_offset - hdr.vram_offset);
        int N = static_cast<int>(d.shape[0]);
        int K = (d.ndim >= 2) ? static_cast<int>(d.shape[1]) : 1;

        if (name == "fc.weight") {
            e3->fc = make_quant_linear(ptr, d.dtype, N, K);
            e3->draft_hidden = N;
            e3->target_hidden = K / 3;
        } else if (name == "embed_proj.weight") {
            e3->embed_proj = make_quant_linear(ptr, d.dtype, N, K);
        } else if (name == "midlayer.input_layernorm.weight") {
            e3->input_layernorm = reinterpret_cast<const half*>(ptr);
        } else if (name == "midlayer.hidden_norm.weight") {
            e3->hidden_norm = reinterpret_cast<const half*>(ptr);
        } else if (name == "midlayer.self_attn.q_proj.weight") {
            e3->q_proj = make_quant_linear(ptr, d.dtype, N, K);
        } else if (name == "midlayer.self_attn.k_proj.weight") {
            e3->k_proj = make_quant_linear(ptr, d.dtype, N, K);
        } else if (name == "midlayer.self_attn.v_proj.weight") {
            e3->v_proj = make_quant_linear(ptr, d.dtype, N, K);
        } else if (name == "midlayer.self_attn.o_proj.weight") {
            e3->o_proj = make_quant_linear(ptr, d.dtype, N, K);
        } else if (name == "midlayer.self_attn.q_norm.weight") {
            e3->q_norm = reinterpret_cast<const half*>(ptr);
        } else if (name == "midlayer.self_attn.k_norm.weight") {
            e3->k_norm = reinterpret_cast<const half*>(ptr);
        } else if (name == "midlayer.post_attention_layernorm.weight") {
            e3->post_attn_layernorm = reinterpret_cast<const half*>(ptr);
        } else if (name == "midlayer.mlp.gate_proj.weight") {
            e3->gate_proj = make_quant_linear(ptr, d.dtype, N, K);
            e3->inter_size = N;
        } else if (name == "midlayer.mlp.up_proj.weight") {
            e3->up_proj = make_quant_linear(ptr, d.dtype, N, K);
        } else if (name == "midlayer.mlp.down_proj.weight") {
            e3->down_proj = make_quant_linear(ptr, d.dtype, N, K);
        } else if (name == "norm.weight") {
            e3->norm = reinterpret_cast<const half*>(ptr);
        } else if (name == "lm_head.weight") {
            e3->lm_head = make_quant_linear(ptr, d.dtype, N, K);
            e3->draft_vocab_size = N;
        } else if (name == "d2t") {
            e3->d_d2t = reinterpret_cast<const int32_t*>(ptr);
        }
    }

    // Validate required tensors & shapes
    if (e3->fc.dtype == 0 || !e3->input_layernorm || !e3->hidden_norm ||
        e3->q_proj.dtype == 0 || e3->k_proj.dtype == 0 || e3->v_proj.dtype == 0 || e3->o_proj.dtype == 0 ||
        !e3->post_attn_layernorm || e3->gate_proj.dtype == 0 || e3->up_proj.dtype == 0 ||
        e3->down_proj.dtype == 0 || !e3->norm) {
        magatama_eagle3_free(e3);
        return -15;
    }
    if (e3->target_hidden != target->hidden || (e3->draft_hidden % 256) != 0 ||
        e3->draft_hidden > target->hidden) {
        magatama_eagle3_free(e3);
        return -16;
    }
    if (e3->draft_hidden != e3->target_hidden && e3->embed_proj.dtype == 0) {
        magatama_eagle3_free(e3);
        return -17;
    }
    if (e3->head_dim != 128 && e3->head_dim != 256) {
        magatama_eagle3_free(e3);
        return -18;
    }
    e3->num_q_heads  = e3->q_proj.N / e3->head_dim;
    e3->num_kv_heads = e3->k_proj.N / e3->head_dim;
    if (e3->num_q_heads <= 0 || e3->num_kv_heads <= 0 ||
        (e3->num_q_heads % e3->num_kv_heads) != 0 ||
        e3->q_proj.N > 8192 || e3->k_proj.N > 1024 ||
        e3->inter_size <= 0 || (e3->inter_size % 256) != 0 || e3->inter_size > target->inter) {
        magatama_eagle3_free(e3);
        return -19;
    }
    if (e3->rotary_dim <= 0 || e3->rotary_dim > e3->head_dim) {
        e3->rotary_dim = e3->head_dim;
    }
    if (e3->draft_vocab_size == 0 && e3->draft_hidden != target->hidden) {
        // Sharing target lm_head requires draft_hidden == target->hidden
        magatama_eagle3_free(e3);
        return -20;
    }

    // Allocate 1-layer Q8_64 KV cache & small scratch
    const size_t kv_per_side = (size_t)max_ctx * e3->num_kv_heads * e3->head_dim;
    const size_t kv_sc_per_side = (size_t)max_ctx * e3->num_kv_heads * (e3->head_dim / 64);
    if (cudaMalloc(&e3->d_kv_slab, 2ULL * kv_per_side * sizeof(int8_t)) != cudaSuccess ||
        cudaMalloc(&e3->d_kv_scale_slab, 2ULL * kv_sc_per_side * sizeof(half)) != cudaSuccess ||
        cudaMalloc(&e3->d_emb_raw, (size_t)target->hidden * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&e3->d_emb, (size_t)e3->draft_hidden * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&e3->d_hid, (size_t)e3->draft_hidden * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&e3->d_out_margin, sizeof(float)) != cudaSuccess ||
        cudaMallocHost(&e3->h_margin_pin, sizeof(float)) != cudaSuccess ||
        cudaMalloc(&e3->d_pos_pair, 2 * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&e3->h_pos_pair_pin, 2 * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&e3->d_rope_inv_freq, static_cast<size_t>(e3->rotary_dim / 2) * sizeof(float)) != cudaSuccess ||
        cudaEventCreate(&e3->ev0) != cudaSuccess ||
        cudaEventCreate(&e3->ev1) != cudaSuccess) {
        magatama_eagle3_free(e3);
        return -14;
    }
    {
        const int half_rot = e3->rotary_dim / 2;
        std::vector<float> h_inv_freq(half_rot);
        for (int p = 0; p < half_rot; ++p) {
            h_inv_freq[p] = static_cast<float>(std::pow(static_cast<double>(e3->rope_theta), -2.0 * p / e3->rotary_dim));
        }
        if (cudaMemcpy(e3->d_rope_inv_freq, h_inv_freq.data(), static_cast<size_t>(half_rot) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            magatama_eagle3_free(e3);
            return -14;
        }
    }
    cudaMemset(e3->d_kv_slab, 0, 2ULL * kv_per_side * sizeof(int8_t));
    cudaMemset(e3->d_kv_scale_slab, 0, 2ULL * kv_sc_per_side * sizeof(half));
    e3->d_k_cache = e3->d_kv_slab;
    e3->d_v_cache = e3->d_kv_slab + kv_per_side;
    e3->d_k_scale = e3->d_kv_scale_slab;
    e3->d_v_scale = e3->d_kv_scale_slab + kv_sc_per_side;

    *out_eagle3_handle = e3;
    return 0;
}

MGTM_API int32_t magatama_eagle3_draft(
    void* target_handle,
    void* eagle3_handle,
    int32_t last_token,
    int32_t pos,
    int32_t tap_row_idx,
    int32_t num_drafts,
    int32_t* out_draft_tokens,
    float* out_draft_margins,
    float* out_draft_ms
) {
    using namespace magatama;
    if (!target_handle || !eagle3_handle || !out_draft_tokens) return -1;
    if (last_token < 0 || last_token >= Qwen35Model::VOCAB) return -2;
    if (pos < 0 || num_drafts < 1) return -3;

    auto* target = static_cast<Qwen35Model*>(target_handle);
    auto* e3     = static_cast<Eagle3Drafter*>(eagle3_handle);

    if (tap_row_idx < -1 || tap_row_idx >= Qwen35Model::MAX_BATCH) return -5;
    if (e3->kv_len + num_drafts > e3->max_ctx) return -6;

    // Resolve 3-layer hidden tap pointers (Issue #139: fail explicitly on unconfigured tap slot).
    // Issue #161: tap_row_idx == -1 continues from e3->d_hid (step-by-step early stopping).
    const float* d_h[3] = { nullptr, nullptr, nullptr };
    if (tap_row_idx >= 0) {
        if (!target->d_tap_buf || target->num_taps < 3) return -4;
        for (int t = 0; t < 3; ++t) {
            int lid = e3->tap_layers[t];
            int slot = (lid >= 0 && lid < Qwen35Model::NUM_LAYERS) ? target->tap_layer_to_slot[lid] : -1;
            if (slot < 0) return -4;
            d_h[t] = target->d_tap_buf + ((size_t)slot * Qwen35Model::MAX_BATCH + (size_t)tap_row_idx) * (size_t)target->hidden;
        }
    }

    cudaSetDevice(target->device_id);
    cudaStream_t stream = target->stream;
    cudaEventRecord(e3->ev0, stream);
    if (e3->swap_k > 0) {
        swap_ensure_dflash_all(target);
    }

    const int g_fc  = (e3->fc.dtype == 10) ? 64 : 128;
    const int g_ep  = (e3->embed_proj.dtype == 10) ? 64 : 128;
    const int g_q   = (e3->q_proj.dtype == 10) ? 64 : 128;
    const int g_o   = (e3->o_proj.dtype == 10) ? 64 : 128;
    const int g_mlp = (e3->gate_proj.dtype == 10) ? 64 : 128;
    const int g_dn  = (e3->down_proj.dtype == 10) ? 64 : 128;
    const QuantLinear& lm = (e3->draft_vocab_size > 0) ? e3->lm_head : target->lm_head;
    const int vocab_n = (e3->draft_vocab_size > 0) ? e3->draft_vocab_size : Qwen35Model::VOCAB;
    const int g_lm  = (lm.dtype == 10) ? 64 : 128;
    const bool want_margins = (out_draft_margins != nullptr);
    const int gidx = want_margins ? 1 : 0;

    // Step 0 preamble: fuse 3 target hidden taps -> fc -> e3->d_hid [draft_hidden]
    if (tap_row_idx >= 0) {
        launch_e3_concat3_quant(target, d_h[0], d_h[1], d_h[2], g_fc);
        launch_linear_prequant(target, e3->fc, e3->d_hid);
    }

    auto emit_e3_step_body = [&]() {
        // 1. Optional embed projection (4096 -> draft_hidden)
        const float* emb_in = e3->d_emb_raw;
        if (e3->embed_proj.dtype != 0) {
            quantize_x(target, e3->d_emb_raw, target->hidden, g_ep);
            launch_linear_prequant(target, e3->embed_proj, e3->d_emb);
            emb_in = e3->d_emb;
        }

        // 2. Dual RMSNorm + Concat(norm(emb), norm(hid)) -> [2 * draft_hidden] -> Q/K/V (Issue #139 mixed-group requant)
        const int g_k = (e3->k_proj.dtype == 10) ? 64 : 128;
        const int g_v = (e3->v_proj.dtype == 10) ? 64 : 128;
        launch_e3_dual_norm_concat_quant(target, e3, emb_in, e3->d_hid, g_q);
        launch_linear_prequant(target, e3->q_proj, target->d_qkv);
        if (g_k != g_q) launch_e3_dual_norm_concat_quant(target, e3, emb_in, e3->d_hid, g_k);
        launch_linear_prequant(target, e3->k_proj, target->d_k);
        if (g_v != g_k) launch_e3_dual_norm_concat_quant(target, e3, emb_in, e3->d_hid, g_v);
        launch_linear_prequant(target, e3->v_proj, target->d_v);

        // 3. Optional QK-Norm + RoPE + Q8_64 KV store + 1-warp/head online-softmax Attention
        eagle3_qk_rope_cache_kernel<<<e3->num_q_heads + e3->num_kv_heads, e3->head_dim, 0, stream>>>(
            target->d_qkv, target->d_k, target->d_v,
            e3->q_norm, e3->k_norm,
            e3->d_k_cache, e3->d_v_cache, e3->d_k_scale, e3->d_v_scale,
            e3->num_q_heads, e3->num_kv_heads, e3->head_dim,
            e3->rotary_dim, e3->d_rope_inv_freq, e3->rms_eps, e3->gemma_norm,
            e3->d_pos_pair
        );
        if (e3->head_dim == 128) {
            eagle3_attn_decode_kernel<128><<<e3->num_q_heads, 32, 0, stream>>>(
                target->d_qkv, e3->d_k_cache, e3->d_v_cache, e3->d_k_scale, e3->d_v_scale,
                reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s,
                e3->num_q_heads, e3->num_kv_heads, g_o, e3->d_pos_pair
            );
        } else {
            eagle3_attn_decode_kernel<256><<<e3->num_q_heads, 32, 0, stream>>>(
                target->d_qkv, e3->d_k_cache, e3->d_v_cache, e3->d_k_scale, e3->d_v_scale,
                reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s,
                e3->num_q_heads, e3->num_kv_heads, g_o, e3->d_pos_pair
            );
        }
        launch_linear_prequant(target, e3->o_proj, target->d_proj);

        // 4. Residual add + Post-Attn RMSNorm + SwiGLU MLP (Issue #139 mixed-group requant)
        const bool up_diff = (e3->up_proj.dtype != e3->gate_proj.dtype);
        launch_e3_rmsnorm_quant(target, e3, e3->d_hid, target->d_proj, e3->post_attn_layernorm,
                                up_diff ? target->d_norm : nullptr, g_mlp);
        launch_linear_prequant(target, e3->gate_proj, target->d_mlp_gate);
        if (up_diff) {
            quantize_x(target, target->d_norm, e3->draft_hidden, (e3->up_proj.dtype == 10) ? 64 : 128);
        }
        launch_linear_prequant(target, e3->up_proj, target->d_mlp_up);
        eagle3_swiglu_quant_kernel<<<e3->inter_size / 256, 256, 0, stream>>>(
            target->d_mlp_gate, target->d_mlp_up,
            reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s, g_dn
        );
        launch_linear_prequant(target, e3->down_proj, target->d_proj);

        // 5. Residual add (e3->d_hid updated in-place for next TTT step!) + Final RMSNorm + Fused 1-pass Draft LM Head
        launch_e3_rmsnorm_quant(target, e3, e3->d_hid, target->d_proj, e3->norm, nullptr, g_lm);
        if (want_margins) {
            launch_linear_prequant_m_argmax_top2(
                target, lm, target->d_x_q8, target->d_x_s,
                target->d_next_tok, e3->d_out_margin, 1
            );
        } else {
            launch_linear_prequant_m_argmax(
                target, lm, target->d_x_q8, target->d_x_s,
                target->d_next_tok, 1
            );
        }

        // 6. Map draft vocab ID -> target vocab ID via d2t table
        if (e3->draft_vocab_size > 0 && e3->d_d2t) {
            eagle3_map_d2t_kernel<<<1, 1, 0, stream>>>(
                target->d_next_tok, e3->d_d2t, e3->draft_vocab_size, Qwen35Model::VOCAB, e3->d2t_absolute
            );
        }
        cudaMemcpyAsync(target->h_tok_pinned, target->d_next_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        if (want_margins) {
            cudaMemcpyAsync(e3->h_margin_pin, e3->d_out_margin, sizeof(float), cudaMemcpyDeviceToHost, stream);
        }
    };

    int32_t cur_tok = last_token;
    for (int s = 0; s < num_drafts; ++s) {
        // Compact Q8_0 embedding H2D + GPU dequant (Issue #94)
        launch_embed_q8_async(target, &cur_tok, 1, e3->d_emb_raw, stream);
        e3->h_pos_pair_pin[0] = pos + s;
        e3->h_pos_pair_pin[1] = e3->kv_len + s;
        cudaMemcpyAsync(e3->d_pos_pair, e3->h_pos_pair_pin,
                        2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

        if (!e3->graph_exec[gidx] && !e3->graph_failed[gidx]) {
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                emit_e3_step_body();
                if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph) {
                    if (cudaGraphInstantiate(&e3->graph_exec[gidx], graph, nullptr, nullptr, 0) != cudaSuccess) {
                        e3->graph_exec[gidx] = nullptr;
                        e3->graph_failed[gidx] = true;
                    }
                    cudaGraphDestroy(graph);
                } else {
                    e3->graph_failed[gidx] = true;
                }
            } else {
                e3->graph_failed[gidx] = true;
            }
        }
        if (e3->graph_exec[gidx]) {
            cudaGraphLaunch(e3->graph_exec[gidx], stream);
        } else {
            emit_e3_step_body();
        }

        // Issue #93: Record ev1 before the final step's stream sync so no trailing cudaEventSynchronize is needed
        if (s == num_drafts - 1 && out_draft_ms) {
            cudaEventRecord(e3->ev1, stream);
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) return -11;
        cur_tok = target->h_tok_pinned[0];
        if (cur_tok < 0 || cur_tok >= Qwen35Model::VOCAB) cur_tok = 0;
        out_draft_tokens[s] = cur_tok;
        if (want_margins) out_draft_margins[s] = e3->h_margin_pin[0];
    }

    // Pipeline Target layer restore on copy_stream immediately (overlaps with CPU work + Target prefix layers 0..sb-1)
    if (e3->swap_k > 0) {
        for (int k = 0; k < target->swap_k; ++k) {
            if (target->swap_target_bytes[k] > 0) {
                cudaMemcpyAsync(
                    target->swap_vram[k], target->h_target_swap_src[k],
                    target->swap_target_bytes[k], cudaMemcpyHostToDevice, target->copy_stream
                );
            }
            cudaEventRecord(target->ev_target_layer_ready[k], target->copy_stream);
        }
        target->target_restore_inflight = true;
    }

    e3->kv_len += num_drafts;
    if (out_draft_ms) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e3->ev0, e3->ev1);
        *out_draft_ms = ms;
    }
    return 0;
}

MGTM_API int32_t magatama_eagle3_draft_tree(
    void* target_handle,
    void* eagle3_handle,
    int32_t last_token,
    int32_t pos,
    int32_t tap_row_idx,
    int32_t num_nodes,
    const int32_t* parent,
    const int32_t* depth,
    int32_t* out_tokens,
    float* out_draft_ms
) {
    using namespace magatama;
    if (!target_handle || !eagle3_handle || !parent || !depth || !out_tokens) return -1;
    if (last_token < 0 || last_token >= Qwen35Model::VOCAB) return -2;
    if (pos < 0 || num_nodes < 2 || num_nodes > 16) return -3;

    auto* target = static_cast<Qwen35Model*>(target_handle);
    auto* e3     = static_cast<Eagle3Drafter*>(eagle3_handle);

    if (!target->d_tap_buf || target->num_taps < 3) return -4;
    if (tap_row_idx < 0 || tap_row_idx >= Qwen35Model::MAX_BATCH) return -5;

    // Build children lists (up to 2 children per internal node: rank 0 = top-1, rank 1 = top-2)
    int32_t children[16][2] = {};
    int32_t n_children[16]  = {};
    int32_t num_internal = 0;
    for (int i = 1; i < num_nodes; ++i) {
        int p = parent[i];
        if (p < 0 || p >= i) return -6;
        if (n_children[p] >= 2) return -7;
        children[p][n_children[p]++] = i;
    }
    for (int i = 0; i < num_nodes; ++i) {
        if (n_children[i] > 0) num_internal++;
    }
    if (e3->kv_len + num_internal > e3->max_ctx) return -8;

    cudaSetDevice(target->device_id);
    if (!e3->d_tree_hid) {
        if (cudaMalloc(&e3->d_tree_hid, 16ULL * (size_t)e3->draft_hidden * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&e3->d_tree_kv_src, 16ULL * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&e3->d_tree_params, 5ULL * sizeof(int32_t)) != cudaSuccess ||
            cudaMallocHost(&e3->h_tree_params_pin, 5ULL * sizeof(int32_t)) != cudaSuccess) {
            return -9;
        }
    }

    // Identify which internal nodes need their output d_hid saved (only when a later non-contiguous internal child needs it)
    int32_t internal_nodes[16] = {};
    int32_t n_int = 0;
    for (int u = 0; u < num_nodes; ++u) {
        if (n_children[u] > 0) internal_nodes[n_int++] = u;
    }
    bool needs_hid_save[16] = {};
    for (int idx = 1; idx < n_int; ++idx) {
        int u = internal_nodes[idx];
        int prev_u = internal_nodes[idx - 1];
        if (parent[u] != prev_u) {
            needs_hid_save[parent[u]] = true;
        }
    }

    const float* d_h[3] = { nullptr, nullptr, nullptr };
    for (int t = 0; t < 3; ++t) {
        int lid = e3->tap_layers[t];
        int slot = (lid >= 0 && lid < Qwen35Model::NUM_LAYERS) ? target->tap_layer_to_slot[lid] : -1;
        if (slot < 0) return -4;
        d_h[t] = target->d_tap_buf + ((size_t)slot * Qwen35Model::MAX_BATCH + (size_t)tap_row_idx) * (size_t)target->hidden;
    }

    cudaStream_t stream = target->stream;
    e3->tree_stream = stream;
    cudaEventRecord(e3->ev0, stream);
    if (e3->swap_k > 0) {
        swap_ensure_dflash_all(target);
    }

    const int g_fc  = (e3->fc.dtype == 10) ? 64 : 128;
    const int g_ep  = (e3->embed_proj.dtype == 10) ? 64 : 128;
    const int g_q   = (e3->q_proj.dtype == 10) ? 64 : 128;
    const int g_o   = (e3->o_proj.dtype == 10) ? 64 : 128;
    const int g_mlp = (e3->gate_proj.dtype == 10) ? 64 : 128;
    const int g_dn  = (e3->down_proj.dtype == 10) ? 64 : 128;
    const QuantLinear& lm = (e3->draft_vocab_size > 0) ? e3->lm_head : target->lm_head;
    const int vocab_n = (e3->draft_vocab_size > 0) ? e3->draft_vocab_size : Qwen35Model::VOCAB;
    const int g_lm  = (lm.dtype == 10) ? 64 : 128;

    auto emit_e3_tree_step = [&](bool is_top2) {
        const float* emb_in = e3->d_emb_raw;
        if (e3->embed_proj.dtype != 0) {
            quantize_x(target, e3->d_emb_raw, target->hidden, g_ep);
            launch_linear_prequant(target, e3->embed_proj, e3->d_emb);
            emb_in = e3->d_emb;
        }

        const int g_k = (e3->k_proj.dtype == 10) ? 64 : 128;
        const int g_v = (e3->v_proj.dtype == 10) ? 64 : 128;
        launch_e3_dual_norm_concat_quant(target, e3, emb_in, e3->d_hid, g_q);
        launch_linear_prequant(target, e3->q_proj, target->d_qkv);
        if (g_k != g_q) launch_e3_dual_norm_concat_quant(target, e3, emb_in, e3->d_hid, g_k);
        launch_linear_prequant(target, e3->k_proj, target->d_k);
        if (g_v != g_k) launch_e3_dual_norm_concat_quant(target, e3, emb_in, e3->d_hid, g_v);
        launch_linear_prequant(target, e3->v_proj, target->d_v);

        eagle3_qk_rope_cache_kernel<<<e3->num_q_heads + e3->num_kv_heads, e3->head_dim, 0, stream>>>(
            target->d_qkv, target->d_k, target->d_v,
            e3->q_norm, e3->k_norm,
            e3->d_k_cache, e3->d_v_cache, e3->d_k_scale, e3->d_v_scale,
            e3->num_q_heads, e3->num_kv_heads, e3->head_dim,
            e3->rotary_dim, e3->d_rope_inv_freq, e3->rms_eps, e3->gemma_norm,
            e3->d_tree_params
        );
        if (e3->head_dim == 128) {
            eagle3_attn_decode_tree_kernel<128><<<e3->num_q_heads, 32, 0, stream>>>(
                target->d_qkv, e3->d_k_cache, e3->d_v_cache, e3->d_k_scale, e3->d_v_scale,
                reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s,
                e3->num_q_heads, e3->num_kv_heads, g_o,
                e3->d_tree_params
            );
        } else {
            eagle3_attn_decode_tree_kernel<256><<<e3->num_q_heads, 32, 0, stream>>>(
                target->d_qkv, e3->d_k_cache, e3->d_v_cache, e3->d_k_scale, e3->d_v_scale,
                reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s,
                e3->num_q_heads, e3->num_kv_heads, g_o,
                e3->d_tree_params
            );
        }
        launch_linear_prequant(target, e3->o_proj, target->d_proj);

        const bool up_diff = (e3->up_proj.dtype != e3->gate_proj.dtype);
        launch_e3_rmsnorm_quant(target, e3, e3->d_hid, target->d_proj, e3->post_attn_layernorm,
                                up_diff ? target->d_norm : nullptr, g_mlp);
        launch_linear_prequant(target, e3->gate_proj, target->d_mlp_gate);
        if (up_diff) {
            quantize_x(target, target->d_norm, e3->draft_hidden, (e3->up_proj.dtype == 10) ? 64 : 128);
        }
        launch_linear_prequant(target, e3->up_proj, target->d_mlp_up);
        eagle3_swiglu_quant_kernel<<<e3->inter_size / 256, 256, 0, stream>>>(
            target->d_mlp_gate, target->d_mlp_up,
            reinterpret_cast<int8_t*>(target->d_x_q8), target->d_x_s, g_dn
        );
        launch_linear_prequant(target, e3->down_proj, target->d_proj);

        launch_e3_rmsnorm_quant(target, e3, e3->d_hid, target->d_proj, e3->norm, nullptr, g_lm);

        if (is_top2) {
            launch_linear_prequant(target, lm, target->d_logits);
            eagle3_logits_top2_kernel<<<1, 256, 0, stream>>>(
                target->d_logits, vocab_n, e3->d_d2t, e3->draft_vocab_size, Qwen35Model::VOCAB, target->d_next_tok, e3->d2t_absolute
            );
            cudaMemcpyAsync(target->h_tok_pinned, target->d_next_tok, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        } else {
            launch_linear_prequant_m_argmax(target, lm, target->d_x_q8, target->d_x_s, target->d_next_tok, 1);
            if (e3->draft_vocab_size > 0 && e3->d_d2t) {
                eagle3_map_d2t_kernel<<<1, 1, 0, stream>>>(
                    target->d_next_tok, e3->d_d2t, e3->draft_vocab_size, Qwen35Model::VOCAB, e3->d2t_absolute
                );
            }
            cudaMemcpyAsync(target->h_tok_pinned, target->d_next_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        }
    };

    // Step 0 preamble: fuse 3 target hidden taps -> fc -> e3->d_hid
    launch_e3_concat3_quant(target, d_h[0], d_h[1], d_h[2], g_fc);
    launch_linear_prequant(target, e3->fc, e3->d_hid);

    out_tokens[0] = last_token;
    const int base_kv = e3->kv_len;
    int kv_count = 0;
    uint32_t node_kv_mask[16] = {};
    for (int i = 0; i < 16; ++i) e3->tree_node_kv_slot[i] = -1;

    int prev_u = -1;
    for (int idx = 0; idx < n_int; ++idx) {
        const int u = internal_nodes[idx];
        const int slot = kv_count++;
        e3->tree_node_kv_slot[u] = slot;
        node_kv_mask[u] = (u == 0) ? (1u << slot) : (node_kv_mask[parent[u]] | (1u << slot));

        // Restore parent's output hidden state only when non-contiguous (node 0 already has fc(taps))
        if (u > 0 && parent[u] != prev_u) {
            cudaMemcpyAsync(
                e3->d_hid,
                e3->d_tree_hid + (size_t)parent[u] * e3->draft_hidden,
                (size_t)e3->draft_hidden * sizeof(float),
                cudaMemcpyDeviceToDevice, stream
            );
        }

        int32_t tok_u = out_tokens[u];
        if (tok_u < 0 || tok_u >= Qwen35Model::VOCAB) tok_u = 0;
        launch_embed_q8_async(target, &tok_u, 1, e3->d_emb_raw, stream);

        e3->h_tree_params_pin[0] = pos + depth[u];
        e3->h_tree_params_pin[1] = base_kv + slot;
        e3->h_tree_params_pin[2] = base_kv;
        e3->h_tree_params_pin[3] = static_cast<int32_t>(node_kv_mask[u]);
        e3->h_tree_params_pin[4] = kv_count;
        cudaMemcpyAsync(e3->d_tree_params, e3->h_tree_params_pin, 5 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

        const bool is_top2 = (n_children[u] == 2);
        const int tg_idx = is_top2 ? 1 : 0;
        if (!e3->tree_graph_exec[tg_idx] && !e3->tree_graph_failed[tg_idx]) {
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                emit_e3_tree_step(is_top2);
                if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph) {
                    if (cudaGraphInstantiate(&e3->tree_graph_exec[tg_idx], graph, nullptr, nullptr, 0) != cudaSuccess) {
                        e3->tree_graph_exec[tg_idx] = nullptr;
                        e3->tree_graph_failed[tg_idx] = true;
                    }
                    cudaGraphDestroy(graph);
                } else {
                    e3->tree_graph_failed[tg_idx] = true;
                }
            } else {
                e3->tree_graph_failed[tg_idx] = true;
            }
        }
        if (e3->tree_graph_exec[tg_idx]) {
            cudaGraphLaunch(e3->tree_graph_exec[tg_idx], stream);
        } else {
            emit_e3_tree_step(is_top2);
        }

        // Save updated e3->d_hid only if a non-contiguous child will need it later
        if (needs_hid_save[u]) {
            cudaMemcpyAsync(
                e3->d_tree_hid + (size_t)u * e3->draft_hidden,
                e3->d_hid,
                (size_t)e3->draft_hidden * sizeof(float),
                cudaMemcpyDeviceToDevice, stream
            );
        }

        if (idx == n_int - 1 && out_draft_ms) {
            cudaEventRecord(e3->ev1, stream);
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) return -11;

        for (int c = 0; c < n_children[u]; ++c) {
            int32_t tok_c = target->h_tok_pinned[c];
            if (tok_c < 0 || tok_c >= Qwen35Model::VOCAB) tok_c = 0;
            out_tokens[children[u][c]] = tok_c;
        }
        prev_u = u;
    }

    if (e3->swap_k > 0) {
        for (int k = 0; k < target->swap_k; ++k) {
            if (target->swap_target_bytes[k] > 0) {
                cudaMemcpyAsync(
                    target->swap_vram[k], target->h_target_swap_src[k],
                    target->swap_target_bytes[k], cudaMemcpyHostToDevice, target->copy_stream
                );
            }
            cudaEventRecord(target->ev_target_layer_ready[k], target->copy_stream);
        }
        target->target_restore_inflight = true;
    }

    e3->kv_len = base_kv + kv_count;
    if (out_draft_ms) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e3->ev0, e3->ev1);
        *out_draft_ms = ms;
    }
    return 0;
}

MGTM_API int32_t magatama_eagle3_commit_tree_kv(
    void* eagle3_handle,
    int32_t base_kv_pos,
    const int32_t* accepted_nodes,
    int32_t num_accepted
) {
    using namespace magatama;
    if (!eagle3_handle || !accepted_nodes || num_accepted <= 0) return -1;
    auto* e3 = static_cast<Eagle3Drafter*>(eagle3_handle);
    if (base_kv_pos < 0) base_kv_pos = 0;

    int32_t src_slots[16] = {};
    int32_t m = 0;
    bool need_compact = false;
    for (int k = 0; k < num_accepted && k < 16; ++k) {
        int node = accepted_nodes[k];
        if (node < 0 || node >= 16) continue;
        int slot = e3->tree_node_kv_slot[node];
        if (slot >= 0) {
            src_slots[m] = slot;
            if (slot != m) need_compact = true;
            m++;
        }
    }

    if (need_compact && m > 0 && e3->d_tree_kv_src) {
        cudaStream_t stream = e3->tree_stream;
        cudaMemcpyAsync(e3->d_tree_kv_src, src_slots, (size_t)m * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        eagle3_compact_kv_kernel<<<e3->num_kv_heads, e3->head_dim, 0, stream>>>(
            e3->d_k_cache, e3->d_v_cache, e3->d_k_scale, e3->d_v_scale,
            e3->num_kv_heads, e3->head_dim, base_kv_pos, e3->d_tree_kv_src, m
        );
    }

    int32_t new_kv = base_kv_pos + m;
    if (new_kv > e3->max_ctx) new_kv = e3->max_ctx;
    e3->kv_len = new_kv;
    return 0;
}

} // extern "C"
