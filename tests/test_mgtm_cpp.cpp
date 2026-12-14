// tests/test_mgtm_cpp.cpp
// C++17 compile-and-run ABI / format / scheduler / mmap / suffix unit test for Magatama headers.

#include "magatama_cuda.h"
#include "magatama_spec_sched.hpp"
#include "magatama_suffix_drafter.hpp"
#include "mgtm_format.h"
#include "mgtm_mmap.hpp"
#include "mgtm_http.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <limits>
#include <type_traits>

int main() {
    // 1. Verify .mgtm binary format constants & helpers
    static_assert(sizeof(mgtm::MgtmHeader) == mgtm::MGTM_HEADER_SIZE, "MgtmHeader size");
    static_assert(sizeof(mgtm::MgtmTensorDesc) == mgtm::MGTM_TENSOR_DESC_SIZE, "MgtmTensorDesc size");
    static_assert(mgtm::align_up(1, 128) == 128, "align_up(1, 128)");
    static_assert(mgtm::align_up(128, 128) == 128, "align_up(128, 128)");
    static_assert(mgtm::align_up(129, 128) == 256, "align_up(129, 128)");
    static_assert(mgtm::dtype_group_size(mgtm::MgtmDtype::Q8_0) == 32u, "Q8_0 G=32");
    static_assert(mgtm::dtype_group_size(mgtm::MgtmDtype::Q2_DP4A) == 64u, "Q2 G=64");
    static_assert(mgtm::dtype_group_size(mgtm::MgtmDtype::Q3_DP4A) == 128u, "Q3 G=128");
    static_assert(mgtm::dtype_group_size(mgtm::MgtmDtype::Q4_DP4A) == 128u, "Q4 G=128");

    // 2. Verify C99 ABI structs zero-init cleanly in C++17
    MgtmDeviceInfo dev{};
    MgtmBenchResult bench{};
    MgtmModelInfo model{};
    assert(sizeof(dev.name) == 128);
    assert(bench.ctx_len == 0);
    assert(model.max_ctx == 0);

    // 3. Verify SpecMode & DrafterKind helpers
    assert(std::strcmp(magatama::spec_mode_name(magatama::SpecMode::BASELINE), "BASELINE") == 0);
    assert(std::strcmp(magatama::spec_mode_name(magatama::SpecMode::MTP), "MTP") == 0);
    assert(std::strcmp(magatama::spec_mode_name(magatama::SpecMode::DFLASH), "DFLASH") == 0);
    assert(std::strcmp(magatama::spec_mode_name(magatama::SpecMode::DSPARK), "DSPARK") == 0);
    assert(std::strcmp(magatama::spec_mode_name(magatama::SpecMode::DFLY), "DFLY") == 0);
    assert(std::strcmp(magatama::drafter_kind_name(magatama::DrafterKind::DFLASH), "DFLASH") == 0);

    magatama::TargetCallbacks cb{};
    assert(!cb.valid());
    assert(!cb.supports_speculation());

    // 4. Verify CUDA Graph warmup, DeltaNet Ping-Pong, Sampling, and VRAM Guard C99 ABI signatures
    using WarmupFn    = int32_t (*)(void*, int32_t, int32_t, int32_t);
    using PingPongFn  = int32_t (*)(void*);
    using SamplingFn  = int32_t (*)(void*, const MgtmSamplingParams*);
    using SetMarginFn = int32_t (*)(int32_t);
    using GetMarginFn = int32_t (*)(void);
    static_assert(std::is_same_v<decltype(&magatama_model_warmup_graphs), WarmupFn>, "WarmupFn ABI");
    static_assert(std::is_same_v<decltype(&magatama_model_is_deltanet_pingpong), PingPongFn>, "PingPongFn ABI");
    static_assert(std::is_same_v<decltype(&magatama_model_set_sampling), SamplingFn>, "SamplingFn ABI");
    static_assert(std::is_same_v<decltype(&magatama_set_vram_margin_mb), SetMarginFn>, "SetMarginFn ABI");
    static_assert(std::is_same_v<decltype(&magatama_get_vram_margin_mb), GetMarginFn>, "GetMarginFn ABI");

    MgtmSamplingParams sp{};
    assert(sp.temperature == 0.0f && sp.top_p == 0.0f && sp.top_k == 0 && sp.seed == 0);

    // 5. Verify MappedFile runtime slice read & overflow rejection (Issue #99 / #100)
    {
        const char* tmp_path = "build/test_mmap_tmp.bin";
        {
            FILE* fp = std::fopen(tmp_path, "wb");
            assert(fp != nullptr);
            const char payload[] = "0123456789ABCDEF";
            std::fwrite(payload, 1, 16, fp);
            std::fclose(fp);
        }
        magatama::MappedFile mf;
        assert(!mf.is_open() && mf.data() == nullptr && mf.size() == 0);
        // Valid slice
        assert(mf.open_slice(tmp_path, 4, 8, false));
        assert(mf.size() == 8 && std::memcmp(mf.data(), "456789AB", 8) == 0);
        mf.close();
        // Out-of-bounds slice
        assert(!mf.open_slice(tmp_path, 12, 8, false));
        // uint64_t overflow (offset + length wraps around to < file size)
        assert(!mf.open_slice(tmp_path, (std::numeric_limits<uint64_t>::max)() - 4ULL, 8ULL, false));
        std::remove(tmp_path);
    }

    // 6. Verify O(1) indexed SuffixDrafter tie-breaking & windowing (Issue #99 / #100)
    {
        magatama::SuffixDrafter sd;
        // History has two occurrences of [10, 20, 30]: earlier -> 99, newer -> 42, 43
        const int32_t seq[] = {10, 20, 30, 99, 1, 2, 10, 20, 30, 42, 43, 5, 10, 20, 30};
        sd.seed(seq, sizeof(seq) / sizeof(seq[0]));
        int32_t out[4] = {};
        int32_t mlen = 0;
        int32_t cnt = sd.propose(3, 3, out, &mlen);
        assert(mlen == 3 && cnt == 3);
        assert(out[0] == 42 && out[1] == 43 && out[2] == 5);
        // Window too small to reach any prior occurrence
        assert(sd.propose(3, 3, out, &mlen, 4) == 0);
    }

    // 7. Verify HTTP JSON escaping
    assert(magatama::http::json_escape("a\"b\nc") == "a\\\"b\\nc");

    // 8. Verify Model-Agnostic SpecTree topology, branch slots, and longest-match evaluation
    {
        magatama::SpecTree t = magatama::SpecTree::make_default_m8_template();
        assert(t.num_nodes == 8);
        assert(t.num_branch_slots == 2); // Only nodes 0 and 1 have non-contiguous children
        assert(t.depth[0] == 0 && t.depth[4] == 4 && t.depth[5] == 2 && t.depth[6] == 1 && t.depth[7] == 2);
        // Ancestor masks: node 5 (0->1->5) = bits 0,1,5; node 7 (0->6->7) = bits 0,6,7
        assert(t.ancestor_mask[5] == ((1u << 0) | (1u << 1) | (1u << 5)));
        assert(t.ancestor_mask[7] == ((1u << 0) | (1u << 6) | (1u << 7)));
        // Branch save/load slots
        assert(t.branch_save_slot[0] >= 0 && t.branch_save_slot[1] >= 0);
        assert(t.branch_load_slot[5] == t.branch_save_slot[1]);
        assert(t.branch_load_slot[6] == t.branch_save_slot[0]);
        assert(t.branch_load_slot[1] == -1 && t.branch_load_slot[7] == -1);

        // Assign tokens: 0:100 -> 1:101 -> 2:102 -> 3:103 -> 4:104; 1->5:205; 0->6:206 -> 7:207
        const int32_t toks[8] = {100, 101, 102, 103, 104, 205, 206, 207};
        for (int i = 0; i < 8; ++i) t.tokens[i] = toks[i];

        // Case A: Target chooses top-2 branch at node 0 (206 -> 207 -> bonus 999)
        const int32_t target_a[8] = {206, 102, 103, 104, 888, 777, 207, 999};
        auto ev_a = magatama::evaluate_spec_tree(t, target_a);
        assert(ev_a.num_accepted == 3);
        assert(ev_a.accepted_nodes[0] == 0 && ev_a.accepted_nodes[1] == 6 && ev_a.accepted_nodes[2] == 7);
        assert(ev_a.emitted_tokens[0] == 206 && ev_a.emitted_tokens[1] == 207 && ev_a.emitted_tokens[2] == 999);
        assert(ev_a.tap_row_idx == 7);

        // Case B: Target chooses top-2 branch at node 1 (101 -> 205 -> bonus 555)
        const int32_t target_b[8] = {101, 205, 103, 104, 888, 555, 207, 999};
        auto ev_b = magatama::evaluate_spec_tree(t, target_b);
        assert(ev_b.num_accepted == 3);
        assert(ev_b.accepted_nodes[0] == 0 && ev_b.accepted_nodes[1] == 1 && ev_b.accepted_nodes[2] == 5);
        assert(ev_b.emitted_tokens[0] == 101 && ev_b.emitted_tokens[1] == 205 && ev_b.emitted_tokens[2] == 555);
        assert(ev_b.tap_row_idx == 5);

        // Case C: Full depth-4 spine (5 tokens emitted!)
        const int32_t target_c[8] = {101, 102, 103, 104, 666, 555, 207, 999};
        auto ev_c = magatama::evaluate_spec_tree(t, target_c);
        assert(ev_c.num_accepted == 5);
        assert(ev_c.emitted_tokens[4] == 666 && ev_c.tap_row_idx == 4);

        // M=4 template: 0 -> 1 -> 2, 0 -> 3 (1 branch slot, 2 internal steps)
        magatama::SpecTree t4 = magatama::SpecTree::make_default_m4_template();
        assert(t4.num_nodes == 4 && t4.num_branch_slots == 1);
        assert(t4.branch_save_slot[0] == 0 && t4.branch_load_slot[3] == 0 && t4.branch_load_slot[1] == -1);
        const int32_t toks4[4] = {10, 11, 12, 23};
        for (int i = 0; i < 4; ++i) t4.tokens[i] = toks4[i];
        const int32_t target4[4] = {23, 12, 99, 77};
        auto ev4 = magatama::evaluate_spec_tree(t4, target4);
        assert(ev4.num_accepted == 2 && ev4.accepted_nodes[1] == 3 && ev4.emitted_tokens[1] == 77);
    }

    std::printf("[PASS] test_mgtm_cpp: ABI, format, scheduler, mmap, suffix, HTTP, and SpecTree checks succeeded.\n");
    return 0;
}
