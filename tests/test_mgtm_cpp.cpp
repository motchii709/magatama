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

    std::printf("[PASS] test_mgtm_cpp: ABI, format, scheduler, mmap, suffix, and HTTP checks succeeded.\n");
    return 0;
}
