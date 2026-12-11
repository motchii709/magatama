// tests/test_mgtm_cpp.cpp
// C++17 compile-and-run ABI / format / scheduler unit test for Magatama headers.

#include "magatama_cuda.h"
#include "magatama_spec_sched.hpp"
#include "mgtm_format.h"
#include "mgtm_mmap.hpp"
#include "mgtm_http.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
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

    // 5. Verify MappedFile & HTTP headers compile cleanly in C++17
    magatama::MappedFile mf;
    assert(!mf.is_open() && mf.data() == nullptr && mf.size() == 0);
    assert(magatama::http::json_escape("a\"b\nc") == "a\\\"b\\nc");

    std::printf("[PASS] test_mgtm_cpp: ABI, format, scheduler, mmap, and HTTP checks succeeded.\n");
    return 0;
}
