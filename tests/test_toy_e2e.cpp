// tests/test_toy_e2e.cpp - End-to-end synthetic toy-model smoke test for CI (Issue #32)
// Verifies without requiring a physical GPU:
//   1. Portable MappedFile (POSIX mmap/madvise & Win32 MapViewOfFile) loading a toy .mgtm (Issue #31)
//   2. Binary header, metadata JSON, tensor directory, and 128-byte alignment invariants
//   3. SpeculativeScheduler E2E forward / verify / snapshot / restore / rollback_deltanet parity
//      across BASELINE, MTP, DFLASH, DSPARK, and DFLY modes
//   4. OpenAI-compatible HTTP/JSON/SSE formatting & request parsing (Issue #29)

#include "mgtm_format.h"
#include "mgtm_mmap.hpp"
#include "mgtm_http.hpp"
#include "magatama_spec_sched.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

// Deterministic stateful synthetic target model (simulating DeltaNet + KV state)
struct ToyTargetModel {
    uint64_t state = 0x9E3779B97F4A7C15ULL;
    uint64_t snap_state = 0;
    int32_t  snap_pos = 0;
    std::vector<uint64_t> state_hist;
    int32_t  last_batch_pos0 = 0;
    std::vector<int32_t> last_batch_toks;
    int32_t  n_snapshots = 0;
    int32_t  n_restores = 0;
    int32_t  n_rollbacks = 0;

    void reset() {
        state = 0x9E3779B97F4A7C15ULL;
        snap_state = 0;
        snap_pos = 0;
        state_hist.clear();
        state_hist.push_back(state);
    }

    static uint64_t mix(uint64_t s, int32_t tok, int32_t pos) {
        uint64_t x = s ^ ((uint64_t)(uint32_t)tok * 0xBF58476D1CE4E5B9ULL) ^ ((uint64_t)(uint32_t)pos * 0x94D049BB133111EBULL);
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }

    int32_t step_one(int32_t tok, int32_t pos) {
        state = mix(state, tok, pos);
        if ((size_t)(pos + 1) >= state_hist.size()) state_hist.resize((size_t)(pos + 2), 0);
        state_hist[(size_t)(pos + 1)] = state;
        // Vocabulary in [1..255], EOS = 250
        return (int32_t)((state % 240ULL) + 1ULL);
    }
};

struct ToyDrafter {
    ToyTargetModel* target = nullptr;
    int32_t mismatch_every = 3; // force periodic partial rejection to exercise rollback
    int32_t call_idx = 0;
};

static void test_toy_mgtm_mmap(const char* path) {
    FILE* fp = std::fopen(path, "rb");
    assert(fp != nullptr);
    assert(magatama::mgtm_fseek64(fp, 0, SEEK_END) == 0);
    int64_t fsz = magatama::mgtm_ftell64(fp);
    std::fclose(fp);
    assert(fsz >= (int64_t)mgtm::MGTM_HEADER_SIZE);

    magatama::MappedFile mf;
    assert(mf.open_slice(path, 0, (uint64_t)fsz, true));
    assert(mf.is_open());
    assert(mf.size() == (size_t)fsz);

    const auto* hdr = reinterpret_cast<const mgtm::MgtmHeader*>(mf.data());
    assert(std::memcmp(hdr->magic, mgtm::MGTM_MAGIC, 8) == 0);
    assert(hdr->format_version == mgtm::MGTM_FORMAT_VERSION);
    assert(hdr->header_size == mgtm::MGTM_HEADER_SIZE);
    assert(hdr->file_size == (uint64_t)mf.size());
    assert(hdr->tensor_count >= 4);
    assert((hdr->vram_data_offset % mgtm::MGTM_ALIGN_BYTES) == 0);
    assert((hdr->host_data_offset % mgtm::MGTM_ALIGN_BYTES) == 0);
    assert(hdr->vram_data_size > 0);
    assert(hdr->host_data_size > 0);

    std::string meta(reinterpret_cast<const char*>(mf.data() + hdr->metadata_offset), (size_t)hdr->metadata_size);
    assert(meta.find("qwen3_5_toy") != std::string::npos);

    const auto* descs = reinterpret_cast<const mgtm::MgtmTensorDesc*>(mf.data() + hdr->tensor_dir_offset);
    const char* strs = reinterpret_cast<const char*>(mf.data() + hdr->string_table_offset);
    int vram_cnt = 0, host_cnt = 0;
    for (uint32_t i = 0; i < hdr->tensor_count; ++i) {
        const auto& d = descs[i];
        std::string name(strs + d.name_offset, d.name_length);
        assert(!name.empty());
        assert((d.data_offset % mgtm::MGTM_ALIGN_BYTES) == 0);
        assert(d.data_offset + d.padded_bytes <= hdr->file_size);
        if (d.location == (uint8_t)mgtm::MgtmLocation::DEVICE_VRAM) vram_cnt++;
        else if (d.location == (uint8_t)mgtm::MgtmLocation::HOST_PINNED) host_cnt++;
    }
    assert(vram_cnt >= 4 && host_cnt >= 1);
    const uint32_t tc = hdr->tensor_count;
    mf.close();
    assert(!mf.is_open());
    std::printf("[PASS] toy .mgtm mmap + header + tensor dir (%u tensors: %d VRAM, %d HOST)\n",
                tc, vram_cnt, host_cnt);
}

static std::vector<int32_t> run_mode(magatama::SpecMode mode, int32_t n_tokens, int32_t* out_rollbacks) {
    ToyTargetModel tm;
    tm.reset();
    // Prefill prompt token 42 at pos=0 -> first token
    int32_t first_tok = tm.step_one(42, 0);

    if (mode == magatama::SpecMode::BASELINE) {
        std::vector<int32_t> out = {first_tok};
        int32_t cur = first_tok;
        for (int32_t p = 1; p < n_tokens; ++p) {
            cur = tm.step_one(cur, p);
            out.push_back(cur);
        }
        if (out_rollbacks) *out_rollbacks = 0;
        return out;
    }

    magatama::TargetCallbacks tcb;
    tcb.handle = &tm;
    tcb.step = [](void* h, int32_t tok, int32_t pos, int32_t, int32_t* out_tok, float* out_ms) -> int32_t {
        auto* m = static_cast<ToyTargetModel*>(h);
        *out_tok = m->step_one(tok, pos);
        if (out_ms) *out_ms = 0.1f;
        return 0;
    };
    tcb.step_batch = [](void* h, const int32_t* toks, int32_t M, int32_t pos0, int32_t,
                        int32_t* out_toks, float* out_ms) -> int32_t {
        auto* m = static_cast<ToyTargetModel*>(h);
        m->last_batch_pos0 = pos0;
        m->last_batch_toks.assign(toks, toks + M);
        for (int32_t i = 0; i < M; ++i) {
            out_toks[i] = m->step_one(toks[i], pos0 + i);
        }
        if (out_ms) *out_ms = 0.2f;
        return 0;
    };
    tcb.snapshot_state = [](void* h) -> int32_t {
        auto* m = static_cast<ToyTargetModel*>(h);
        m->snap_state = m->state;
        m->n_snapshots++;
        return 0;
    };
    tcb.restore_state = [](void* h) -> int32_t {
        auto* m = static_cast<ToyTargetModel*>(h);
        m->state = m->snap_state;
        m->n_restores++;
        return 0;
    };
    tcb.rollback_deltanet = [](void* h, int32_t n_acc) -> int32_t {
        auto* m = static_cast<ToyTargetModel*>(h);
        m->state = m->snap_state;
        for (int32_t i = 0; i < n_acc && i < (int32_t)m->last_batch_toks.size(); ++i) {
            m->step_one(m->last_batch_toks[(size_t)i], m->last_batch_pos0 + i);
        }
        m->n_rollbacks++;
        return 0;
    };

    ToyDrafter mtp_d{&tm, 2, 0};
    ToyDrafter df_d{&tm, 3, 0};

    auto make_drafter_fn = [](void* ud, const magatama::DraftRequest& req, magatama::DraftOutput* out) -> int32_t {
        auto* d = static_cast<ToyDrafter*>(ud);
        d->call_idx++;
        uint64_t sim = d->target->state;
        int32_t cur = req.last_token;
        int32_t k = req.max_draft_tokens;
        for (int32_t i = 0; i < k; ++i) {
            sim = ToyTargetModel::mix(sim, cur, req.pos + i);
            int32_t pred = (int32_t)((sim % 240ULL) + 1ULL);
            // Intentionally inject a mismatch on some positions to test rollback
            if ((d->call_idx % d->mismatch_every == 0) && i == (k / 2)) {
                pred = (pred % 240) + 1;
            }
            out->tokens[i] = pred;
            out->margins[i] = 2.5f;
            cur = pred;
        }
        out->count = k;
        out->has_margins = true;
        out->draft_ms = 0.05f;
        return 0;
    };

    magatama::DrafterCallbacks mtp_cb;
    mtp_cb.kind = magatama::DrafterKind::MTP;
    mtp_cb.user_data = &mtp_d;
    mtp_cb.max_k = 3;
    mtp_cb.is_autoregressive = true;
    mtp_cb.draft_block = make_drafter_fn;

    magatama::DrafterCallbacks df_cb;
    df_cb.kind = magatama::DrafterKind::DFLASH;
    df_cb.user_data = &df_d;
    df_cb.max_k = 3;
    df_cb.is_autoregressive = false;
    df_cb.draft_block = make_drafter_fn;

    magatama::SpecConfig cfg;
    cfg.mode = mode;
    cfg.max_ctx = 512;
    cfg.eos_token = 250;
    cfg.mtp_m = 4;
    cfg.dflash_m = 4;

    magatama::SpeculativeScheduler sched(tcb, cfg, mtp_cb, df_cb);
    std::vector<int32_t> out = {first_tok};
    std::vector<int32_t> spec_out;
    int32_t rc = sched.generate(first_tok, 1, n_tokens - 1, &spec_out, 0, 1,
        [&](int32_t tok_id) -> bool {
            out.push_back(tok_id);
            return true;
        });
    assert(rc == 0);
    if (out_rollbacks) *out_rollbacks = tm.n_rollbacks;
    return out;
}

static void test_spec_e2e_parity() {
    constexpr int32_t N = 24;
    auto base = run_mode(magatama::SpecMode::BASELINE, N, nullptr);
    assert((int32_t)base.size() == N);

    const magatama::SpecMode modes[] = {
        magatama::SpecMode::MTP,
        magatama::SpecMode::DFLASH,
        magatama::SpecMode::DSPARK,
        magatama::SpecMode::DFLY,
    };
    for (auto m : modes) {
        int32_t rb = 0;
        auto got = run_mode(m, N, &rb);
        assert(got.size() == base.size());
        for (size_t i = 0; i < base.size(); ++i) {
            if (got[i] != base[i]) {
                std::fprintf(stderr, "[FAIL] mode=%s mismatch at idx=%zu: got=%d base=%d\n",
                             magatama::spec_mode_name(m), i, got[i], base[i]);
                std::abort();
            }
        }
        assert(rb > 0); // confirm rollback path actually fired and preserved exact parity
        std::printf("[PASS] SpeculativeScheduler %s: %d/%d exact token parity (rollbacks=%d)\n",
                    magatama::spec_mode_name(m), N, N, rb);
    }
}

static void test_http_openai_helpers() {
    const std::string raw =
        "POST /v1/chat/completions?foo=1 HTTP/1.1\r\n"
        "Host: 127.0.0.1:8080\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: 147\r\n\r\n"
        "{\"model\":\"qwen3.5\",\"temperature\":0.7,\"top_p\":0.9,\"top_k\":40,\"max_tokens\":64,"
        "\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Hello\\nWorld\"}]}";
    magatama::http::HttpRequest hreq;
    size_t hdr_end = 0, clen = 0;
    assert(magatama::http::parse_http_request(raw, hreq, hdr_end, clen));
    assert(hreq.method == "POST");
    assert(hreq.path == "/v1/chat/completions");
    assert(clen == 147);

    magatama::http::ChatCompletionRequest creq;
    assert(magatama::http::parse_chat_completion_request(raw.substr(hdr_end), creq));
    assert(creq.model == "qwen3.5");
    assert(creq.stream == true);
    assert(creq.max_tokens == 64);
    assert(creq.top_k == 40);
    assert(creq.messages.size() == 1);
    assert(creq.messages[0].role == "user");
    assert(creq.messages[0].content == "Hello\nWorld");

    std::string prompt = magatama::http::format_qwen_chat_prompt(creq.messages, true);
    assert(prompt.find("<|im_start|>user\nHello\nWorld<|im_end|>") != std::string::npos);
    assert(prompt.find("<think>\n\n</think>\n\n") != std::string::npos);

    std::string resp = magatama::http::build_chat_completion_json("id1", "qwen3.5", 1000, "Hi \"there\"", 10, 4, "stop");
    assert(resp.find("\"chat.completion\"") != std::string::npos);
    assert(resp.find("Hi \\\"there\\\"") != std::string::npos);

    std::string sse = magatama::http::build_sse_chunk("id1", "qwen3.5", 1000, "Hi", "", false);
    assert(sse.rfind("data: ", 0) == 0);
    assert(sse.find("\"chat.completion.chunk\"") != std::string::npos);
    std::printf("[PASS] OpenAI HTTP/JSON/SSE parser & formatter checks succeeded.\n");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <toy_model.mgtm>\n", argv[0]);
        return 1;
    }
    test_toy_mgtm_mmap(argv[1]);
    test_spec_e2e_parity();
    test_http_openai_helpers();
    std::printf("[ALL PASS] test_toy_e2e completed cleanly.\n");
    return 0;
}
