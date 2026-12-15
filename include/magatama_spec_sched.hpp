#pragma once

// ============================================================================
// magatama_spec_sched.hpp
// Self-contained C++17 header-only Speculative Decoding Scheduler for Magatama
// Supports: BASELINE, MTP, DFLASH, DSPARK (Confidence-Scheduled Dynamic M),
//           and DFLY (Hybrid MTP + DFlash Adaptive Switching).
//
// Zero external dependencies. Warning-free under MSVC /W3 /std:c++17.
// ============================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <vector>

#include "magatama_spec_tree.hpp"

namespace magatama {

// ----------------------------------------------------------------------------
// Modes & Drafter Kinds
// ----------------------------------------------------------------------------

enum class SpecMode : int32_t {
    BASELINE    = 0,
    MTP         = 1,
    DFLASH      = 2,
    DSPARK      = 3,
    DFLY        = 4,
    SUFFIX      = 5,
    EAGLE3      = 6,
    EAGLE3_TREE = 7
};

inline const char* spec_mode_name(SpecMode mode) noexcept {
    switch (mode) {
        case SpecMode::BASELINE:    return "BASELINE";
        case SpecMode::MTP:         return "MTP";
        case SpecMode::DFLASH:      return "DFLASH";
        case SpecMode::DSPARK:      return "DSPARK";
        case SpecMode::DFLY:        return "DFLY";
        case SpecMode::SUFFIX:      return "SUFFIX";
        case SpecMode::EAGLE3:      return "EAGLE3";
        case SpecMode::EAGLE3_TREE: return "EAGLE3-TREE";
        default:                    return "UNKNOWN";
    }
}

enum class DrafterKind : int32_t {
    NONE   = 0,
    MTP    = 1,
    DFLASH = 2,
    SUFFIX = 3
};

inline const char* drafter_kind_name(DrafterKind kind) noexcept {
    switch (kind) {
        case DrafterKind::NONE:   return "NONE";
        case DrafterKind::MTP:    return "MTP";
        case DrafterKind::DFLASH: return "DFLASH";
        case DrafterKind::SUFFIX: return "SUFFIX";
        default:                  return "UNKNOWN";
    }
}

// ----------------------------------------------------------------------------
// Target Model Verification Interface
// Matches magatama_cuda.h C API:
//   magatama_model_step
//   magatama_model_step_batch
//   magatama_model_snapshot_state
//   magatama_model_restore_state
// ----------------------------------------------------------------------------

struct TargetCallbacks {
    void* handle = nullptr;

    std::function<int32_t(
        void* handle,
        int32_t token_id,
        int32_t pos,
        int32_t compute_logits,
        int32_t* out_next_token,
        float* out_step_ms
    )> step;

    std::function<int32_t(
        void* handle,
        const int32_t* token_ids,
        int32_t M,
        int32_t pos0,
        int32_t compute_logits,
        int32_t* out_next_tokens,
        float* out_step_ms
    )> step_batch;

    // Issue #111: Optional fused CUDA Graph verify + GPU accept packet callback.
    // Returns n_accepted, n_emitted, hit_eos, and emitted_tokens[0..n_emitted-1] computed directly on GPU.
    std::function<int32_t(
        void* handle,
        const int32_t* token_ids,
        int32_t M,
        int32_t pos0,
        int32_t eos_token,
        int32_t* out_n_accepted,
        int32_t* out_n_emitted,
        int32_t* out_hit_eos,
        int32_t* out_emitted_tokens,
        float* out_step_ms
    )> verify_batch;

    std::function<int32_t(void* handle)> snapshot_state;
    std::function<int32_t(void* handle)> restore_state;
    // Optional 0.6 ms bit-exact DeltaNet-only rollback (replaces restore_state + full-model replay)
    std::function<int32_t(void* handle, int32_t accepted_tokens)> rollback_deltanet;

    // Optional model-agnostic Tree Speculative Verification callbacks
    std::function<int32_t(
        void* handle,
        const int32_t* token_ids,
        const int32_t* depth,
        const uint32_t* ancestor_mask,
        const int32_t* branch_load_slot,
        const int32_t* branch_save_slot,
        int32_t num_branch_slots,
        int32_t M,
        int32_t pos0,
        int32_t compute_logits,
        int32_t* out_next_tokens,
        float* out_step_ms
    )> step_tree;

    std::function<int32_t(
        void* handle,
        int32_t pos0,
        const int32_t* accepted_nodes,
        int32_t num_accepted
    )> commit_tree_path;

    bool valid() const noexcept {
        return static_cast<bool>(step) || static_cast<bool>(step_batch);
    }

    bool supports_speculation() const noexcept {
        return static_cast<bool>(step_batch)
            && static_cast<bool>(snapshot_state)
            && (static_cast<bool>(rollback_deltanet) || static_cast<bool>(restore_state));
    }

    bool supports_tree() const noexcept {
        return static_cast<bool>(step_tree)
            && static_cast<bool>(commit_tree_path)
            && static_cast<bool>(snapshot_state);
    }
};

// Convenience binder for raw C API function pointers from magatama_cuda.h
template <typename StepFn, typename StepBatchFn, typename SnapFn, typename RestoreFn>
inline TargetCallbacks make_target_callbacks(
    void* handle,
    StepFn step_fn,
    StepBatchFn step_batch_fn,
    SnapFn snapshot_fn,
    RestoreFn restore_fn
) {
    TargetCallbacks cb;
    cb.handle         = handle;
    cb.step           = step_fn;
    cb.step_batch     = step_batch_fn;
    cb.snapshot_state = snapshot_fn;
    cb.restore_state  = restore_fn;
    return cb;
}

template <typename StepFn, typename StepBatchFn, typename SnapFn, typename RestoreFn, typename RollbackFn>
inline TargetCallbacks make_target_callbacks(
    void* handle,
    StepFn step_fn,
    StepBatchFn step_batch_fn,
    SnapFn snapshot_fn,
    RestoreFn restore_fn,
    RollbackFn rollback_fn
) {
    TargetCallbacks cb;
    cb.handle            = handle;
    cb.step              = step_fn;
    cb.step_batch        = step_batch_fn;
    cb.snapshot_state    = snapshot_fn;
    cb.restore_state     = restore_fn;
    cb.rollback_deltanet = rollback_fn;
    return cb;
}

// ----------------------------------------------------------------------------
// Abstract Drafter Interface (Works identically for MTP, DFlash, and DFly)
// ----------------------------------------------------------------------------

struct DraftRequest {
    int32_t last_token = 0;
    int32_t pos = 0;
    int32_t max_draft_tokens = 0;       // K = M - 1 (at most 15)
    int32_t tap_row_idx = 0;            // Row index in the previous target forward pass
    int32_t tap_batch_m = 1;            // Batch M of the previous target forward pass
    float   early_stop_survival = 0.0f; // > 0 enables AR survival early-stop hint
};

struct DraftOutput {
    int32_t tokens[15] = {};
    float   margins[15] = {};           // Per-token (top1 - top2) logit margin
    int32_t count = 0;                  // Number of valid drafted tokens in [0..15]
    bool    has_margins = false;
    bool    early_stopped = false;
    float   draft_ms = 0.0f;            // Optional self-reported latency; <= 0 uses host timer
};

struct DrafterCallbacks {
    DrafterKind kind = DrafterKind::NONE;
    void* user_data = nullptr;
    int32_t max_k = 15;                 // Maximum draft tokens this drafter supports
    bool is_autoregressive = false;     // true for MTP, false for parallel block DFlash

    // Option A: Block drafting callback (works for DFlash and MTP)
    std::function<int32_t(
        void* user_data,
        const DraftRequest& req,
        DraftOutput* out
    )> draft_block;

    // Option B: Per-step AR drafting callback (ideal for MTP with DSpark early-stopping)
    // step_idx is 0..max_k-1; prev_token is last_token for step_idx==0, else previous draft.
    std::function<int32_t(
        void* user_data,
        int32_t step_idx,
        int32_t prev_token,
        int32_t pos,
        int32_t tap_row_idx,
        int32_t tap_batch_m,
        int32_t* out_token,
        float* out_margin,
        bool* out_has_margin
    )> draft_step;

    // Optional commit notification after target verification & any rollback replay.
    // Tells stateful drafters the exact committed position and tapped hidden-state row.
    std::function<void(
        void* user_data,
        int32_t n_accepted,
        int32_t n_emitted,
        int32_t next_token,
        int32_t new_pos,
        int32_t tap_row_idx,
        int32_t tap_batch_m
    )> on_commit;

    // Optional Tree Speculative Drafting callbacks (model-agnostic SpecTree)
    std::function<int32_t(
        void* user_data,
        int32_t last_token,
        int32_t pos,
        int32_t tap_row_idx,
        SpecTree* tree,
        float* out_draft_ms
    )> draft_tree;

    std::function<void(
        void* user_data,
        const int32_t* accepted_nodes,
        int32_t num_accepted
    )> on_commit_tree;

    bool valid() const noexcept {
        return kind != DrafterKind::NONE
            && (static_cast<bool>(draft_block) || static_cast<bool>(draft_step) || static_cast<bool>(draft_tree));
    }

    bool supports_tree() const noexcept {
        return kind != DrafterKind::NONE && static_cast<bool>(draft_tree);
    }
};

// ----------------------------------------------------------------------------
// Measured GTX 1650 Verify Latency Table & Scheduler Configurations
// ----------------------------------------------------------------------------

struct VerifyLatencyTable {
    // Real measured GTX 1650 target verify latencies (milliseconds, signed int8x4 L1-MR + fused argmax + CUDA Graph)
    // Calibrated against GTX 1650 sm_75 measured timings (Issue #70)
    double t_m1  = 19.86;
    double t_m2  = 21.62;
    double t_m4  = 26.13;
    double t_m8  = 50.46;
    double t_m16 = 98.00;
    double deltanet_rollback_ms = 0.05; // Zero-replay VRAM ping-pong m=0 checkpointing (Issue #70)

    double get(int32_t m) const noexcept {
        switch (m) {
            case 1:  return t_m1;
            case 2:  return t_m2;
            case 4:  return t_m4;
            case 8:  return t_m8;
            case 16: return t_m16;
            default: {
                if (m <= 1) return t_m1;
                if (m <= 2) return t_m2;
                if (m <= 4) return t_m4;
                if (m <= 8) return t_m8;
                return t_m16;
            }
        }
    }

    // Estimates rollback latency: uses fast DeltaNet-only rollback (~0.6ms) when available,
    // otherwise falls back to greedy {8, 4, 2, 1} replay estimate.
    double rollback_estimate_ms(int32_t replay_tokens, double no_logits_factor = 0.88, bool has_fast_rollback = true) const noexcept {
        if (replay_tokens <= 0) return 0.0;
        if (has_fast_rollback) return deltanet_rollback_ms;
        static constexpr int32_t kChunks[4] = {8, 4, 2, 1};
        double total = 0.0;
        int32_t rem = replay_tokens;
        for (int32_t chunk : kChunks) {
            while (rem >= chunk) {
                total += get(chunk) * no_logits_factor;
                rem -= chunk;
            }
        }
        return total;
    }
};

struct DSparkConfig {
    VerifyLatencyTable verify_ms;

    // Calibrated sigmoid: p_i = 1 / (1 + exp(-sigmoid_a * (margin_i - sigmoid_b)))
    double sigmoid_a = 0.85;
    double sigmoid_b = 1.00;

    // Empirical acceptance rate EMA & blending with margin-derived probability
    double ema_alpha = 0.15;
    double ema_blend_weight = 0.30;
    double init_accept_rate = 0.45;

    // Early-stop AR drafting when cumulative survival probability drops below this threshold
    double early_stop_survival = 0.15;

    // Initial draft latency priors (updated online via EMA from real measurements)
    double default_ar_draft_ms_per_tok = 1.20;
    double default_block_draft_ms      = 3.50;

    // Discount factor for compute_logits=0 during rollback replay
    double rollback_no_logits_factor = 0.88;

    // Upper bound on dynamic verification width M in {1, 2, 4, 8, 16}
    int32_t max_m = 16;
};

struct DFlyConfig {
    double ema_alpha = 0.20;
    double switch_hysteresis = 1.05;          // Require >= 5% higher score to switch
    uint64_t explore_interval = 32;           // Probe inactive drafter every N rounds (0 = off)
    int32_t long_ctx_threshold = 4096;        // Context pos where parallel DFlash gets a bonus
    double long_ctx_dflash_bonus = 1.06;      // Multiplier for DFlash at long context
    double high_accept_dflash_threshold = 2.5; // Recent avg accepted drafts favoring DFlash
    double high_accept_dflash_bonus = 1.05;
    double low_conf_mtp_threshold = 0.55;     // Recent avg draft confidence favoring fast MTP
    double low_conf_mtp_bonus = 1.05;
    DrafterKind initial_drafter = DrafterKind::MTP;
};

struct SpecConfig {
    SpecMode mode = SpecMode::DSPARK;
    int32_t mtp_m = 2;        // Fixed M for SpecMode::MTP (valid: 2, 4, 8; M=2 minimizes AR draft overhead)
    int32_t eagle3_m = 4;     // Fixed M for SpecMode::EAGLE3 (valid: 2, 4, 8; fast 32K draft vocab supports M=4/8)
    int32_t dflash_m = 4;     // Fixed M for SpecMode::DFLASH (valid: 2, 4, 8, 16)
    int32_t max_ctx = 65536;  // Target context ceiling
    int32_t eos_token = -1;   // < 0 disables EOS stopping
    DSparkConfig dspark;
    DFlyConfig dfly;
};

// ----------------------------------------------------------------------------
// Telemetry & Statistics
// ----------------------------------------------------------------------------

struct SpecStats {
    uint64_t total_tokens          = 0;
    uint64_t verify_calls          = 0;
    uint64_t total_accepted_drafts = 0;
    uint64_t total_drafted_tokens  = 0;
    double   avg_accept_len        = 0.0; // Mean accepted draft tokens per verify call
    double   avg_emit_len          = 0.0; // Mean emitted tokens (n_acc + 1) per verify call
    uint64_t total_rollbacks       = 0;
    uint64_t total_rollback_tokens = 0;
    double   draft_ms              = 0.0;
    double   verify_ms             = 0.0;
    double   rollback_ms           = 0.0;
    double   total_ms              = 0.0;
    double   effective_tok_s       = 0.0;
    uint64_t m_counts[17]          = {};  // Histogram indexed by M in {1, 2, 4, 8, 16}
    uint64_t mode_switches         = 0;
    uint64_t early_stops           = 0;

    // Per-drafter accounting (especially informative in DFly / Suffix-assisted modes)
    uint64_t mtp_rounds            = 0;
    uint64_t dflash_rounds         = 0;
    uint64_t suffix_rounds         = 0;
    uint64_t mtp_tokens            = 0;
    uint64_t dflash_tokens         = 0;
    uint64_t suffix_tokens         = 0;

    void reset() noexcept {
        *this = SpecStats{};
    }

    void finalize() noexcept {
        if (verify_calls > 0) {
            avg_accept_len = static_cast<double>(total_accepted_drafts)
                           / static_cast<double>(verify_calls);
            avg_emit_len   = static_cast<double>(total_tokens)
                           / static_cast<double>(verify_calls);
        } else {
            avg_accept_len = 0.0;
            avg_emit_len   = 0.0;
        }
        const double denom_ms = (total_ms > 0.0) ? total_ms : (draft_ms + verify_ms + rollback_ms);
        if (denom_ms > 0.0) {
            effective_tok_s = (static_cast<double>(total_tokens) * 1000.0) / denom_ms;
        } else {
            effective_tok_s = 0.0;
        }
    }

    void print_summary(FILE* out = stdout, const char* label = nullptr) const {
        if (!out) return;
        SpecStats s = *this;
        s.finalize();

        const double accept_rate = (s.total_drafted_tokens > 0)
            ? (100.0 * static_cast<double>(s.total_accepted_drafts)
               / static_cast<double>(s.total_drafted_tokens))
            : 0.0;
        const double rollback_rate = (s.verify_calls > 0)
            ? (100.0 * static_cast<double>(s.total_rollbacks)
               / static_cast<double>(s.verify_calls))
            : 0.0;

        if (label && label[0] != '\0') {
            std::fprintf(out, "=== Magatama Speculative Decoding Summary [%s] ===\n", label);
        } else {
            std::fprintf(out, "=== Magatama Speculative Decoding Summary ===\n");
        }
        std::fprintf(out, "  Tokens emitted : %llu  (verify calls: %llu, avg emit: %.2f, avg accept: %.2f, accept rate: %.1f%%)\n",
                     static_cast<unsigned long long>(s.total_tokens),
                     static_cast<unsigned long long>(s.verify_calls),
                     s.avg_emit_len,
                     s.avg_accept_len,
                     accept_rate);
        std::fprintf(out, "  Rollbacks      : %llu  (%.1f%% of calls, replayed tokens: %llu, early stops: %llu)\n",
                     static_cast<unsigned long long>(s.total_rollbacks),
                     rollback_rate,
                     static_cast<unsigned long long>(s.total_rollback_tokens),
                     static_cast<unsigned long long>(s.early_stops));
        std::fprintf(out, "  Timing (ms)    : total=%.2f  draft=%.2f  verify=%.2f  rollback=%.2f  |  %.2f tok/s\n",
                     s.total_ms, s.draft_ms, s.verify_ms, s.rollback_ms, s.effective_tok_s);
        std::fprintf(out, "  M histogram    : M1=%llu  M2=%llu  M4=%llu  M8=%llu  M16=%llu\n",
                     static_cast<unsigned long long>(s.m_counts[1]),
                     static_cast<unsigned long long>(s.m_counts[2]),
                     static_cast<unsigned long long>(s.m_counts[4]),
                     static_cast<unsigned long long>(s.m_counts[8]),
                     static_cast<unsigned long long>(s.m_counts[16]));
        if (s.mtp_rounds > 0 || s.dflash_rounds > 0 || s.suffix_rounds > 0 || s.mode_switches > 0) {
            std::fprintf(out, "  Drafters       : MTP=%llu rounds (%llu tok)  DFlash=%llu rounds (%llu tok)  Suffix=%llu rounds (%llu tok)  switches=%llu\n",
                         static_cast<unsigned long long>(s.mtp_rounds),
                         static_cast<unsigned long long>(s.mtp_tokens),
                         static_cast<unsigned long long>(s.dflash_rounds),
                         static_cast<unsigned long long>(s.dflash_tokens),
                         static_cast<unsigned long long>(s.suffix_rounds),
                         static_cast<unsigned long long>(s.suffix_tokens),
                         static_cast<unsigned long long>(s.mode_switches));
        }
    }
};

struct StepReport {
    int32_t     emitted_tokens[16] = {};
    int32_t     n_emitted          = 0;
    int32_t     n_accepted         = 0;
    int32_t     verify_m           = 1;
    int32_t     next_token         = 0;
    int32_t     new_pos            = 0;
    int32_t     tap_row_idx        = 0;
    int32_t     tap_batch_m        = 1;
    bool        rolled_back        = false;
    bool        hit_eos            = false;
    DrafterKind drafter_used       = DrafterKind::NONE;
    double      draft_ms           = 0.0;
    double      verify_ms          = 0.0;
    double      rollback_ms        = 0.0;
};

// ----------------------------------------------------------------------------
// SpeculativeDecoding Scheduler
// ----------------------------------------------------------------------------

class SpeculativeScheduler {
public:
    using Clock = std::chrono::steady_clock;

    SpeculativeScheduler() = default;

    SpeculativeScheduler(
        TargetCallbacks target,
        SpecConfig config = SpecConfig{},
        DrafterCallbacks mtp_drafter = DrafterCallbacks{},
        DrafterCallbacks dflash_drafter = DrafterCallbacks{}
    )
        : target_(std::move(target))
        , cfg_(config)
        , mtp_(std::move(mtp_drafter))
        , dflash_(std::move(dflash_drafter))
    {
        init_online_state();
    }

    void set_target(TargetCallbacks target) { target_ = std::move(target); }
    void set_config(const SpecConfig& config) { cfg_ = config; init_online_state(); }
    void set_mode(SpecMode mode) noexcept { cfg_.mode = mode; }
    void set_mtp_drafter(DrafterCallbacks drafter) { mtp_ = std::move(drafter); }
    void set_dflash_drafter(DrafterCallbacks drafter) { dflash_ = std::move(drafter); }
    void set_suffix_drafter(DrafterCallbacks drafter) { suffix_ = std::move(drafter); }

    const SpecConfig& config() const noexcept { return cfg_; }
    const SpecStats& stats() const noexcept { return stats_; }

    SpecStats finalized_stats() const noexcept {
        SpecStats copy = stats_;
        copy.finalize();
        return copy;
    }

    int32_t current_token() const noexcept { return last_token_; }
    int32_t current_pos() const noexcept { return pos_; }
    int32_t current_tap_row() const noexcept { return tap_row_idx_; }
    int32_t current_tap_batch_m() const noexcept { return tap_batch_m_; }
    DrafterKind active_dfly_drafter() const noexcept { return dfly_active_; }

    bool is_unrecoverable() const noexcept { return unrecoverable_; }

    void reset_state(
        int32_t initial_last_token,
        int32_t initial_pos,
        int32_t initial_tap_row_idx = 0,
        int32_t initial_tap_batch_m = 1,
        bool reset_stats = true
    ) noexcept {
        last_token_    = initial_last_token;
        pos_           = initial_pos;
        tap_row_idx_   = initial_tap_row_idx;
        tap_batch_m_   = (initial_tap_batch_m > 0) ? initial_tap_batch_m : 1;
        unrecoverable_ = false;
        if (reset_stats) {
            stats_.reset();
            init_online_state();
        }
    }

    // ------------------------------------------------------------------------
    // Static Utilities (usable standalone for unit tests & offline tuning)
    // ------------------------------------------------------------------------

    static int32_t snap_valid_m(int32_t m, int32_t max_m = 16) noexcept {
        const int32_t cap = (std::min)(m, max_m);
        if (cap >= 16) return 16;
        if (cap >= 8)  return 8;
        if (cap >= 4)  return 4;
        if (cap >= 2)  return 2;
        return 1;
    }

    static double margin_to_prob(double margin, double a, double b) noexcept {
        const double x = a * (margin - b);
        double p = 0.5;
        if (x >= 20.0) {
            p = 0.999;
        } else if (x <= -20.0) {
            p = 0.01;
        } else {
            p = 1.0 / (1.0 + std::exp(-x));
        }
        return (std::max)(0.01, (std::min)(0.999, p));
    }

    // Selects optimal M in {1, 2, 4, 8, 16} maximizing:
    //   E[emit(M)] / (T_draft(M) + T_verify(M) + P_reject(M) * T_rollback(M))
    static int32_t choose_dspark_m(
        const double* probs,
        int32_t available_k,
        int32_t max_allowed_m,
        bool is_ar_drafter,
        double draft_ms_unit,
        const DSparkConfig& cfg,
        double* out_best_tps = nullptr
    ) noexcept {
        static constexpr int32_t kCandidates[5] = {1, 2, 4, 8, 16};

        int32_t best_m = 1;
        double best_tps = -1.0;

        for (int32_t m : kCandidates) {
            if (m > max_allowed_m) break;
            const int32_t k = m - 1;
            if (k > available_k) break;

            double expected_emit = 1.0;
            double expected_rollback_ms = 0.0;
            // Sunk draft cost: by the time choose_dspark_m selects M, drafting has already run.
            const double t_draft = (available_k > 0)
                ? (is_ar_drafter ? (static_cast<double>(available_k) * draft_ms_unit) : draft_ms_unit)
                : 0.0;
            const double t_verify = cfg.verify_ms.get(m);

            if (m > 1 && probs != nullptr) {
                double survival = 1.0;
                for (int32_t i = 0; i < k; ++i) {
                    const double p_i = (std::max)(0.01, (std::min)(0.999, probs[i]));
                    const double q_reject_at_i = survival * (1.0 - p_i);
                    expected_rollback_ms += q_reject_at_i
                        * cfg.verify_ms.rollback_estimate_ms(i + 1, cfg.rollback_no_logits_factor);
                    survival *= p_i;
                    expected_emit += survival;
                }
            }

            const double denom_ms = (std::max)(1e-6, t_draft + t_verify + expected_rollback_ms);
            const double tps = (expected_emit * 1000.0) / denom_ms;
            if (tps > best_tps) {
                best_tps = tps;
                best_m = m;
            }
        }

        if (out_best_tps) *out_best_tps = best_tps;
        return best_m;
    }

    // Replays accepted prefix tokens[0..count-1] at pos0..pos0+count-1 using
    // greedy {8, 4, 2, 1} decomposition of step_batch with compute_logits = 0.
    // On completion, target state is at pos0 + count, and row (last_chunk_m - 1)
    // of the final chunk holds the tapped hidden state for tokens[count - 1].
    static int32_t replay_prefix_greedy(
        const TargetCallbacks& target,
        const int32_t* tokens,
        int32_t count,
        int32_t pos0,
        int32_t* out_last_chunk_m,
        double* out_ms
    ) {
        if (count <= 0) {
            if (out_last_chunk_m) *out_last_chunk_m = 1;
            if (out_ms) *out_ms = 0.0;
            return 0;
        }
        if (!target.step_batch) return -1;

        static constexpr int32_t kChunks[4] = {8, 4, 2, 1};
        int32_t offset = 0;
        int32_t last_chunk = 1;
        double total_ms = 0.0;
        int32_t dummy_out[8] = {};

        while (offset < count) {
            const int32_t rem = count - offset;
            int32_t chunk = 1;
            for (int32_t c : kChunks) {
                if (rem >= c) {
                    chunk = c;
                    break;
                }
            }
            float chunk_ms = 0.0f;
            const auto t0 = Clock::now();
            const int32_t rc = target.step_batch(
                target.handle,
                tokens + offset,
                chunk,
                pos0 + offset,
                0, // compute_logits = 0
                dummy_out,
                &chunk_ms
            );
            const auto t1 = Clock::now();
            if (rc != 0) return rc;

            total_ms += (chunk_ms > 0.0f)
                ? static_cast<double>(chunk_ms)
                : elapsed_ms(t0, t1);
            offset += chunk;
            last_chunk = chunk;
        }

        if (out_last_chunk_m) *out_last_chunk_m = last_chunk;
        if (out_ms) *out_ms = total_ms;
        return 0;
    }

    // ------------------------------------------------------------------------
    // Core Execution: Single Lossless Round & Full Generation Loop
    // ------------------------------------------------------------------------

    int32_t step_round(int32_t max_tokens_this_round, StepReport* out_report) {
        if (unrecoverable_) return -99; // Issue #56: Refuse rounds after unrecoverable target state corruption
        if (!target_.valid() || max_tokens_this_round <= 0) return -1;

        const int32_t ctx_room = cfg_.max_ctx - pos_;
        if (ctx_room <= 0) return -2;

        const int32_t token_cap = (std::min)(max_tokens_this_round, ctx_room);
        const int32_t max_allowed_m = snap_valid_m(token_cap, 16);

        StepReport rep{};
        const auto round_t0 = Clock::now();

        // Pure baseline or cannot speculate
        if (cfg_.mode == SpecMode::BASELINE
            || !target_.supports_speculation()
            || max_allowed_m <= 1) {
            const int32_t rc = run_baseline_step(&rep);
            if (rc != 0) return rc;
            const double wall_ms = elapsed_ms(round_t0, Clock::now());
            record_round_stats(rep, wall_ms, 0, false);
            if (out_report) *out_report = rep;
            return 0;
        }

        // Model-Agnostic Tree Speculative Verification (EAGLE3_TREE, M=4 or M=8 DFS tree)
        if (cfg_.mode == SpecMode::EAGLE3_TREE) {
            const bool use_m8 = (cfg_.eagle3_m >= 8);
            const int32_t need_m = use_m8 ? 8 : 4;
            const int32_t max_emit = use_m8 ? 5 : 3;
            if (!target_.supports_tree() || !mtp_.supports_tree() || ctx_room < need_m || max_tokens_this_round < max_emit) {
                const int32_t rc = run_baseline_step(&rep);
                if (rc != 0) return rc;
                const double wall_ms = elapsed_ms(round_t0, Clock::now());
                record_round_stats(rep, wall_ms, 0, false);
                if (out_report) *out_report = rep;
                return 0;
            }

            SpecTree tree = use_m8 ? SpecTree::make_default_m8_template() : SpecTree::make_default_m4_template();
            float draft_ms_f = 0.0f;
            const auto d_t0 = Clock::now();
            const int32_t d_rc = mtp_.draft_tree(
                mtp_.user_data, last_token_, pos_, tap_row_idx_, &tree, &draft_ms_f
            );
            const auto d_t1 = Clock::now();
            if (d_rc != 0) return d_rc;
            rep.draft_ms = (draft_ms_f > 0.0f) ? static_cast<double>(draft_ms_f) : elapsed_ms(d_t0, d_t1);

            const int32_t snap_rc = target_.snapshot_state(target_.handle);
            if (snap_rc != 0) return snap_rc;

            int32_t target_out[SpecTree::MAX_NODES] = {};
            float verify_ms_f = 0.0f;
            const auto v_t0 = Clock::now();
            const int32_t v_rc = target_.step_tree(
                target_.handle,
                tree.tokens,
                tree.depth,
                tree.ancestor_mask,
                tree.branch_load_slot,
                tree.branch_save_slot,
                tree.num_branch_slots,
                tree.num_nodes,
                pos_,
                1,
                target_out,
                &verify_ms_f
            );
            const auto v_t1 = Clock::now();
            if (v_rc != 0) {
                if (target_.restore_state) target_.restore_state(target_.handle);
                return v_rc;
            }
            rep.verify_ms = (verify_ms_f > 0.0f) ? static_cast<double>(verify_ms_f) : elapsed_ms(v_t0, v_t1);
            rep.verify_m = tree.num_nodes;
            rep.drafter_used = mtp_.kind;

            const SpecTreeEvalResult ev = evaluate_spec_tree(tree, target_out);
            rep.n_emitted  = ev.num_accepted;
            rep.n_accepted = ev.num_accepted - 1;
            for (int32_t i = 0; i < ev.num_accepted; ++i) {
                rep.emitted_tokens[i] = ev.emitted_tokens[i];
            }

            if (cfg_.eos_token >= 0) {
                for (int32_t i = 0; i < rep.n_emitted; ++i) {
                    if (rep.emitted_tokens[i] == cfg_.eos_token) {
                        rep.n_emitted = i + 1;
                        rep.hit_eos = true;
                        break;
                    }
                }
            }

            // Commit winning path in target (KV compaction + recurrent state path replay)
            const auto rb_t0 = Clock::now();
            const int32_t c_rc = target_.commit_tree_path(
                target_.handle, pos_, ev.accepted_nodes, ev.num_accepted
            );
            const auto rb_t1 = Clock::now();
            if (c_rc != 0) {
                unrecoverable_ = true;
                return c_rc;
            }
            rep.rolled_back = true;
            rep.rollback_ms = elapsed_ms(rb_t0, rb_t1);

            if (mtp_.on_commit_tree) {
                mtp_.on_commit_tree(mtp_.user_data, ev.accepted_nodes, ev.num_accepted);
            }

            last_token_  = ev.emitted_tokens[ev.num_accepted - 1];
            pos_        += ev.num_accepted;
            tap_row_idx_ = ev.tap_row_idx;
            tap_batch_m_ = tree.num_nodes;

            const double wall_ms = elapsed_ms(round_t0, Clock::now());
            record_round_stats(rep, wall_ms, tree.num_nodes - 1, false);
            if (out_report) *out_report = rep;
            return 0;
        }

        // Select drafter & target verification width M
        DrafterCallbacks* active_drafter = nullptr;
        int32_t chosen_m = 1;
        DraftOutput draft{};
        double draft_probs[15] = {};
        bool used_dynamic_m = false;

        if (cfg_.mode == SpecMode::MTP) {
            if (mtp_.valid()) {
                active_drafter = &mtp_;
                const int32_t cap = (std::min)({8, max_allowed_m, mtp_.max_k + 1});
                chosen_m = snap_valid_m(cfg_.mtp_m, cap);
            }
        } else if (cfg_.mode == SpecMode::EAGLE3) {
            if (mtp_.valid()) {
                active_drafter = &mtp_;
                const int32_t cap = (std::min)({8, max_allowed_m, mtp_.max_k + 1});
                chosen_m = snap_valid_m(cfg_.eagle3_m, cap);
            }
        } else if (cfg_.mode == SpecMode::DFLASH) {
            if (dflash_.valid()) {
                active_drafter = &dflash_;
                const int32_t cap = (std::min)(max_allowed_m, dflash_.max_k + 1);
                chosen_m = snap_valid_m(cfg_.dflash_m, cap);
            }
        } else if (cfg_.mode == SpecMode::DSPARK) {
            used_dynamic_m = true;
            if (mtp_.valid()) {
                active_drafter = &mtp_;
            } else if (dflash_.valid()) {
                active_drafter = &dflash_;
            }
        } else if (cfg_.mode == SpecMode::DFLY) {
            used_dynamic_m = true;
            active_drafter = select_dfly_drafter();
        } else if (cfg_.mode == SpecMode::SUFFIX) {
            if (suffix_.valid()) {
                active_drafter = &suffix_;
                const int32_t cap = (std::min)({8, max_allowed_m, suffix_.max_k + 1});
                chosen_m = snap_valid_m(cap, cap);
            }
        }

        // Zero-VRAM Suffix/N-gram fast-path assist (model-agnostic, < 0.02 ms CPU):
        // When a strong suffix match (>= 3 continuation tokens) hits in MTP/DSPARK/DFLY,
        // skip the GPU drafter for this round and verify M=4 (or M=8) at near-zero draft cost.
        bool used_suffix_assist = false;
        if (cfg_.mode != SpecMode::SUFFIX && suffix_.valid() && max_allowed_m >= 4) {
            const int32_t probe_k = (std::min)({7, max_allowed_m - 1, suffix_.max_k});
            DraftOutput s_draft;
            double s_probs[16] = {};
            double s_ms = 0.0;
            if (probe_k >= 3 && run_drafter(suffix_, probe_k, false, &s_draft, s_probs, &s_ms) == 0 && s_draft.count >= 3) {
                active_drafter = &suffix_;
                draft = s_draft;
                for (int32_t i = 0; i < s_draft.count; ++i) draft_probs[i] = s_probs[i];
                rep.draft_ms = s_ms;
                chosen_m = snap_valid_m((s_draft.count >= 7 && max_allowed_m >= 8) ? 8 : 4, max_allowed_m);
                used_dynamic_m = false;
                used_suffix_assist = true;
            }
        }

        if (!active_drafter || !active_drafter->valid()) {
            const int32_t rc = run_baseline_step(&rep);
            if (rc != 0) return rc;
            const double wall_ms = elapsed_ms(round_t0, Clock::now());
            record_round_stats(rep, wall_ms, 0, false);
            if (out_report) *out_report = rep;
            return 0;
        }

        // Determine maximum draft tokens K to request from the drafter
        int32_t draft_max_m = chosen_m;
        if (!used_suffix_assist) {
            if (used_dynamic_m) {
                const int32_t dspark_cap = snap_valid_m(cfg_.dspark.max_m, max_allowed_m);
                // Issue #70: Adapt draft block size to empirical acceptance rate so DFlash doesn't burn
                // bs=16 (~25ms) when DSpark immediately prunes verify width down to M=2/4, and MTP
                // doesn't burn extra AR draft steps when acceptance is below 65%.
                int32_t adaptive_cap = dspark_cap;
                if (active_drafter->is_autoregressive) {
                    adaptive_cap = (ema_accept_rate_ >= 0.70) ? 4 : 2;
                } else {
                    if (ema_accept_rate_ >= 0.78) adaptive_cap = 16;
                    else if (ema_accept_rate_ >= 0.55) adaptive_cap = 8;
                    else adaptive_cap = 4;
                }
                const int32_t eff_cap = (std::min)({dspark_cap, adaptive_cap, active_drafter->max_k + 1});
                draft_max_m = snap_valid_m(eff_cap, 16);
            }
            const int32_t req_k = (std::max)(0, (std::min)(draft_max_m - 1, active_drafter->max_k));

        // Issue #135: Helper to keep all stateful drafters (especially DFlash KV) synchronized
        // across suffix-assist rounds, baseline fallbacks, and EOS-truncated commits.
        auto notify_commit = [&](int32_t c_acc, int32_t c_committed, int32_t c_next_tok,
                                 int32_t c_new_pos, int32_t c_tap_row, int32_t c_tap_m,
                                 const DrafterCallbacks* skip_drafter = nullptr) {
            const DrafterCallbacks* list[3] = { &mtp_, &dflash_, &suffix_ };
            for (const DrafterCallbacks* d : list) {
                if (!d || d == skip_drafter || !d->on_commit) continue;
                // Only notify non-active drafters if they are non-AR (e.g. DFlash context KV)
                // or if this is the active drafter itself.
                if (d == active_drafter || !d->is_autoregressive) {
                    d->on_commit(d->user_data, c_acc, c_committed, c_next_tok, c_new_pos, c_tap_row, c_tap_m);
                }
            }
        };

            if (req_k <= 0) {
                const int32_t rc = run_baseline_step(&rep);
                if (rc != 0) return rc;
                notify_commit(0, 1, last_token_, pos_, tap_row_idx_, tap_batch_m_);
                const double wall_ms = elapsed_ms(round_t0, Clock::now());
                record_round_stats(rep, wall_ms, 0, false);
                if (out_report) *out_report = rep;
                return 0;
            }

            // Draft tokens (with AR early-stopping in DSPARK/DFLY modes)
            const int32_t draft_rc = run_drafter(
                *active_drafter,
                req_k,
                used_dynamic_m,
                &draft,
                draft_probs,
                &rep.draft_ms
            );
            if (draft_rc != 0 || draft.count <= 0) {
                const int32_t rc = run_baseline_step(&rep);
                if (rc != 0) return rc;
                notify_commit(0, 1, last_token_, pos_, tap_row_idx_, tap_batch_m_);
                const double wall_ms = elapsed_ms(round_t0, Clock::now());
                record_round_stats(rep, wall_ms, 0, draft.early_stopped);
                if (out_report) *out_report = rep;
                return 0;
            }
        }

        // Finalize verification batch width M in {1, 2, 4, 8, 16}
        if (used_dynamic_m) {
            const double draft_unit_ms = active_drafter->is_autoregressive
                ? ema_ar_draft_ms_per_tok_
                : ema_block_draft_ms_;
            chosen_m = choose_dspark_m(
                draft_probs,
                draft.count,
                draft_max_m,
                active_drafter->is_autoregressive,
                draft_unit_ms,
                cfg_.dspark,
                nullptr
            );
        } else {
            // Fixed mode: snap down if drafter returned fewer than req_k tokens
            chosen_m = snap_valid_m((std::min)(chosen_m, draft.count + 1), max_allowed_m);
        }

        // If DSpark decided M == 1 is faster than verifying drafts, skip speculative batch!
        if (chosen_m <= 1) {
            const int32_t rc = run_baseline_step(&rep);
            if (rc != 0) return rc;
            rep.drafter_used = active_drafter->kind;
            if (active_drafter->on_commit) {
                active_drafter->on_commit(
                    active_drafter->user_data,
                    0,
                    rep.n_emitted,
                    last_token_,
                    pos_,
                    tap_row_idx_,
                    tap_batch_m_
                );
            }
            if (dflash_.on_commit && active_drafter != &dflash_) {
                dflash_.on_commit(dflash_.user_data, 0, 1, last_token_, pos_, tap_row_idx_, tap_batch_m_);
            }
            const double wall_ms = elapsed_ms(round_t0, Clock::now());
            record_round_stats(rep, wall_ms, 0, draft.early_stopped);
            update_online_models(*active_drafter, rep, 0, draft, draft_probs, wall_ms);
            if (out_report) *out_report = rep;
            return 0;
        }

        // ====================================================================
        // Exact Lossless Greedy Verification Loop
        // ====================================================================
        const int32_t M = chosen_m;
        const int32_t K = M - 1;

        // 1) Snapshot DeltaNet + conv state at pos_ before speculative verify
        const int32_t snap_rc = target_.snapshot_state(target_.handle);
        if (snap_rc != 0) return snap_rc;

        // 2) Build verify input: [last_token_, d[0], ..., d[K-1]] (length M)
        int32_t verify_in[16] = {};
        int32_t target_out[16] = {};
        verify_in[0] = last_token_;
        for (int32_t i = 0; i < K; ++i) {
            verify_in[i + 1] = draft.tokens[i];
        }

        // Helper (Issue #56): Best-effort restore target state on any post-snapshot failure;
        // latch unrecoverable_ if restore itself fails so subsequent rounds never run on corrupted state.
        auto fail_after_snapshot = [&](int32_t err_rc) -> int32_t {
            if (target_.restore_state) {
                if (target_.restore_state(target_.handle) != 0) {
                    unrecoverable_ = true;
                }
            } else {
                unrecoverable_ = true;
            }
            return err_rc;
        };

        // 3) Batched target forward pass with compute_logits = 1
        //    Issue #111: Prefer GPU-fused verify_batch when available (computes accept/EOS on GPU inside CUDA Graph)
        float batch_ms = 0.0f;
        int32_t n_acc = 0;
        int32_t n_emit = 1;
        const auto ver_t0 = Clock::now();
        if (target_.verify_batch) {
            int32_t gpu_n_emit = 0;
            int32_t gpu_hit_eos = 0;
            const int32_t ver_rc = target_.verify_batch(
                target_.handle,
                verify_in,
                M,
                pos_,
                cfg_.eos_token,
                &n_acc,
                &gpu_n_emit,
                &gpu_hit_eos,
                rep.emitted_tokens,
                &batch_ms
            );
            const auto ver_t1 = Clock::now();
            if (ver_rc != 0) return fail_after_snapshot(ver_rc);

            rep.verify_ms = (batch_ms > 0.0f)
                ? static_cast<double>(batch_ms)
                : elapsed_ms(ver_t0, ver_t1);
            rep.verify_m = M;
            rep.drafter_used = active_drafter->kind;

            n_emit = n_acc + 1;
            target_out[n_acc] = rep.emitted_tokens[n_acc];
            rep.n_accepted = n_acc;
            rep.n_emitted  = gpu_n_emit;
            rep.hit_eos    = (gpu_hit_eos != 0);
        } else {
            const int32_t ver_rc = target_.step_batch(
                target_.handle,
                verify_in,
                M,
                pos_,
                1, // compute_logits = 1
                target_out,
                &batch_ms
            );
            const auto ver_t1 = Clock::now();
            if (ver_rc != 0) return fail_after_snapshot(ver_rc);

            rep.verify_ms = (batch_ms > 0.0f)
                ? static_cast<double>(batch_ms)
                : elapsed_ms(ver_t0, ver_t1);
            rep.verify_m = M;
            rep.drafter_used = active_drafter->kind;

            // 4) Compare target_out[i] vs draft.tokens[i] for i = 0 .. K-1
            while (n_acc < K && target_out[n_acc] == draft.tokens[n_acc]) {
                ++n_acc;
            }

            // Emitted tokens: d[0..n_acc-1] + bonus/correction target_out[n_acc]
            n_emit = n_acc + 1;
            for (int32_t i = 0; i < n_acc; ++i) {
                rep.emitted_tokens[i] = draft.tokens[i];
            }
            rep.emitted_tokens[n_acc] = target_out[n_acc];
            rep.n_accepted = n_acc;
            rep.n_emitted  = n_emit;

            // EOS check within emitted tokens (computed before on_commit so n_emitted is final)
            if (cfg_.eos_token >= 0) {
                for (int32_t i = 0; i < rep.n_emitted; ++i) {
                    if (rep.emitted_tokens[i] == cfg_.eos_token) {
                        rep.n_emitted = i + 1;
                        rep.hit_eos = true;
                        break;
                    }
                }
            }
        }

        // 5) Exact state commit or rollback + greedy {8, 4, 2, 1} replay
        bool committed_notified = false;
        if (n_acc == K) {
            // Full acceptance: target state is ALREADY at pos_ + M (exact!).
            // No rollback needed; final row K holds the committed hidden state.
            rep.rolled_back = false;
            rep.rollback_ms = 0.0;
            last_token_     = target_out[K];
            pos_           += M;
            tap_row_idx_    = (std::min)(K, M - 1);
            tap_batch_m_    = M;
        } else {
            // Partial rejection: restore state to pos_, then replay accepted prefix
            // [last_token_, d[0], ..., d[n_acc-1]] (length n_emit = n_acc + 1).
            rep.rolled_back = true;
            const auto rb_t0 = Clock::now();
            if (target_.rollback_deltanet) {
                // Fast 0.6 ms (or 0 ms ping-pong) bit-exact DeltaNet-only rollback!
                // Full-Attn KV cache ALREADY holds exact K,V for pos_..pos_+n_emit-1,
                // and d_tap_buf ALREADY holds exact hidden states for rows 0..n_emit-1!
                const int32_t rb_rc = target_.rollback_deltanet(target_.handle, n_emit);
                const auto rb_t1 = Clock::now();
                if (rb_rc != 0) return fail_after_snapshot(rb_rc);
                rep.rollback_ms = elapsed_ms(rb_t0, rb_t1);
                last_token_     = target_out[n_acc];
                pos_           += n_emit;
                tap_row_idx_    = n_acc;
                tap_batch_m_    = M;
            } else {
                // Issue #34: Capture DFlash accepted hidden states from d_tap_buf[0..n_emit-1]
                // BEFORE fallback replay_prefix_greedy overwrites d_tap_buf with a smaller chunk!
                if (active_drafter->kind == DrafterKind::DFLASH && active_drafter->on_commit) {
                    active_drafter->on_commit(
                        active_drafter->user_data,
                        n_acc,
                        rep.n_emitted,
                        target_out[n_acc],
                        pos_ + n_emit,
                        n_acc,
                        M
                    );
                    committed_notified = true;
                }
                const int32_t rst_rc = target_.restore_state(target_.handle);
                if (rst_rc != 0) {
                    unrecoverable_ = true;
                    return rst_rc;
                }

                int32_t last_chunk_m = 1;
                double replay_ms = 0.0;
                const int32_t rep_rc = replay_prefix_greedy(
                    target_,
                    verify_in,
                    n_emit,
                    pos_,
                    &last_chunk_m,
                    &replay_ms
                );
                const auto rb_t1 = Clock::now();
                if (rep_rc != 0) return fail_after_snapshot(rep_rc);

                const double rb_wall_ms = elapsed_ms(rb_t0, rb_t1);
                rep.rollback_ms = (replay_ms > 0.0) ? (std::max)(replay_ms, rb_wall_ms) : rb_wall_ms;
                last_token_     = target_out[n_acc];
                pos_           += n_emit;
                tap_row_idx_    = last_chunk_m - 1;
                tap_batch_m_    = last_chunk_m;
            }
        }

        rep.next_token  = last_token_;
        rep.new_pos     = pos_;
        rep.tap_row_idx = tap_row_idx_;
        rep.tap_batch_m = tap_batch_m_;

        // Notify active drafter and non-AR stateful drafters (e.g. DFlash KV during suffix-assist)
        // of committed state & tap row using actual committed count `n_emit` (Issue #135).
        if (!committed_notified && active_drafter->on_commit) {
            active_drafter->on_commit(
                active_drafter->user_data,
                n_acc,
                n_emit,
                last_token_,
                pos_,
                tap_row_idx_,
                tap_batch_m_
            );
        }
        if (!committed_notified && dflash_.on_commit && active_drafter != &dflash_) {
            dflash_.on_commit(
                dflash_.user_data,
                n_acc,
                n_emit,
                last_token_,
                pos_,
                tap_row_idx_,
                tap_batch_m_
            );
        }

        const double wall_ms = elapsed_ms(round_t0, Clock::now());
        // Issue #76: record actual drafted token count (draft.count) rather than fixed K
        record_round_stats(rep, wall_ms, draft.count, draft.early_stopped);
        update_online_models(*active_drafter, rep, K, draft, draft_probs, wall_ms);

        if (out_report) *out_report = rep;
        return 0;
    }

    // Full lossless generation loop starting from (initial_last_token, initial_pos).
    // Appends emitted tokens into out_tokens (if non-null) and invokes on_token(tok)
    // (returning false from on_token stops generation early).
    int32_t generate(
        int32_t initial_last_token,
        int32_t initial_pos,
        int32_t max_new_tokens,
        std::vector<int32_t>* out_tokens,
        int32_t initial_tap_row_idx = 0,
        int32_t initial_tap_batch_m = 1,
        const std::function<bool(int32_t)>& on_token = nullptr
    ) {
        if (max_new_tokens < 0) return -1;
        reset_state(initial_last_token, initial_pos, initial_tap_row_idx, initial_tap_batch_m, true);

        if (out_tokens) {
            out_tokens->clear();
            out_tokens->reserve(static_cast<size_t>(max_new_tokens));
        }

        int32_t generated = 0;
        while (generated < max_new_tokens) {
            StepReport rep{};
            const int32_t rc = step_round(max_new_tokens - generated, &rep);
            if (rc != 0) {
                stats_.finalize();
                return rc;
            }

            bool stop = rep.hit_eos;
            for (int32_t i = 0; i < rep.n_emitted && generated < max_new_tokens; ++i) {
                const int32_t tok = rep.emitted_tokens[i];
                if (out_tokens) out_tokens->push_back(tok);
                ++generated;
                if (on_token && !on_token(tok)) {
                    stop = true;
                    break;
                }
            }
            if (stop) break;
        }

        stats_.finalize();
        return 0;
    }

private:
    struct DrafterTracker {
        double   tps_ema    = 0.0;
        double   accept_ema = 1.0;
        double   conf_ema   = 0.70;
        uint64_t rounds     = 0;
    };

    static double elapsed_ms(Clock::time_point t0, Clock::time_point t1) noexcept {
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    void init_online_state() noexcept {
        ema_accept_rate_         = cfg_.dspark.init_accept_rate;
        ema_ar_draft_ms_per_tok_ = cfg_.dspark.default_ar_draft_ms_per_tok;
        ema_block_draft_ms_      = cfg_.dspark.default_block_draft_ms;
        mtp_tracker_             = DrafterTracker{};
        dflash_tracker_          = DrafterTracker{};
        dfly_rounds_             = 0;
        dfly_active_             = cfg_.dfly.initial_drafter;
        last_drafter_used_       = DrafterKind::NONE;

        if (dfly_active_ == DrafterKind::MTP && !mtp_.valid() && dflash_.valid()) {
            dfly_active_ = DrafterKind::DFLASH;
        } else if (dfly_active_ == DrafterKind::DFLASH && !dflash_.valid() && mtp_.valid()) {
            dfly_active_ = DrafterKind::MTP;
        }
    }

    int32_t run_baseline_step(StepReport* rep) {
        int32_t next_tok = 0;
        float step_ms = 0.0f;
        const auto t0 = Clock::now();
        int32_t rc = 0;
        if (target_.step) {
            rc = target_.step(target_.handle, last_token_, pos_, 1, &next_tok, &step_ms);
        } else {
            rc = target_.step_batch(target_.handle, &last_token_, 1, pos_, 1, &next_tok, &step_ms);
        }
        const auto t1 = Clock::now();
        if (rc != 0) return rc;

        rep->verify_ms         = (step_ms > 0.0f) ? static_cast<double>(step_ms) : elapsed_ms(t0, t1);
        rep->verify_m          = 1;
        rep->n_accepted        = 0;
        rep->n_emitted         = 1;
        rep->emitted_tokens[0] = next_tok;
        rep->rolled_back       = false;
        rep->rollback_ms       = 0.0;
        rep->hit_eos           = (cfg_.eos_token >= 0 && next_tok == cfg_.eos_token);

        last_token_  = next_tok;
        pos_        += 1;
        tap_row_idx_ = 0;
        tap_batch_m_ = 1;

        rep->next_token  = last_token_;
        rep->new_pos     = pos_;
        rep->tap_row_idx = tap_row_idx_;
        rep->tap_batch_m = tap_batch_m_;
        return 0;
    }

    double compute_blended_prob(double margin, bool has_margin) const noexcept {
        if (!has_margin) {
            return (std::max)(0.01, (std::min)(0.999, ema_accept_rate_));
        }
        const double p_raw = margin_to_prob(margin, cfg_.dspark.sigmoid_a, cfg_.dspark.sigmoid_b);
        const double w = (std::max)(0.0, (std::min)(1.0, cfg_.dspark.ema_blend_weight));
        const double p = (1.0 - w) * p_raw + w * ema_accept_rate_;
        return (std::max)(0.01, (std::min)(0.999, p));
    }

    int32_t run_drafter(
        const DrafterCallbacks& drafter,
        int32_t req_k,
        bool enable_early_stop,
        DraftOutput* out,
        double* out_probs,
        double* out_draft_ms
    ) {
        *out = DraftOutput{};
        const auto t0 = Clock::now();

        if (drafter.draft_step && (drafter.is_autoregressive || !drafter.draft_block)) {
            // Step-by-step AR drafting with cumulative survival early-stopping
            int32_t prev_tok = last_token_;
            double survival = 1.0;
            bool any_margins = false;

            for (int32_t step = 0; step < req_k; ++step) {
                int32_t d_tok = 0;
                float d_margin = 0.0f;
                bool has_m = false;
                const int32_t rc = drafter.draft_step(
                    drafter.user_data,
                    step,
                    prev_tok,
                    pos_ + step,
                    tap_row_idx_,
                    tap_batch_m_,
                    &d_tok,
                    &d_margin,
                    &has_m
                );
                if (rc != 0) {
                    if (step == 0) return rc;
                    break;
                }
                out->tokens[step]  = d_tok;
                out->margins[step] = has_m ? d_margin : 0.0f;
                if (has_m) any_margins = true;

                const double p_i = compute_blended_prob(static_cast<double>(d_margin), has_m);
                out_probs[step] = p_i;
                out->count = step + 1;
                prev_tok = d_tok;

                survival *= p_i;
                if (enable_early_stop
                    && cfg_.dspark.early_stop_survival > 0.0
                    && survival < cfg_.dspark.early_stop_survival) {
                    out->early_stopped = true;
                    break;
                }
            }
            out->has_margins = any_margins;
            *out_draft_ms = elapsed_ms(t0, Clock::now());
            return 0;
        }

        // Parallel block (DFlash) or monolithic block (MTP) drafting
        DraftRequest req{};
        req.last_token          = last_token_;
        req.pos                 = pos_;
        req.max_draft_tokens    = req_k;
        req.tap_row_idx         = tap_row_idx_;
        req.tap_batch_m         = tap_batch_m_;
        req.early_stop_survival = enable_early_stop
            ? static_cast<float>(cfg_.dspark.early_stop_survival)
            : 0.0f;

        const int32_t rc = drafter.draft_block(drafter.user_data, req, out);
        const auto t1 = Clock::now();
        if (rc != 0) return rc;

        out->count = (std::max)(0, (std::min)(out->count, (std::min)(req_k, static_cast<int32_t>(15))));
        for (int32_t i = 0; i < out->count; ++i) {
            out_probs[i] = compute_blended_prob(static_cast<double>(out->margins[i]), out->has_margins);
        }
        *out_draft_ms = (out->draft_ms > 0.0f)
            ? static_cast<double>(out->draft_ms)
            : elapsed_ms(t0, t1);
        return 0;
    }

    DrafterCallbacks* select_dfly_drafter() noexcept {
        const bool has_mtp    = mtp_.valid();
        const bool has_dflash = dflash_.valid();

        if (!has_mtp && !has_dflash) return nullptr;
        if (has_mtp && !has_dflash) {
            dfly_active_ = DrafterKind::MTP;
            return &mtp_;
        }
        if (!has_mtp && has_dflash) {
            dfly_active_ = DrafterKind::DFLASH;
            return &dflash_;
        }

        ++dfly_rounds_;

        // Warm-up: give both drafters 2 rounds (round 0 absorbs graph capture/cold-start,
        // round 1 seeds steady-state tps_ema cleanly before comparing)
        if (mtp_tracker_.rounds < 2) {
            dfly_active_ = DrafterKind::MTP;
            return &mtp_;
        }
        if (dflash_tracker_.rounds < 2) {
            dfly_active_ = DrafterKind::DFLASH;
            return &dflash_;
        }

        // Periodic exploration probe to catch regime changes (code <-> prose),
        // without mutating dfly_active_ and skipped if the inactive drafter is >20% slower.
        if (cfg_.dfly.explore_interval > 0
            && (dfly_rounds_ % cfg_.dfly.explore_interval) == 0) {
            const double active_tps   = (dfly_active_ == DrafterKind::MTP) ? mtp_tracker_.tps_ema    : dflash_tracker_.tps_ema;
            const double inactive_tps = (dfly_active_ == DrafterKind::MTP) ? dflash_tracker_.tps_ema : mtp_tracker_.tps_ema;
            if (inactive_tps >= active_tps * 0.80) {
                return (dfly_active_ == DrafterKind::MTP) ? &dflash_ : &mtp_;
            }
        }

        // Compute context-, acceptance-, and confidence-adjusted effective tok/s scores
        double mtp_score    = mtp_tracker_.tps_ema;
        double dflash_score = dflash_tracker_.tps_ema;

        if (pos_ >= cfg_.dfly.long_ctx_threshold) {
            dflash_score *= cfg_.dfly.long_ctx_dflash_bonus;
        }
        if (dflash_tracker_.accept_ema >= cfg_.dfly.high_accept_dflash_threshold) {
            dflash_score *= cfg_.dfly.high_accept_dflash_bonus;
        }
        if (mtp_tracker_.conf_ema < cfg_.dfly.low_conf_mtp_threshold
            && dflash_tracker_.conf_ema < cfg_.dfly.low_conf_mtp_threshold) {
            mtp_score *= cfg_.dfly.low_conf_mtp_bonus;
        }

        const double hyst = (std::max)(1.0, cfg_.dfly.switch_hysteresis);
        if (dfly_active_ == DrafterKind::MTP) {
            if (dflash_score > mtp_score * hyst) {
                dfly_active_ = DrafterKind::DFLASH;
            }
        } else {
            if (mtp_score > dflash_score * hyst) {
                dfly_active_ = DrafterKind::MTP;
            }
        }

        return (dfly_active_ == DrafterKind::MTP) ? &mtp_ : &dflash_;
    }

    void record_round_stats(
        const StepReport& rep,
        double round_wall_ms,
        int32_t drafted_k,
        bool early_stopped
    ) noexcept {
        stats_.total_tokens          += static_cast<uint64_t>(rep.n_emitted);
        stats_.verify_calls          += 1;
        stats_.total_accepted_drafts += static_cast<uint64_t>(rep.n_accepted);
        stats_.total_drafted_tokens  += static_cast<uint64_t>(drafted_k);
        stats_.draft_ms              += rep.draft_ms;
        stats_.verify_ms             += rep.verify_ms;
        stats_.rollback_ms           += rep.rollback_ms;

        const double sum_parts = rep.draft_ms + rep.verify_ms + rep.rollback_ms;
        stats_.total_ms += (std::max)(round_wall_ms, sum_parts);

        if (rep.rolled_back) {
            stats_.total_rollbacks += 1;
            stats_.total_rollback_tokens += static_cast<uint64_t>(rep.n_accepted + 1);
        }
        if (early_stopped) {
            stats_.early_stops += 1;
        }
        if (rep.verify_m >= 1 && rep.verify_m <= 16) {
            stats_.m_counts[rep.verify_m] += 1;
        }

        if (rep.drafter_used == DrafterKind::MTP) {
            stats_.mtp_rounds += 1;
            stats_.mtp_tokens += static_cast<uint64_t>(rep.n_emitted);
        } else if (rep.drafter_used == DrafterKind::DFLASH) {
            stats_.dflash_rounds += 1;
            stats_.dflash_tokens += static_cast<uint64_t>(rep.n_emitted);
        } else if (rep.drafter_used == DrafterKind::SUFFIX) {
            stats_.suffix_rounds += 1;
            stats_.suffix_tokens += static_cast<uint64_t>(rep.n_emitted);
        }

        if (rep.drafter_used != DrafterKind::NONE
            && last_drafter_used_ != DrafterKind::NONE
            && rep.drafter_used != last_drafter_used_) {
            stats_.mode_switches += 1;
        }
        if (rep.drafter_used != DrafterKind::NONE) {
            last_drafter_used_ = rep.drafter_used;
        }

        stats_.finalize();
    }

    void update_online_models(
        const DrafterCallbacks& drafter,
        const StepReport& rep,
        int32_t verified_k,
        const DraftOutput& draft,
        const double* draft_probs,
        double round_wall_ms
    ) noexcept {
        // 1) Update DSpark empirical acceptance rate EMA
        if (verified_k > 0 && draft.count > 0) {
            const double alpha = (std::max)(0.01, (std::min)(1.0, cfg_.dspark.ema_alpha));
            const double obs_rate = static_cast<double>(rep.n_accepted)
                                  / static_cast<double>(verified_k);
            ema_accept_rate_ = (1.0 - alpha) * ema_accept_rate_ + alpha * obs_rate;
            ema_accept_rate_ = (std::max)(0.05, (std::min)(0.98, ema_accept_rate_));
        }

        // 2) Update draft latency EMAs
        if (rep.draft_ms > 0.0 && draft.count > 0) {
            const double alpha = (std::max)(0.01, (std::min)(1.0, cfg_.dspark.ema_alpha));
            if (drafter.is_autoregressive) {
                const double per_tok = rep.draft_ms / static_cast<double>(draft.count);
                ema_ar_draft_ms_per_tok_ = (1.0 - alpha) * ema_ar_draft_ms_per_tok_ + alpha * per_tok;
            } else {
                ema_block_draft_ms_ = (1.0 - alpha) * ema_block_draft_ms_ + alpha * rep.draft_ms;
            }
        }

        // 3) Update DFly per-drafter rolling tok/s, acceptance, and confidence EMAs
        DrafterTracker* tracker = nullptr;
        if (drafter.kind == DrafterKind::MTP) {
            tracker = &mtp_tracker_;
        } else if (drafter.kind == DrafterKind::DFLASH) {
            tracker = &dflash_tracker_;
        }
        if (tracker) {
            const double denom = (std::max)(1e-3, (std::max)(round_wall_ms, rep.draft_ms + rep.verify_ms + rep.rollback_ms));
            const double round_tps = (static_cast<double>(rep.n_emitted) * 1000.0) / denom;
            double mean_prob = ema_accept_rate_;
            if (draft.count > 0) {
                double sum_p = 0.0;
                for (int32_t i = 0; i < draft.count; ++i) sum_p += draft_probs[i];
                mean_prob = sum_p / static_cast<double>(draft.count);
            }

            const double a = (std::max)(0.01, (std::min)(1.0, cfg_.dfly.ema_alpha));
            if (tracker->rounds <= 1) {
                tracker->tps_ema    = round_tps;
                tracker->accept_ema = static_cast<double>(rep.n_accepted);
                tracker->conf_ema   = mean_prob;
            } else {
                tracker->tps_ema    = (1.0 - a) * tracker->tps_ema    + a * round_tps;
                tracker->accept_ema = (1.0 - a) * tracker->accept_ema + a * static_cast<double>(rep.n_accepted);
                tracker->conf_ema   = (1.0 - a) * tracker->conf_ema   + a * mean_prob;
            }
            tracker->rounds += 1;
        }
    }

    TargetCallbacks  target_;
    SpecConfig       cfg_;
    DrafterCallbacks mtp_;
    DrafterCallbacks dflash_;
    DrafterCallbacks suffix_;
    SpecStats        stats_;

    // Current exact target state
    int32_t last_token_    = 0;
    int32_t pos_           = 0;
    int32_t tap_row_idx_   = 0;
    int32_t tap_batch_m_   = 1;
    bool    unrecoverable_ = false;

    // Online DSpark & DFly estimators
    double         ema_accept_rate_         = 0.45;
    double         ema_ar_draft_ms_per_tok_ = 1.20;
    double         ema_block_draft_ms_      = 3.50;
    DrafterTracker mtp_tracker_;
    DrafterTracker dflash_tracker_;
    uint64_t       dfly_rounds_             = 0;
    DrafterKind    dfly_active_             = DrafterKind::MTP;
    DrafterKind    last_drafter_used_       = DrafterKind::NONE;
};

} // namespace magatama
