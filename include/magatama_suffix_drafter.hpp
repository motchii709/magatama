#pragma once
// ============================================================================
// Magatama Zero-VRAM Suffix / N-gram Drafter (Model-Agnostic, O(1) indexed)
// Uses a lightweight 2-gram hash chain over token history to find the longest
// matching suffix (preferring most recent on tie) without an O(N) linear scan.
// ============================================================================

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace magatama {

class SuffixDrafter {
public:
    SuffixDrafter() { head_.fill(-1); }

    void clear() {
        history_.clear();
        prev_occ_.clear();
        head_.fill(-1);
    }

    void seed(const int32_t* tokens, size_t count) {
        clear();
        if (tokens && count > 0) {
            history_.reserve(count);
            prev_occ_.reserve(count);
            for (size_t i = 0; i < count; ++i) append(tokens[i]);
        }
    }

    void append(int32_t token_id) {
        const size_t idx = history_.size();
        history_.push_back(token_id);
        int32_t prev = -1;
        if (idx >= 1) {
            const size_t h = hash2(history_[idx - 1], token_id);
            prev = head_[h];
            head_[h] = static_cast<int32_t>(idx);
        }
        prev_occ_.push_back(prev);
    }

    void append_batch(const int32_t* tokens, size_t count) {
        if (tokens && count > 0) {
            history_.reserve(history_.size() + count);
            prev_occ_.reserve(prev_occ_.size() + count);
            for (size_t i = 0; i < count; ++i) append(tokens[i]);
        }
    }

    size_t size() const noexcept { return history_.size(); }

    // Finds the longest suffix match (length >= min_match_len, preferring most recent on tie)
    // within the last `max_window` tokens and writes up to `max_k` continuation tokens.
    // Returns number of proposed tokens (0 if no qualifying match found).
    int32_t propose(
        int32_t max_k,
        int32_t min_match_len,
        int32_t* out_tokens,
        int32_t* out_match_len = nullptr,
        size_t max_window = 4096
    ) const noexcept {
        if (out_match_len) *out_match_len = 0;
        if (!out_tokens || max_k <= 0 || min_match_len < 2) return 0;

        const size_t n = history_.size();
        if (n < static_cast<size_t>(min_match_len) + 1) return 0;

        const int32_t last0 = history_[n - 1];
        const int32_t last1 = history_[n - 2];
        const size_t min_pos = (n > max_window) ? (n - max_window) : 0;
        const size_t start_i = (min_pos + static_cast<size_t>(min_match_len) - 1);
        if (start_i >= n - 1) return 0;

        size_t best_pos = 0;
        int32_t best_len = 0;
        constexpr int32_t kMaxMatchCap = 16;
        constexpr int32_t kMaxChainWalk = 128;

        // Walk 2-gram hash chain newest -> oldest (strictly decreasing indices)
        int32_t cur = prev_occ_[n - 1];
        for (int32_t steps = 0; cur >= static_cast<int32_t>(start_i) && steps < kMaxChainWalk; ++steps) {
            const size_t i = static_cast<size_t>(cur);
            if (history_[i] == last0 && history_[i - 1] == last1) {
                int32_t mlen = 2;
                const int32_t max_possible = static_cast<int32_t>((std::min)(
                    static_cast<size_t>(kMaxMatchCap),
                    i + 1
                ));
                while (mlen < max_possible &&
                       history_[i - static_cast<size_t>(mlen)] == history_[n - 1 - static_cast<size_t>(mlen)]) {
                    ++mlen;
                }
                if (mlen >= min_match_len && mlen > best_len) {
                    best_len = mlen;
                    best_pos = i;
                    if (best_len >= kMaxMatchCap) break;
                }
            }
            cur = prev_occ_[i];
        }

        if (best_len < min_match_len) return 0;

        const size_t avail = (n - 1) - best_pos;
        const int32_t cnt = static_cast<int32_t>((std::min)(static_cast<size_t>(max_k), avail));
        for (int32_t k = 0; k < cnt; ++k) {
            out_tokens[k] = history_[best_pos + 1 + static_cast<size_t>(k)];
        }
        if (out_match_len) *out_match_len = best_len;
        return cnt;
    }

private:
    static constexpr size_t kTableBits = 12;
    static constexpr size_t kTableSize = 1u << kTableBits;
    static constexpr size_t kTableMask = kTableSize - 1u;

    static inline size_t hash2(int32_t a, int32_t b) noexcept {
        uint64_t x = (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
                     static_cast<uint64_t>(static_cast<uint32_t>(b));
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return static_cast<size_t>(x) & kTableMask;
    }

    std::vector<int32_t> history_;
    std::vector<int32_t> prev_occ_;
    std::array<int32_t, kTableSize> head_;
};

} // namespace magatama
