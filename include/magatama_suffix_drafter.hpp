#pragma once
// ============================================================================
// Magatama Zero-VRAM Suffix / N-gram Drafter (Model-Agnostic, < 0.02 ms CPU)
// Searches recent prompt + generated token history for the longest matching
// suffix and proposes continuation tokens for lossless M=4/M=8 verification.
// ============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace magatama {

class SuffixDrafter {
public:
    void clear() { history_.clear(); }

    void seed(const int32_t* tokens, size_t count) {
        history_.clear();
        if (tokens && count > 0) {
            history_.assign(tokens, tokens + count);
        }
    }

    void append(int32_t token_id) {
        history_.push_back(token_id);
    }

    void append_batch(const int32_t* tokens, size_t count) {
        if (tokens && count > 0) {
            history_.insert(history_.end(), tokens, tokens + count);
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

        // Scan newest -> oldest so ties automatically prefer the most recent occurrence
        for (size_t i = n - 2; ; --i) {
            if (history_[i] == last0 && history_[i - 1] == last1) {
                int32_t mlen = 2;
                const int32_t max_possible = static_cast<int32_t>((std::min)(
                    static_cast<size_t>(kMaxMatchCap),
                    (std::min)(i + 1, n - 1 - i + i)
                ));
                while (mlen < max_possible &&
                       i >= static_cast<size_t>(mlen) &&
                       history_[i - static_cast<size_t>(mlen)] == history_[n - 1 - static_cast<size_t>(mlen)]) {
                    ++mlen;
                }
                if (mlen >= min_match_len && mlen > best_len) {
                    best_len = mlen;
                    best_pos = i;
                    if (best_len >= kMaxMatchCap) break;
                }
            }
            if (i <= start_i) break;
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
    std::vector<int32_t> history_;
};

} // namespace magatama
