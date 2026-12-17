#pragma once
// include/mgtm_prefix_cache.hpp - Header-only C++17 Multi-Slot Host-RAM LRU Prefix Cache
// Stores exact target (KV + DeltaNet/conv) and optional DFlash KV prefix checkpoints for --serve.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace magatama {

struct PrefixSlot {
    std::vector<int32_t> tokens;
    std::vector<uint8_t> target_state;
    std::vector<uint8_t> dflash_kv;
    uint64_t last_used = 0;

    size_t byte_size() const {
        return tokens.size() * sizeof(int32_t) + target_state.size() + dflash_kv.size();
    }
};

class PrefixCache {
public:
    explicit PrefixCache(size_t max_slots = 8, size_t max_bytes = 1024ULL * 1024 * 1024)
        : max_slots_(max_slots), max_bytes_(max_bytes) {}

    bool enabled() const { return max_slots_ > 0 && max_bytes_ > 0; }
    size_t size() const { return slots_.size(); }
    size_t used_bytes() const { return used_bytes_; }
    size_t max_slots() const { return max_slots_; }
    size_t max_bytes() const { return max_bytes_; }

    void clear() {
        slots_.clear();
        used_bytes_ = 0;
    }

    const PrefixSlot* find_best_strict_prefix(const std::vector<int32_t>& ids) {
        if (!enabled() || ids.empty()) return nullptr;
        PrefixSlot* best = nullptr;
        size_t best_len = 0;
        for (auto& slot : slots_) {
            const size_t slen = slot.tokens.size();
            if (slen == 0 || slen >= ids.size() || slen <= best_len) continue;
            if (std::equal(slot.tokens.begin(), slot.tokens.end(), ids.begin())) {
                best = &slot;
                best_len = slen;
            }
        }
        if (best) {
            best->last_used = ++clock_;
        }
        return best;
    }

    bool has_exact(const std::vector<int32_t>& tokens) const {
        if (!enabled() || tokens.empty()) return false;
        for (const auto& slot : slots_) {
            if (slot.tokens == tokens) return true;
        }
        return false;
    }

    bool put(std::vector<int32_t> tokens,
             std::vector<uint8_t> target_state,
             std::vector<uint8_t> dflash_kv = {}) {
        if (!enabled() || tokens.empty()) return false;
        const size_t entry_bytes =
            tokens.size() * sizeof(int32_t) + target_state.size() + dflash_kv.size();
        if (entry_bytes > max_bytes_) return false;

        // If an exact token prefix already exists, update it in place.
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].tokens == tokens) {
                used_bytes_ -= slots_[i].byte_size();
                slots_[i].target_state = std::move(target_state);
                slots_[i].dflash_kv = std::move(dflash_kv);
                slots_[i].last_used = ++clock_;
                used_bytes_ += slots_[i].byte_size();
                evict_until_within_budget(i);
                return true;
            }
        }

        // Evict LRU slots until slot count and byte cap allow inserting the new entry.
        while (!slots_.empty() &&
               (slots_.size() >= max_slots_ || used_bytes_ + entry_bytes > max_bytes_)) {
            evict_one_lru(static_cast<size_t>(-1));
        }

        if (slots_.size() >= max_slots_ || used_bytes_ + entry_bytes > max_bytes_) {
            return false;
        }

        PrefixSlot slot;
        slot.tokens = std::move(tokens);
        slot.target_state = std::move(target_state);
        slot.dflash_kv = std::move(dflash_kv);
        slot.last_used = ++clock_;
        used_bytes_ += entry_bytes;
        slots_.push_back(std::move(slot));
        return true;
    }

private:
    void evict_until_within_budget(size_t protected_idx) {
        while (slots_.size() > 1 &&
               (slots_.size() > max_slots_ || used_bytes_ > max_bytes_)) {
            size_t victim = evict_one_lru(protected_idx);
            if (victim == static_cast<size_t>(-1)) break;
            if (protected_idx != static_cast<size_t>(-1) && victim < protected_idx) {
                --protected_idx;
            }
        }
    }

    size_t evict_one_lru(size_t skip_idx) {
        size_t victim = static_cast<size_t>(-1);
        uint64_t oldest = UINT64_MAX;
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (i == skip_idx) continue;
            if (victim == static_cast<size_t>(-1) || slots_[i].last_used < oldest) {
                oldest = slots_[i].last_used;
                victim = i;
            }
        }
        if (victim == static_cast<size_t>(-1)) return victim;
        used_bytes_ -= slots_[victim].byte_size();
        slots_.erase(slots_.begin() + static_cast<ptrdiff_t>(victim));
        return victim;
    }

    size_t max_slots_ = 8;
    size_t max_bytes_ = 1024ULL * 1024 * 1024;
    size_t used_bytes_ = 0;
    uint64_t clock_ = 0;
    std::vector<PrefixSlot> slots_;
};

} // namespace magatama
