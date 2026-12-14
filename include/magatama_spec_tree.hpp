#pragma once

// ============================================================================
// magatama_spec_tree.hpp
// Model-Agnostic Speculative Tree Verification data structures & algorithms.
// Works identically for Pure Transformer models (Llama/Qwen2.5/Gemma) and
// Hybrid Recurrent/SSM models (Qwen3.5 DeltaNet / Mamba / RWKV).
//
// Zero CUDA or model-specific dependencies. Warning-free under MSVC /W3 /std:c++17.
// ============================================================================

#include <cstdint>
#include <cstring>

namespace magatama {

struct SpecTree {
    static constexpr int32_t MAX_NODES        = 16;
    static constexpr int32_t MAX_BRANCH_SLOTS = 4;

    int32_t  num_nodes        = 0;
    int32_t  num_branch_slots = 0;
    int32_t  tokens[MAX_NODES]           = {};
    int32_t  parent[MAX_NODES]           = {}; // parent[0] = -1, parent[i] < i (topological)
    int32_t  depth[MAX_NODES]            = {}; // depth[0] = 0, depth[i] = depth[parent[i]] + 1
    uint32_t ancestor_mask[MAX_NODES]    = {}; // bit j is 1 iff j is an ancestor of i (including i)
    int32_t  branch_load_slot[MAX_NODES] = {}; // -1: continue from node i-1; >=0: load saved recurrent state slot
    int32_t  branch_save_slot[MAX_NODES] = {}; // -1: no save; >=0: save recurrent state after node i into slot

    // Build topology, depths, ancestor masks, and minimal recurrent branch save/load schedule
    // from any topological parent array (parent[0] == -1, 0 <= parent[i] < i for i > 0).
    // Returns true on valid tree within MAX_NODES and MAX_BRANCH_SLOTS.
    bool build_from_parents(const int32_t* parents, int32_t n) noexcept {
        if (!parents || n <= 0 || n > MAX_NODES) return false;
        if (parents[0] != -1) return false;

        num_nodes = n;
        num_branch_slots = 0;
        for (int32_t i = 0; i < MAX_NODES; ++i) {
            tokens[i]           = 0;
            parent[i]           = -1;
            depth[i]            = 0;
            ancestor_mask[i]    = 0;
            branch_load_slot[i] = -1;
            branch_save_slot[i] = -1;
        }

        // First pass: validate topological order, compute depth and ancestor_mask.
        int32_t child_count[MAX_NODES] = {};
        for (int32_t i = 0; i < n; ++i) {
            int32_t p = parents[i];
            if (i == 0) {
                if (p != -1) return false;
                parent[0]        = -1;
                depth[0]         = 0;
                ancestor_mask[0] = 1u;
            } else {
                if (p < 0 || p >= i) return false;
                parent[i]        = p;
                depth[i]         = depth[p] + 1;
                ancestor_mask[i] = ancestor_mask[p] | (1u << i);
                child_count[p]++;
            }
        }

        // Second pass: assign recurrent state save/load slots only for nodes whose state
        // is needed non-contiguously (i.e. some child i > 0 has parent[i] != i - 1).
        int32_t node_slot[MAX_NODES];
        for (int32_t i = 0; i < n; ++i) node_slot[i] = -1;

        for (int32_t i = 1; i < n; ++i) {
            int32_t p = parent[i];
            if (p != i - 1) {
                if (node_slot[p] < 0) {
                    if (num_branch_slots >= MAX_BRANCH_SLOTS) return false;
                    int32_t slot = num_branch_slots++;
                    node_slot[p]        = slot;
                    branch_save_slot[p] = slot;
                }
                branch_load_slot[i] = node_slot[p];
            }
        }
        return true;
    }

    // Default M=4 DFS tree (memory-bound verify parity with M=4 chain on low-VRAM GPUs):
    //   0 (root, d=0) -> 1 (top1, d=1) -> 2 (top1, d=2)
    //                 \-> 3 (top2 of 0, d=1)
    // Properties:
    //   - Same memory-bound M=4 verify cost as Chain M=4, but only 2 internal EAGLE-3 steps (vs 3)
    //   - Only 1 branch point (node 0) -> 1 recurrent state slot
    static SpecTree make_default_m4_template() noexcept {
        SpecTree t;
        static constexpr int32_t kParents[4] = { -1, 0, 1, 0 };
        t.build_from_parents(kParents, 4);
        return t;
    }

    // Default M=8 DFS tree:
    //   0 (root, d=0) -> 1 (top1, d=1) -> 2 (top1, d=2) -> 3 (top1, d=3) -> 4 (top1, d=4)
    //                 \                 \-> 5 (top2 of 1, d=2)
    //                  \-> 6 (top2 of 0, d=1) -> 7 (top1, d=2)
    // Properties:
    //   - Strictly dominates M=4 chain (contains depth-4 spine -> up to 5 emitted tokens/verify)
    //   - Only 2 branch points (nodes 0 & 1) -> 2 recurrent state slots (4.25 MiB layer-reused)
    //   - Only 5 internal nodes (0, 1, 2, 3, 6) -> 5 single-token drafter passes
    static SpecTree make_default_m8_template() noexcept {
        SpecTree t;
        static constexpr int32_t kParents[8] = { -1, 0, 1, 2, 3, 1, 0, 6 };
        t.build_from_parents(kParents, 8);
        return t;
    }
};

struct SpecTreeEvalResult {
    int32_t num_accepted = 0;                          // Number of accepted tree nodes (>= 1; node 0 always accepted)
    int32_t accepted_nodes[SpecTree::MAX_NODES] = {};  // Path of node indices starting at 0
    int32_t emitted_tokens[SpecTree::MAX_NODES] = {};  // Exact greedy tokens emitted (length == num_accepted)
    int32_t tap_row_idx = 0;                           // Last accepted node index (for next drafter hidden tap)
};

// Walk from root (node 0) down the longest exact-match path against target_next_tokens[0..num_nodes-1].
// Guarantees bit-exact greedy equivalence to single-token autoregressive decoding.
inline SpecTreeEvalResult evaluate_spec_tree(
    const SpecTree& tree,
    const int32_t* target_next_tokens
) noexcept {
    SpecTreeEvalResult res;
    if (tree.num_nodes <= 0 || !target_next_tokens) return res;

    int32_t cur = 0;
    res.accepted_nodes[0] = 0;
    res.num_accepted = 1;

    while (true) {
        int32_t pred = target_next_tokens[cur];
        res.emitted_tokens[res.num_accepted - 1] = pred;
        res.tap_row_idx = cur;

        // Find a child of cur whose draft token matches target's greedy prediction.
        int32_t matched_child = -1;
        for (int32_t c = cur + 1; c < tree.num_nodes; ++c) {
            if (tree.parent[c] == cur && tree.tokens[c] == pred) {
                matched_child = c;
                break;
            }
        }
        if (matched_child < 0) break;

        cur = matched_child;
        res.accepted_nodes[res.num_accepted++] = cur;
    }
    return res;
}

} // namespace magatama
