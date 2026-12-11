#pragma once

#include "model_format_iq.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace q4iq {

// ============================================================================
// Prompt cache in host RAM (--cache-ram MiB, --ctx-checkpoints N)
//
// Starting point: PR #8 (HybridPrefixCache, below), a single-conversation prefix cache that checkpoints the
// recurrent state at a prefill chunk boundary and leaves the KV in VRAM. This design keeps its parity rule and
// extends it to parallel slots, several checkpoints per conversation and a host copy of the KV.
//
// What a sequence's state is (same split as the slot layout in engine_iq.cu):
//   recurrent  fixed size, cannot be rewound: 30 GDN states (60.00 MiB) + 30 GDN conv states (2.81 MiB) +
//              PLE conv/prev (0.14 MiB) + QSA indexer tails + DFlash2 drafter KV ring (10.00 MiB) + a few
//              scalars = about 73 MiB. One copy of it is a "checkpoint".
//   by position  QSA K/V, their scales and the indexer groups: 11,210 bytes per token with INT8 KV
//              (20 x 512 KV + 20 x 32 scales + 10 x 128 / 4 groups + 10 x 4 / 4 group scales), so one
//              256-token prefill chunk is 2.74 MiB, a 3k-token prompt 33 MiB and a 120k one 1.3 GiB.
//
// Parity rule (from PR #8): a request may only continue from state that a cold run of the same prompt would
// also have reached. A cold run reads the prompt in pf_chunk (256) token chunks starting at 0, and the bits it
// writes depend on how the tokens are grouped into chunks. So the only reusable state is the state at a
// boundary b = k * 256 that a prefill reached with full chunks, b strictly below the prompt length N:
//   - the recurrent state saved at b, and
//   - the by-position data of [0, b), written by those same full chunks.
// Both depend only on tokens [0, b). A request whose prompt starts with the same b tokens restores them and
// prefills from b: its chunks are then (b, 256), (b + 256, 256), ... exactly the chunks of the cold run, so every
// later kernel sees the same inputs and greedy output is token-identical. What decode wrote (positions >= N,
// the last partial chunk) is never reused, which is why a turn re-reads up to one chunk of its previous prompt.
// The drafter ring is restored with the checkpoint but a cold run fills it from N - 2048 on, so after a resume it
// can differ from the cold ring; it only proposes tokens, the exact verify decides them, so this changes draft
// acceptance and not the reply.
//
// Cache = a tree over full prompt chunks. A node at depth d stands for one token prefix of d * 256 tokens
// (key: rolling hash of the prefix, verified against the node's 256 tokens and its parent) and holds
//   kv    the by-position data of its chunk [(d - 1) * 256, d * 256), 2.74 MiB, always present, and
//   ckpt  the recurrent state at d * 256, 73 MiB, on some nodes only.
// Conversations that share a prefix share its nodes, so a system prompt + tools prefix is stored once however
// many users send it. Both kinds of block are written through during prefill, right after the chunk that
// produced them (async copies to pinned memory on the engine stream), so nothing has to be saved when a slot
// is reused and a cancelled request keeps the chunks it finished.
//
// Checkpoint placement, fixed: at the last boundary below N (the next turn of the same conversation resumes
// there) and at the power-of-two boundaries 256, 512, 1024, 2048, ... (another conversation that shares only a
// prefix, or a turn whose earlier part was re-rendered, resumes at the deepest of them that is still inside
// the common prefix, so it re-reads less than half of what it shares beyond the first chunk). A 3k-token
// prompt gets 256, 512, 1024, 2048 and 2816: 5 x 73 = 365 MiB against 33 MiB of KV, and every further turn
// adds one. At most --ctx-checkpoints (default 8) checkpoints are kept on one root-to-leaf path; past that the
// shallowest one that is not a power-of-two boundary goes first (an older turn end), then the shallowest
// power-of-two one (it saves the least re-reading). Tradeoff taken: checkpoints, not KV, fill the budget
// (6 GiB holds about 80), and a prompt that diverges between two power-of-two boundaries re-reads up to half
// of the shared prefix. Denser placement would cut that re-read and hold fewer conversations.
//
// Lookup, by token ids, when a request starts:
//   1. Slots. A finished request leaves its KV where it is (live buffers or a parked VRAM region) and stays
//      as an idle slot that remembers its prompt tokens. The request takes the idle slot whose KV shares the
//      most full chunks with its prompt; that KV is used in place (fast path, as PR #8).
//   2. Tree. Walk the prompt's chunks from the root; resume at the deepest node with a checkpoint. Chunks up
//      to it that the slot does not already hold are copied from the nodes' kv blocks into the slot.
//   No checkpoint on the path: cold read from 0 (miss).
//
// Memory: pinned slabs of one checkpoint each, pinned on first use up to the budget; a slab holds one
// checkpoint or 26 kv blocks. A slab that cannot be pinned lowers the budget to what is pinned (logged). When
// the budget is spent, the least recently used leaf is dropped, with the checkpoint-less nodes above it that
// become leaves; a hit refreshes its whole path, so ancestors always outlive descendants and the tree stays
// prefix-closed. Nodes under a running request are pinned; if nothing can be dropped the request simply stops
// adding to the cache. VRAM use does not change: idle slots occupy the regions --slots already allocates.
//
// --cache-ram 0: no slot is kept after its request, nothing is pinned, every request starts with
// reset_state() at position 0, and the protocol lines are unchanged.
// ============================================================================

// ============================================================================
// Hybrid Prefix Cache for Qwen4-35B-A3B (30x GDN + PLE + 10x QSA tail + DF2)
//
// Checkpoints are strictly 64-token aligned (pos % 64 == 0), matching both
// ElasticKV's KV_PAGE_TOKENS=64 and QSA's compress_ratio=4. Therefore all QSA
// KV pages and compressed indexer groups for tokens [0..pos-1] remain valid
// in-place in VRAM/ElasticKV without needing any KV-cache copy!
//
// Host RAM footprint per slot (~73 MiB pinned):
//   - 30 x GDN recurrent states : 30 * 32 * 128 * 128 * 4B = 60.00 MiB
//   - 30 x GDN conv1d states    : 30 * 3 * 8192 * 4B       =  2.81 MiB
//   - PLE conv + prev tokens    : 9 * 8192 * 2B + 16B      =  0.14 MiB
//   - 10 x QSA indexer tail     : 10 * 3 * 128 * 2B        =  0.01 MiB
//   - 5 x DFlash2 KV ring (2048): 5 * 2 * 2048 * 256 * 2B  = 10.00 MiB
// ============================================================================
struct HybridPrefixCache {
    static constexpr size_t GDN_STATE_BYTES = 32ULL * 128 * 128 * sizeof(float);       // 2 MiB
    static constexpr size_t GDN_CONV_BYTES  = 3ULL * GDN_QKV_DIM * sizeof(float);      // 96 KiB
    static constexpr size_t PLE_CONV_BYTES  = 9ULL * HC_DIM * sizeof(__nv_bfloat16);   // 144 KiB
    static constexpr size_t PLE_PREV_BYTES  = 2ULL * sizeof(int64_t);                  // 16 B
    static constexpr size_t IDX_TAIL_BYTES  = 3ULL * 128 * sizeof(__nv_bfloat16);      // 768 B
    static constexpr size_t DF_KV_BYTES     = (size_t)DF_SLIDING_WIN * 2 * 128 * sizeof(__nv_bfloat16); // 1 MiB

    struct Slot {
        int pos = 0; // token count captured (always > 0 and pos % 64 == 0 when valid)
        uint64_t stamp = 0;
        std::vector<int64_t> prefix_ids;
        uint8_t* h_blob = nullptr;
        size_t blob_bytes = 0;
        bool has_df = false;

        // Offsets inside h_blob
        size_t off_gdn_state = 0;
        size_t off_gdn_conv  = 0;
        size_t off_ple_conv  = 0;
        size_t off_ple_prev  = 0;
        size_t off_idx_tail  = 0;
        size_t off_df_k      = 0;
        size_t off_df_v      = 0;
    };

    std::vector<Slot> slots;
    std::vector<int64_t> live_tokens; // Exact tokens currently reflected in QSA KV [0..live_tokens.size()-1]
    uint64_t clock_tick = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t saved_tokens_total = 0;
    bool enabled = false;

    static size_t align64(size_t n) { return (n + 63ULL) & ~63ULL; }

    void init(int num_slots, bool with_dflash) {
        destroy();
        if (num_slots <= 0) {
            enabled = false;
            return;
        }
        slots.resize(num_slots);
        for (int i = 0; i < num_slots; ++i) {
            Slot& s = slots[i];
            s.has_df = with_dflash;
            size_t cur = 0;
            s.off_gdn_state = cur; cur += align64(30ULL * GDN_STATE_BYTES);
            s.off_gdn_conv  = cur; cur += align64(30ULL * GDN_CONV_BYTES);
            s.off_ple_conv  = cur; cur += align64(PLE_CONV_BYTES);
            s.off_ple_prev  = cur; cur += align64(PLE_PREV_BYTES);
            s.off_idx_tail  = cur; cur += align64((size_t)NUM_QSA_LAYERS * IDX_TAIL_BYTES);
            if (with_dflash) {
                s.off_df_k = cur; cur += align64((size_t)DF_NUM_LAYERS * DF_KV_BYTES);
                s.off_df_v = cur; cur += align64((size_t)DF_NUM_LAYERS * DF_KV_BYTES);
            }
            s.blob_bytes = cur;
            cudaError_t rc = cudaHostAlloc(&s.h_blob, s.blob_bytes, cudaHostAllocDefault);
            if (rc != cudaSuccess) {
                cudaGetLastError();
                fprintf(stderr, "WARNING: HybridPrefixCache failed to allocate %.1f MiB pinned RAM for slot %d; truncating to %d slots.\n",
                        (double)s.blob_bytes / (1024.0 * 1024.0), i, i);
                slots.resize(i);
                break;
            }
        }
        enabled = !slots.empty();
        if (enabled) {
            double mb_each = (double)slots[0].blob_bytes / (1024.0 * 1024.0);
            printf("HybridPrefixCache initialized: %zu slots x %.1f MiB = %.1f MiB pinned RAM\n",
                   slots.size(), mb_each, mb_each * (double)slots.size());
        }
    }

    void destroy() {
        for (auto& s : slots) {
            if (s.h_blob) {
                cudaError_t rc = cudaFreeHost(s.h_blob);
                if (rc != cudaSuccess && rc != cudaErrorCudartUnloading) cudaGetLastError();
                s.h_blob = nullptr;
            }
        }
        slots.clear();
        live_tokens.clear();
        enabled = false;
    }

    ~HybridPrefixCache() { destroy(); }

    void invalidate_all() {
        for (auto& s : slots) {
            s.pos = 0;
            s.prefix_ids.clear();
        }
        live_tokens.clear();
    }

    // Invalidate any checkpoint that is no longer a prefix of live_tokens[0..valid_len-1]
    void invalidate_after(int valid_len) {
        for (auto& s : slots) {
            if (s.pos > valid_len) {
                s.pos = 0;
                s.prefix_ids.clear();
            }
        }
    }

    // Find deepest checkpoint matching both live_tokens (currently in QSA KV!) and new_ids,
    // strictly leaving at least 1 token in new_ids to run through forward_target_body.
    int find_best_slot(const std::vector<int64_t>& new_ids) const {
        if (!enabled || live_tokens.empty() || new_ids.size() <= 64) return -1;
        size_t max_cmp = std::min(live_tokens.size(), new_ids.size() - 1);
        size_t lcp = 0;
        while (lcp < max_cmp && live_tokens[lcp] == new_ids[lcp]) ++lcp;
        if (lcp < 64) return -1;

        int best_idx = -1;
        int best_pos = 0;
        for (int i = 0; i < (int)slots.size(); ++i) {
            const Slot& s = slots[i];
            if (s.pos <= 0 || (size_t)s.pos > lcp) continue;
            if ((int)s.prefix_ids.size() != s.pos) continue;
            // Verify exact token identity against new_ids
            if (std::memcmp(s.prefix_ids.data(), new_ids.data(), (size_t)s.pos * sizeof(int64_t)) == 0) {
                if (s.pos > best_pos) {
                    best_pos = s.pos;
                    best_idx = i;
                }
            }
        }
        return best_idx;
    }

    int choose_victim_slot(int pos) const {
        // Reuse existing slot at exact same pos if present
        for (int i = 0; i < (int)slots.size(); ++i) {
            if (slots[i].pos == pos) return i;
        }
        // Otherwise pick an empty slot first
        for (int i = 0; i < (int)slots.size(); ++i) {
            if (slots[i].pos == 0) return i;
        }
        // Otherwise evict LRU slot (keeping slot 0 if it's the earliest shared prefix? LRU naturally keeps hot ones)
        int victim = 0;
        uint64_t min_stamp = slots[0].stamp;
        for (int i = 1; i < (int)slots.size(); ++i) {
            if (slots[i].stamp < min_stamp) {
                min_stamp = slots[i].stamp;
                victim = i;
            }
        }
        return victim;
    }

    void save_checkpoint(
        int pos,
        const int64_t* tokens_ptr,
        float* const* d_gdn_state,
        float* const* d_gdn_conv_state,
        const __nv_bfloat16* d_ple_conv_state,
        const int64_t* d_ple_prev,
        __nv_bfloat16* const* d_idx_tail,
        __nv_bfloat16* const* d_df_k_cache,
        __nv_bfloat16* const* d_df_v_cache,
        bool has_dflash,
        cudaStream_t stream
    ) {
        if (!enabled || pos <= 0 || (pos & 63) != 0) return;
        int idx = choose_victim_slot(pos);
        Slot& s = slots[idx];
        s.pos = pos;
        s.stamp = ++clock_tick;
        s.prefix_ids.assign(tokens_ptr, tokens_ptr + pos);

        for (int i = 0; i < 30; ++i) {
            cudaMemcpyAsync(s.h_blob + s.off_gdn_state + (size_t)i * GDN_STATE_BYTES,
                            d_gdn_state[i], GDN_STATE_BYTES, cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(s.h_blob + s.off_gdn_conv + (size_t)i * GDN_CONV_BYTES,
                            d_gdn_conv_state[i], GDN_CONV_BYTES, cudaMemcpyDeviceToHost, stream);
        }
        cudaMemcpyAsync(s.h_blob + s.off_ple_conv, d_ple_conv_state, PLE_CONV_BYTES, cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(s.h_blob + s.off_ple_prev, d_ple_prev, PLE_PREV_BYTES, cudaMemcpyDeviceToHost, stream);
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            cudaMemcpyAsync(s.h_blob + s.off_idx_tail + (size_t)q * IDX_TAIL_BYTES,
                            d_idx_tail[q], IDX_TAIL_BYTES, cudaMemcpyDeviceToHost, stream);
        }
        if (has_dflash && s.has_df) {
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                cudaMemcpyAsync(s.h_blob + s.off_df_k + (size_t)l * DF_KV_BYTES,
                                d_df_k_cache[l], DF_KV_BYTES, cudaMemcpyDeviceToHost, stream);
                cudaMemcpyAsync(s.h_blob + s.off_df_v + (size_t)l * DF_KV_BYTES,
                                d_df_v_cache[l], DF_KV_BYTES, cudaMemcpyDeviceToHost, stream);
            }
        }
    }

    int restore_checkpoint(
        int slot_idx,
        float* const* d_gdn_state,
        float* const* d_gdn_conv_state,
        __nv_bfloat16* d_ple_conv_state,
        int64_t* d_ple_prev,
        __nv_bfloat16* const* d_idx_tail,
        __nv_bfloat16* const* d_df_k_cache,
        __nv_bfloat16* const* d_df_v_cache,
        bool has_dflash,
        cudaStream_t stream
    ) {
        Slot& s = slots[slot_idx];
        s.stamp = ++clock_tick;
        for (int i = 0; i < 30; ++i) {
            cudaMemcpyAsync(d_gdn_state[i], s.h_blob + s.off_gdn_state + (size_t)i * GDN_STATE_BYTES,
                            GDN_STATE_BYTES, cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_gdn_conv_state[i], s.h_blob + s.off_gdn_conv + (size_t)i * GDN_CONV_BYTES,
                            GDN_CONV_BYTES, cudaMemcpyHostToDevice, stream);
        }
        cudaMemcpyAsync(d_ple_conv_state, s.h_blob + s.off_ple_conv, PLE_CONV_BYTES, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_ple_prev, s.h_blob + s.off_ple_prev, PLE_PREV_BYTES, cudaMemcpyHostToDevice, stream);
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            cudaMemcpyAsync(d_idx_tail[q], s.h_blob + s.off_idx_tail + (size_t)q * IDX_TAIL_BYTES,
                            IDX_TAIL_BYTES, cudaMemcpyHostToDevice, stream);
        }
        if (has_dflash && s.has_df) {
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                cudaMemcpyAsync(d_df_k_cache[l], s.h_blob + s.off_df_k + (size_t)l * DF_KV_BYTES,
                                DF_KV_BYTES, cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_df_v_cache[l], s.h_blob + s.off_df_v + (size_t)l * DF_KV_BYTES,
                                DF_KV_BYTES, cudaMemcpyHostToDevice, stream);
            }
        }
        hits++;
        saved_tokens_total += (uint64_t)s.pos;
        return s.pos;
    }
};

} // namespace q4iq
