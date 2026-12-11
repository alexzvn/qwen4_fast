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

// One device buffer of the recurrent state and its place in a checkpoint blob.
struct CkptPart {
    uint8_t* dev;
    size_t bytes;
    size_t off;
};

// The recurrent state at prompt position `pos`, held in one pinned slab.
struct SlotCkpt {
    int pos = 0;
    uint8_t* blob = nullptr;
};

// Pinned host slabs of one checkpoint each, pinned on first use while the budget allows and reused afterwards.
// All copies in and out of a slab go through the engine stream, so a slab that is given back and taken again
// needs no synchronisation.
struct PinnedSlabs {
    size_t slab_bytes = 0;
    size_t budget = 0;
    std::vector<uint8_t*> slabs;
    std::vector<uint8_t*> free_slabs;

    size_t pinned_bytes() const { return slabs.size() * slab_bytes; }
    size_t used_bytes() const { return (slabs.size() - free_slabs.size()) * slab_bytes; }

    // nullptr once the budget is spent. Host RAM that cannot be pinned lowers the budget to what is pinned.
    uint8_t* take() {
        if (!free_slabs.empty()) {
            uint8_t* p = free_slabs.back();
            free_slabs.pop_back();
            return p;
        }
        if (pinned_bytes() + slab_bytes > budget) return nullptr;
        void* p = nullptr;
        if (cudaHostAlloc(&p, slab_bytes, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            budget = pinned_bytes();
            fprintf(stderr, "[cache] WARNING: could not pin %.1f MiB more host RAM; --cache-ram lowered to %.0f MiB\n",
                    slab_bytes / 1048576.0, budget / 1048576.0);
            return nullptr;
        }
        slabs.push_back(static_cast<uint8_t*>(p));
        return slabs.back();
    }

    void give(uint8_t* p) { free_slabs.push_back(p); }
};

struct PromptCache {
    bool enabled = false;
    int chunk = 256;   // prefill chunk: every cached boundary is a multiple of it
    int max_ckpts = 8; // --ctx-checkpoints
    std::vector<CkptPart> parts;
    PinnedSlabs mem;
    uint64_t clock = 0;
    uint64_t hits = 0, misses = 0, cached_tokens = 0, evictions = 0;

    static size_t align64(size_t n) { return (n + 63ULL) & ~63ULL; }

    void add_part(void* dev, size_t bytes) {
        parts.push_back({static_cast<uint8_t*>(dev), bytes, mem.slab_bytes});
        mem.slab_bytes += align64(bytes);
    }

    // Call after every add_part(). Stays disabled when the budget does not hold a single checkpoint.
    void init(size_t budget_bytes, int max_ckpts_, int chunk_) {
        chunk = chunk_;
        max_ckpts = max_ckpts_;
        mem.budget = budget_bytes;
        enabled = (max_ckpts > 0 && mem.slab_bytes > 0 && budget_bytes >= mem.slab_bytes);
    }

    static bool is_pow2(int x) { return x > 0 && (x & (x - 1)) == 0; }

    // Placement: the last chunk boundary below the prompt length, and the power-of-two boundaries.
    bool wants_ckpt(int pos, int n_prompt) const {
        if (pos <= 0 || pos >= n_prompt || pos % chunk != 0) return false;
        return pos == ((n_prompt - 1) / chunk) * chunk || is_pow2(pos / chunk);
    }

    // Does the full chunk that ends at `end` lie in the last `win` positions before a boundary that
    // wants_ckpt() checkpoints? A checkpoint keeps the drafter's context of exactly those positions.
    bool ring_wants(int end, int n_prompt, int win) const {
        const int last = ((n_prompt - 1) / chunk) * chunk;
        if (end > last) return false;
        if (end > last - win) return true;
        int b = chunk;
        while (b < end) b <<= 1;
        return b < n_prompt && end > b - win;
    }

    // Which checkpoint goes when a conversation holds more than max_ckpts (ascending by pos, newest last):
    // the shallowest that is not on a power-of-two boundary, else the shallowest.
    int drop_index(const std::vector<SlotCkpt>& ckpts) const {
        for (int i = 0; i + 1 < (int)ckpts.size(); ++i) {
            if (!is_pow2(ckpts[i].pos / chunk)) return i;
        }
        return 0;
    }
};

} // namespace q4iq
