#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <vector>

namespace q4iq {

// ============================================================================
// Prompt cache in host RAM (--cache-ram MiB, --ctx-checkpoints N)
//
// Starting point: PR #8 (HybridPrefixCache by antondziuin, carried to main by boxabirds), a single-conversation
// prefix cache that checkpoints the recurrent state at a prefill chunk boundary and leaves the KV in VRAM. This
// design keeps its parity rule and extends it to parallel slots, several checkpoints per conversation and a
// host copy of the KV.
//
// What a sequence's state is (same split as the slot layout in engine_iq.cu). C is the prefill chunk
// (pf_chunk), which the engine picks from the card's VRAM: 2048 tokens on a 24 GB card, 4096 on 10-15 GB.
//   by position  QSA K/V, their scales and the indexer groups: 11,210 bytes per token with INT8 KV
//              (20 x 512 KV + 20 x 32 scales + 10 x 128 / 4 groups + 10 x 4 / 4 group scales), so one
//              chunk of C = 2048 tokens is 21.9 MiB, a 30k-token prompt 307 MiB and a 120k one 1.27 GiB.
//   recurrent  fixed size, cannot be rewound: 30 GDN states (60.00 MiB) + 30 GDN conv states (2.81 MiB) +
//              PLE conv/prev (0.14 MiB) + QSA indexer tails + DFlash2 drafter KV ring (10.00 MiB)
//              = about 73 MiB. One copy of it is a "checkpoint".
//
// Parity rule (from PR #8): a request may only continue from state that a cold run of the same prompt would
// also have reached. A cold run reads the prompt in chunks of C tokens starting at 0, and the bits it
// writes depend on how the tokens are grouped into chunks. So the only reusable state is the state at a
// boundary b = k * C that a prefill reached with full chunks, b strictly below the prompt length N:
//   - the recurrent state saved at b, and
//   - the by-position data of [0, b), written by those same full chunks.
// Both depend only on tokens [0, b). A request whose prompt starts with the same b tokens restores them and
// prefills from b: its chunks are then (b, C), (b + C, C), ... exactly the chunks of the cold run, so every
// later kernel sees the same inputs and greedy output is token-identical. What decode wrote (positions >= N,
// the last partial chunk) is never reused, which is why a turn re-reads up to one chunk of its previous
// prompt, and why a prefix shorter than one chunk is never cached: C is the cache's granularity. A smaller
// pf_chunk would make it finer, but it changes the bits of every run, cached or not, and the prefill speed.
//
// The drafter ring is the one part that is not bit-equal to a cold run. A cold run commits drafter context
// only for the last 2048 positions of its own prompt, the first of those chunks partially; a checkpoint holds
// the last 2048 positions before its boundary, committed as full chunks (prefill commits them for that
// purpose, see ring_wants()) and, where the prompt that made it had its own window start there, partly as
// that prompt's partial chunk. The value of a commit depends on its batch: 64 tokens or fewer take the Q8
// path, more go through cuBLAS GEMM. So after a hit the ring rows before the boundary can differ in the last
// bits from a cold run's, always so when the new prompt ends 1984..2047 tokens past the checkpoint (the cold
// run then commits them as a Q8 batch). The drafter only proposes tokens and the target's exact verify
// decides them, so this can change how many drafted tokens are accepted, not which tokens are replied.
// Left as it is: an equal ring needs the drafter inputs of the whole chunk in every checkpoint (40 MiB more,
// over half a checkpoint again). A prompt that misses the cache ends prefill with the ring of a run without
// cache.
//
// Cache = a tree over full prompt chunks. A node at depth d stands for one token prefix of d * C tokens
// (key: hash of its parent's key and its C tokens, verified against both) and holds
//   kv    the by-position data of its chunk [(d - 1) * C, d * C), 21.9 MiB at C = 2048, always present, and
//   ckpt  the recurrent state at d * C, 73 MiB, on some nodes only.
// Conversations that share a prefix share its nodes, so a system prompt + tools prefix is stored once however
// many users send it. Both kinds of block are written through during prefill, right after the chunk that
// produced them (async copies to pinned memory on the engine stream), so nothing has to be saved when a slot
// is reused and a cancelled request keeps the chunks it finished.
//
// Checkpoint placement, fixed: at the last boundary below N (the next turn of the same conversation resumes
// there) and at the power-of-two boundaries C, 2C, 4C, 8C, ... (another conversation that shares only a
// prefix, or a turn whose earlier part was re-rendered, resumes at the deepest of them that is still inside
// the common prefix, so it re-reads less than half of what it shares beyond the first chunk). At C = 2048 a
// 3k-token prompt gets one checkpoint, at 2048 (73 MiB beside 22 MiB of KV); a 30k one gets 2048, 4096,
// 8192, 16384 and 28672 (365 MiB beside 307 MiB of KV); a 120k one seven (511 MiB beside 1.27 GiB). A later
// turn adds one when it crosses a chunk boundary. At most --ctx-checkpoints (default 8) checkpoints are kept
// on one root-to-leaf path; past that the shallowest one that is not a power-of-two boundary goes first (an
// older turn end), then the shallowest power-of-two one (it saves the least re-reading). Tradeoff taken: few
// checkpoints per prompt, so 6 GiB holds about 60 short conversations or three 120k ones, and a prompt that
// diverges between two power-of-two boundaries re-reads up to half of the shared prefix. Denser placement
// would cut that re-read and hold fewer conversations.
//
// Lookup, by token ids, when a request starts:
//   1. Tree. Walk the prompt's chunks from the root; the request resumes at the deepest node with a checkpoint
//      (boundary b). No checkpoint on the path: cold read from 0 (miss).
//   2. Slots. A finished request leaves its KV where it is (live buffers or a parked VRAM region) and stays
//      as an idle slot that remembers its prompt tokens. The request takes the idle slot whose KV shares the
//      most full chunks with its prompt; that KV is used in place (fast path, as PR #8) and only the chunks
//      between there and b are copied from the nodes' kv blocks. Without such a slot all of [0, b) is copied
//      into a free one, or into the place of the least recently used idle slot.
//
// Memory: pinned slabs, pinned on first use up to the budget; a slab holds one checkpoint or as many kv
// blocks as fit in that size (3 at C = 2048 with INT8 KV; where a kv block is the bigger of the two, a slab
// is one kv block). The budget is --cache-ram, lowered at startup to the host's available RAM less 4 GiB
// (logged). A slab that cannot be pinned lowers the budget to what is pinned (logged). When
// the budget is spent, the least recently used of these goes, in this order:
//   1. a checkpoint at an earlier turn end that has a deeper node below it (only a prompt that rewrites
//      history needs it, and it then resumes at a power-of-two boundary instead),
//   2. a leaf, with the checkpoint-less nodes above it that become leaves (nothing can resume from those),
//   3. the shallowest checkpoint left.
// Only leaves are removed, so the tree stays prefix-closed. The node a running request reads from or extends
// is pinned. If nothing can go, or the prompt's KV alone exceeds the budget, the request stops adding to the
// cache. VRAM use does not change: idle slots occupy the regions --slots already allocates.
//
// --cache-ram 0: no slot is kept after its request, nothing is pinned, every request starts with
// reset_state() at position 0, and the protocol lines are unchanged.
// ============================================================================

// One device buffer of the recurrent state and its place in a checkpoint slab.
struct CkptPart {
    uint8_t* dev;
    size_t bytes;
    size_t off;
};

// One position-indexed device buffer and its place in a kv block. Indexer buffers hold one entry per 4
// positions, the others one per position; chunk boundaries are multiples of 4.
struct KvPart {
    uint8_t* dev;
    size_t token_bytes;
    size_t group_bytes;
    size_t off;

    size_t at(int pos) const { return (size_t)pos * token_bytes + (size_t)(pos / 4) * group_bytes; }
};

// Pinned host slabs of one size (see PromptCache::init), pinned on first use while the budget allows and reused
// afterwards.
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

// One full prompt chunk in the tree. In use while `kv` is set.
struct CacheNode {
    int parent = -1;           // -1: the chunk starts at token 0
    int depth = 0;             // the node stands for the first depth * chunk tokens of a prompt
    int n_children = 0;
    int pins = 0;              // running requests that read from this node or extend it
    uint64_t key = 0;
    uint64_t stamp = 0;        // last request that passed through (least recently used goes first)
    uint8_t* kv = nullptr;     // by-position data of the chunk
    uint8_t* ckpt = nullptr;   // recurrent state at the end of the chunk, on some nodes
    std::vector<int64_t> toks; // the chunk's tokens
};

struct PromptCache {
    bool enabled = false;
    int chunk = 256;   // prefill chunk: every cached boundary is a multiple of it
    int max_ckpts = 8; // --ctx-checkpoints
    std::vector<CkptPart> parts;  // checkpoint layout
    std::vector<KvPart> kv_parts; // kv block layout
    size_t ckpt_bytes = 0;        // one checkpoint
    size_t kv_bytes = 0;          // one kv block
    int kv_per_slab = 0;
    PinnedSlabs mem;

    struct KvSlab {
        uint8_t* base;
        int used;
    };
    std::vector<KvSlab> kv_slabs; // slabs cut into kv blocks
    std::vector<uint8_t*> kv_free;

    std::vector<CacheNode> nodes;
    std::vector<int> free_nodes;
    std::unordered_multimap<uint64_t, int> index;
    size_t n_nodes = 0, n_ckpts = 0;

    uint64_t clock = 0;
    uint64_t hits = 0, misses = 0, cached_tokens = 0, evictions = 0;
    uint64_t slot_hits = 0; // hits that found all their KV in an idle slot

    struct Hit {
        int node = -1;
        int pos = 0;
    };

    static size_t align64(size_t n) { return (n + 63ULL) & ~63ULL; }
    static bool is_pow2(int x) { return x > 0 && (x & (x - 1)) == 0; }

    void add_part(void* dev, size_t bytes) {
        parts.push_back({static_cast<uint8_t*>(dev), bytes, ckpt_bytes});
        ckpt_bytes += align64(bytes);
    }

    void add_kv_part(uint8_t* dev, size_t token_bytes, size_t group_bytes) {
        kv_parts.push_back({dev, token_bytes, group_bytes, 0});
    }

    size_t kv_part_bytes(const KvPart& p) const { return p.at(chunk); }

    // Call after every add_part() / add_kv_part(). A slab is as large as a checkpoint, or as a kv block where
    // that is larger (a large prefill chunk, BF16 KV). Stays disabled when the budget does not hold two slabs:
    // one checkpoint and one slab of kv blocks.
    void init(size_t budget_bytes, int max_ckpts_, int chunk_) {
        chunk = chunk_;
        max_ckpts = max_ckpts_;
        mem.budget = budget_bytes;
        kv_bytes = 0;
        for (KvPart& p : kv_parts) {
            p.off = kv_bytes;
            kv_bytes += kv_part_bytes(p);
        }
        mem.slab_bytes = std::max(ckpt_bytes, kv_bytes);
        kv_per_slab = (kv_bytes > 0) ? (int)(mem.slab_bytes / kv_bytes) : 0;
        enabled = (max_ckpts > 0 && chunk % 4 == 0 && ckpt_bytes > 0 && kv_per_slab > 0 && budget_bytes >= 2 * mem.slab_bytes);
    }

    // ---- placement ---------------------------------------------------------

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

    // A prompt whose KV alone does not fit beside one checkpoint would only push everything else out.
    bool fits(int n_prompt) const {
        const size_t kv_slabs = ((size_t)(n_prompt / chunk) + (size_t)kv_per_slab - 1) / (size_t)kv_per_slab;
        return (kv_slabs + 1) * mem.slab_bytes <= mem.budget;
    }

    // ---- tree --------------------------------------------------------------

    static uint64_t chunk_key(uint64_t parent_key, const int64_t* toks, int n) {
        uint64_t h = parent_key ^ 0x9E3779B97F4A7C15ULL;
        for (int i = 0; i < n; ++i) {
            h ^= (uint64_t)toks[i];
            h *= 0x100000001B3ULL;
            h ^= h >> 29;
        }
        return h;
    }

    uint64_t child_key(int parent, const int64_t* toks) const {
        return chunk_key(parent < 0 ? 0 : nodes[parent].key, toks, chunk);
    }

    int find_child(int parent, const int64_t* toks, uint64_t key) const {
        const auto range = index.equal_range(key);
        for (auto it = range.first; it != range.second; ++it) {
            const CacheNode& n = nodes[it->second];
            if (n.parent == parent && std::equal(n.toks.begin(), n.toks.end(), toks)) return it->second;
        }
        return -1;
    }

    // Deepest checkpoint on the prompt's path, at a boundary below the prompt length so that at least one
    // token is left to read. Every node on the path counts as used now.
    Hit lookup(const int64_t* ids, int n_prompt) {
        Hit hit;
        int node = -1;
        const uint64_t now = ++clock;
        for (int d = 1; d * chunk < n_prompt; ++d) {
            const int64_t* toks = ids + (size_t)(d - 1) * chunk;
            const int c = find_child(node, toks, child_key(node, toks));
            if (c < 0) break;
            nodes[c].stamp = now;
            node = c;
            if (nodes[c].ckpt != nullptr) hit = {c, d * chunk};
        }
        return hit;
    }

    // New leaf under `parent` for the chunk `toks`, with a kv block to fill. -1 when no block can be had.
    int add_child(int parent, const int64_t* toks, uint64_t key) {
        uint8_t* kv = take_kv();
        if (kv == nullptr) return -1;
        int i = 0;
        if (!free_nodes.empty()) {
            i = free_nodes.back();
            free_nodes.pop_back();
        } else {
            i = (int)nodes.size();
            nodes.emplace_back();
        }
        CacheNode& n = nodes[i];
        n.parent = parent;
        n.depth = (parent < 0) ? 1 : nodes[parent].depth + 1;
        n.key = key;
        n.stamp = ++clock;
        n.kv = kv;
        n.toks.assign(toks, toks + chunk);
        if (parent >= 0) nodes[parent].n_children++;
        index.emplace(key, i);
        n_nodes++;
        return i;
    }

    void free_node(int i) {
        CacheNode& n = nodes[i];
        if (n.ckpt != nullptr) {
            mem.give(n.ckpt);
            n_ckpts--;
        }
        give_kv(n.kv);
        const auto range = index.equal_range(n.key);
        for (auto it = range.first; it != range.second; ++it) {
            if (it->second == i) {
                index.erase(it);
                break;
            }
        }
        if (n.parent >= 0) nodes[n.parent].n_children--;
        n = CacheNode{};
        free_nodes.push_back(i);
        n_nodes--;
    }

    // Remove the leaf `i`, then every node above it that this leaves as a leaf without a checkpoint.
    // `keep_ckpt`: `i` itself stays too if it has a checkpoint. Pinned nodes and nodes with children stay.
    void drop_chain(int i, bool keep_ckpt) {
        while (i >= 0) {
            const CacheNode& n = nodes[i];
            if (n.n_children > 0 || n.pins > 0 || (keep_ckpt && n.ckpt != nullptr)) return;
            const int up = n.parent;
            free_node(i);
            i = up;
            keep_ckpt = true;
        }
    }

    size_t leaves() const {
        size_t n = 0;
        for (const CacheNode& c : nodes) n += (c.kv != nullptr && c.n_children == 0);
        return n;
    }

    // ---- memory ------------------------------------------------------------

    void drop_ckpt(int i) {
        mem.give(nodes[i].ckpt);
        nodes[i].ckpt = nullptr;
        n_ckpts--;
    }

    // Free the least valuable thing the budget holds (order: see the design above). False: nothing can go.
    bool evict_one() {
        int turn_end = -1, leaf = -1, shallow = -1;
        for (int i = 0; i < (int)nodes.size(); ++i) {
            const CacheNode& n = nodes[i];
            if (n.kv == nullptr || n.pins > 0) continue;
            if (n.n_children == 0) {
                if (leaf < 0 || n.stamp < nodes[leaf].stamp) leaf = i;
            } else if (n.ckpt != nullptr) {
                if (!is_pow2(n.depth) && (turn_end < 0 || n.stamp < nodes[turn_end].stamp)) turn_end = i;
                if (shallow < 0 || n.depth < nodes[shallow].depth) shallow = i;
            }
        }
        if (turn_end >= 0) drop_ckpt(turn_end);
        else if (leaf >= 0) drop_chain(leaf, false);
        else if (shallow >= 0) drop_ckpt(shallow);
        else return false;
        evictions++;
        return true;
    }

    uint8_t* take_kv() {
        while (kv_free.empty()) {
            uint8_t* slab = mem.take();
            if (slab != nullptr) {
                kv_slabs.push_back({slab, 0});
                for (int i = kv_per_slab - 1; i >= 0; --i) kv_free.push_back(slab + (size_t)i * kv_bytes);
            } else if (!evict_one()) {
                return nullptr;
            }
        }
        uint8_t* p = kv_free.back();
        kv_free.pop_back();
        kv_slab_of(p)->used++;
        return p;
    }

    KvSlab* kv_slab_of(const uint8_t* p) {
        for (KvSlab& s : kv_slabs) {
            if (p >= s.base && p < s.base + mem.slab_bytes) return &s;
        }
        return nullptr;
    }

    // A slab whose kv blocks are all free again goes back to the slabs, where a checkpoint can take it.
    void give_kv(uint8_t* p) {
        KvSlab* s = kv_slab_of(p);
        if (--s->used > 0) {
            kv_free.push_back(p);
            return;
        }
        const uint8_t* lo = s->base;
        const uint8_t* hi = s->base + mem.slab_bytes;
        kv_free.erase(std::remove_if(kv_free.begin(), kv_free.end(),
                                     [lo, hi](const uint8_t* q) { return q >= lo && q < hi; }),
                      kv_free.end());
        mem.give(s->base);
        kv_slabs.erase(kv_slabs.begin() + (s - kv_slabs.data()));
    }

    // Most checkpoints on one path below node `c`.
    int ckpts_below(int c) const {
        int most = 0;
        for (int i = 0; i < (int)nodes.size(); ++i) {
            if (nodes[i].ckpt == nullptr) continue;
            int n = 0, j = i;
            for (; j >= 0 && j != c; j = nodes[j].parent) n += (nodes[j].ckpt != nullptr);
            if (j == c) most = std::max(most, n);
        }
        return most;
    }

    // A slab for a checkpoint at node `c`, which the caller has pinned. A path through `c` that already holds
    // --ctx-checkpoints gives one up for it, above `c`: the shallowest that is not on a power-of-two
    // boundary, else the shallowest. nullptr: no checkpoint here.
    uint8_t* take_ckpt(int c) {
        int count = (nodes[c].n_children > 0) ? ckpts_below(c) : 0;
        int turn_end = -1, pow2 = -1;
        for (int i = nodes[c].parent; i >= 0; i = nodes[i].parent) {
            const CacheNode& n = nodes[i];
            if (n.ckpt == nullptr) continue;
            count++;
            if (n.pins > 0) continue;
            if (is_pow2(n.depth)) pow2 = i;
            else turn_end = i;
        }
        if (count >= max_ckpts) {
            const int victim = (turn_end >= 0) ? turn_end : pow2;
            if (victim < 0) return nullptr;
            uint8_t* p = nodes[victim].ckpt;
            nodes[victim].ckpt = nullptr;
            n_ckpts--;
            return p;
        }
        uint8_t* p = mem.take();
        while (p == nullptr && evict_one()) p = mem.take();
        return p;
    }

    void set_ckpt(int c, uint8_t* blob) {
        nodes[c].ckpt = blob;
        n_ckpts++;
    }
};

} // namespace q4iq
