#!/usr/bin/env python3
"""
GPU validation of the prompt cache in `qwen4_fast_iq` (`--cache-ram`, `--ctx-checkpoints`). Run on the target
GPU; needs the model files. One engine runs at a time.

Every prompt is first answered alone by this build with `--cache-ram 0` (the reference: its tokens are what the
cache must reproduce, its TTFT is the cold TTFT). With --baseline-engine (a build of `slots`), `--cache-ram 0
--slots 1` must also give that build's tokens at that build's speed.

Stages:
  b  parity at temperature 0, token for token against the reference: a miss, a full hit (every decode mode, and
     sampled with a seed), the next turns of a conversation, a turn whose earlier reply was rewritten, another
     user with the same system prompt, a turn that ends 1984..2047 tokens past its checkpoint, a prompt sent
     again after its first request was cancelled in the middle of prefill, a hit whose KV comes back from host
     RAM, and hits while other slots run. Every request must also continue from the deepest checkpoint the
     engine keeps for its prompt. Draft acceptance against the reference is reported, not judged
  c  TTFT of turn 1 against turns 2 and 3 at ~3k, ~30k and ~120k prompt tokens, and of a new user with the
     same system prompt; prompts beyond --slot-ctx run on a `--slots 1` engine with --long-ctx
  d  eviction under a small budget (--small-cache-ram): replies stay identical, the cache stays in its budget
  e  memory: VRAM does not grow with cache use, host RAM of the cache stays in its budget

Example:
  python3 tools/cache_gpu_check.py --engine ./qwen4_fast_iq --baseline-engine /path/to/qwen4_fast_iq.slots

Writes a JSON report (--out) and prints a summary; exit code 0 only if every check passed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import slots_gpu_check as sgc  # noqa: E402  (prompts, request runner and token comparison of the slots check)

serve = sgc.serve

FOLLOW_UPS = [
    "Now do the same for the three most expensive items, in one short paragraph.",
    "Summarise this whole conversation in two sentences.",
]
CHUNK_MARGIN = 32     # a first prompt ends at least this far into a prefill chunk (see sized_system)
# A prompt that ends this many tokens past the checkpoint it continues from: a run without cache commits the
# drafter context just before that boundary as one batch of 64 tokens or fewer, which takes another numeric
# path than the full chunk a checkpoint holds. Tokens must not change; draft acceptance may.
Q8_EDGE = (1984, 2047)
CTX_HEADROOM = 2048   # room a conversation needs beyond its first prompt: two more turns and the replies
LONG_PROMPT = 20000   # from this prompt size on, a hit must beat turn 1 by --min-speedup-long


# ----------------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------------

def render_chat(tok: Any, system: str, turns: Sequence[Tuple[str, Optional[str]]]) -> List[int]:
    """Token ids of a chat: `turns` are (user message, reply); the last turn has no reply yet."""
    messages: List[Dict[str, str]] = [{"role": "system", "content": system}]
    for user, reply in turns:
        messages.append({"role": "user", "content": user})
        if reply is not None:
            messages.append({"role": "assistant", "content": reply})
    return sgc.to_ids(tok.apply_chat_template(messages, tools=None, add_generation_prompt=True, tokenize=True, enable_thinking=False))


def sized_system(tok: Any, seed: int, target_tokens: int, question: str, chunk: int, at_most: Optional[int] = None) -> str:
    """
    A knowledge base that makes the first prompt about `target_tokens` long. The prompt also ends at least
    CHUNK_MARGIN tokens into a prefill chunk: the next turn renders the end of this prompt again (the reply
    replaces the generation prompt), so it shares all of it only up to a few tokens before the end.
    """
    def length(items: int) -> int:
        return len(render_chat(tok, sgc.knowledge_base(seed, items), [(question, None)]))

    per_item = (length(60) - length(20)) / 40.0
    items = max(1, int((target_tokens - length(0)) / per_item))
    # `at_most`: the prompt also ends no further than this into its chunk
    while not (min(CHUNK_MARGIN, chunk // 4) <= length(items) % chunk <= (chunk if at_most is None else at_most)):
        items += 1
    return sgc.knowledge_base(seed, items)


def padded_turn(tok: Any, system: str, turns: Sequence[Tuple[str, Optional[str]]], question: str, lo: int, hi: int) -> Optional[List[int]]:
    """The next turn of a chat, with notes after its question that make the prompt `lo`..`hi` tokens long."""
    notes = sgc.knowledge_base(977, 600)

    def prompt(cut: int) -> List[int]:
        return render_chat(tok, system, list(turns) + [(f"{question}\n\nNotes:\n{notes[:cut]}", None)])

    a, b = 0, len(notes)
    while a < b:  # the shortest notes that reach `lo`
        mid = (a + b) // 2
        if len(prompt(mid)) < lo:
            a = mid + 1
        else:
            b = mid
    ids = prompt(a)
    return ids if lo <= len(ids) <= hi else None


# ----------------------------------------------------------------------------
# What the engine's cache should hold
# ----------------------------------------------------------------------------

def last_boundary(n: int, chunk: int) -> int:
    """The deepest chunk boundary strictly below a prompt of `n` tokens."""
    return ((n - 1) // chunk) * chunk if n > 0 else 0


def checkpoint_boundaries(n: int, chunk: int) -> List[int]:
    """Where the engine checkpoints a prompt of `n` tokens: its last boundary and the power-of-two boundaries."""
    out = {last_boundary(n, chunk)}
    b = chunk
    while b < n:
        out.add(b)
        b *= 2
    return sorted(x for x in out if x > 0)


def common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


class CacheModel:
    """
    The checkpoints an engine holds when it has dropped none: those of every prompt it has read. A request
    continues from the deepest of them inside the prefix it shares with such a prompt, strictly below its own
    length. This holds while nothing is evicted and no prompt has more than --ctx-checkpoints checkpoints that
    a later request of this check needs (the oldest turn ends go first); stage d, which evicts, uses it as an
    upper bound only.
    """

    def __init__(self, chunk: int):
        self.chunk = chunk
        self.prompts: List[List[int]] = []

    def expected(self, prompt: List[int]) -> int:
        best = 0
        for seen in self.prompts:
            shared = common_prefix(seen, prompt)
            for b in checkpoint_boundaries(len(seen), self.chunk):
                if best < b <= shared and b < len(prompt):
                    best = b
        return best

    def read(self, prompt: List[int]) -> None:
        self.prompts.append(prompt)


# ----------------------------------------------------------------------------
# Engines and memory
# ----------------------------------------------------------------------------

def start_engine(args: argparse.Namespace, binary: str, slots: int, ctx: int, cache_ram: Optional[int]) -> "serve.EngineWorker":
    """Start `binary`; `cache_ram` None leaves the cache flags out (a build that does not know them)."""
    cmd, sampling = sgc.engine_cmd(args, binary, slots, ctx)
    if cache_ram is not None:
        cmd += ["--cache-ram", str(cache_ram)]
        if cache_ram > 0:
            cmd += ["--ctx-checkpoints", str(args.ctx_checkpoints)]
    return serve.EngineWorker(cmd, default_mode="hybrid", sampling_enabled=sampling, max_queue=64, queue_timeout=1800.0)


def engine_vram_mib(pid: Optional[int]) -> Optional[int]:
    """VRAM held by the engine process; where nvidia-smi lists no processes (containers), VRAM in use on its GPU."""
    def smi(*query: str) -> str:
        return subprocess.check_output(["nvidia-smi", *query, "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL)

    try:
        rows = [line.split(",") for line in smi("--query-compute-apps=pid,used_memory").splitlines() if "," in line]
        used = [int(mem) for p, mem in rows if int(p) == pid]
        if used:
            return sum(used)
    except Exception:
        pass
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if gpu.isdigit():
        try:
            return int(smi("-i", gpu, "--query-gpu=memory.used").split()[0])
        except Exception:
            return None
    return sgc.gpu_memory_used_mib()


def proc_field_mib(path: str, field: str) -> Optional[float]:
    """A `Field:  N kB` line of a /proc file, in MiB (None where /proc has no such file)."""
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except (OSError, ValueError, IndexError):
        pass
    return None


def memory_sample(worker: "serve.EngineWorker") -> Dict[str, Optional[float]]:
    pid = worker.proc.pid if worker.proc is not None else None
    return {
        "vram_mib": engine_vram_mib(pid),
        "rss_mib": proc_field_mib(f"/proc/{pid}/status", "VmRSS"),
        "host_available_mib": proc_field_mib("/proc/meminfo", "MemAvailable"),  # whole host, other processes included
    }


# ----------------------------------------------------------------------------
# Requests
# ----------------------------------------------------------------------------

class Run:
    """The prompts of this check and the reference reply to each, by case name."""

    def __init__(self, args: argparse.Namespace, tok: Any, stop_ids: List[int], chunk: int = 0):
        self.args = args
        self.tok = tok
        self.stop_ids = stop_ids
        self.chunk = chunk
        self.cases: Dict[str, sgc.Case] = {}
        self.refs: Dict[str, Dict[str, Any]] = {}

    @property
    def prompt_tokens(self) -> int:
        """Size of the parity and eviction prompts: --prompt-tokens, or what it takes to pass a chunk boundary."""
        return max(self.args.prompt_tokens, self.chunk + self.chunk // 2)

    def add(self, name: str, prompt: List[int], max_new: int, mode: str = "hybrid", temperature: float = 0.0, seed: int = 0) -> sgc.Case:
        self.cases[name] = sgc.Case(name, prompt, max_new, mode, temperature, seed)
        return self.cases[name]

    def reference(self, worker: "serve.EngineWorker", name: str) -> Dict[str, Any]:
        self.refs[name] = sgc.run_case(worker, self.cases[name], self.stop_ids)
        return self.refs[name]

    def reference_conversation(self, worker: "serve.EngineWorker", name: str, system: str, questions: Sequence[str],
                               max_new: int) -> List[Tuple[str, Optional[str]]]:
        """Answer a conversation turn by turn; each later prompt holds the replies before it. Returns its turns."""
        turns: List[Tuple[str, Optional[str]]] = []
        for k, question in enumerate(questions):
            case = self.add(f"{name}/turn{k + 1}", render_chat(self.tok, system, turns + [(question, None)]), max_new)
            res = self.reference(worker, case.name)
            if res.get("error"):
                break
            turns.append((question, self.tok.decode(res["tokens"], skip_special_tokens=True)))
        return turns


def judge(run: Run, model: CacheModel, case: sgc.Case, res: Dict[str, Any], expected: int, kind: str, exact: bool) -> Dict[str, Any]:
    """One request on a caching engine against its reference: same tokens, and continued from where expected."""
    ref = run.refs.get(case.name)
    if ref is None:
        return {"name": case.name, "kind": kind, "match": False, "cached_ok": False, "error": "no reference reply for this prompt"}
    row = sgc.compare(ref, res)
    engine = res.get("engine") or {}
    cached = engine.get("cached_tokens")
    row.update(
        kind=kind, prompt_tokens=len(case.prompt), cached_tokens=cached, expected_cached_tokens=expected,
        ttft_s=sgc.timing(res).get("ttft_s"), cold_ttft_s=sgc.timing(ref).get("ttft_s"),
        prefill_tps=engine.get("prefill_tps"), decode_tps=engine.get("decode_tps"), avg_accept=engine.get("avg_accept"),
        cold_avg_accept=(ref.get("engine") or {}).get("avg_accept"),
    )
    if cached is None:
        row["cached_ok"] = False  # the engine reported no cached tokens at all
    elif exact:
        row["cached_ok"] = cached == expected
    else:
        row["cached_ok"] = 0 <= cached <= expected and cached % model.chunk == 0
    if not res.get("error"):
        model.read(case.prompt)
    return row


def missing(name: str, kind: str) -> Dict[str, Any]:
    return {"name": name, "kind": kind, "match": False, "cached_ok": False, "error": "the reference run did not get to this prompt"}


def cached_request(run: Run, worker: "serve.EngineWorker", model: CacheModel, name: str, kind: str, exact: bool = True) -> Dict[str, Any]:
    case = run.cases.get(name)
    if case is None:
        return missing(name, kind)
    expected = model.expected(case.prompt)
    return judge(run, model, case, sgc.run_case(worker, case, run.stop_ids), expected, kind, exact)


def cached_group(run: Run, worker: "serve.EngineWorker", model: CacheModel, names: Sequence[str], kind: str) -> List[Dict[str, Any]]:
    """The named requests at the same time. Their prompts must not share a prefix the engine has not read yet."""
    cases = [run.cases[n] for n in names if n in run.cases]
    expected = [model.expected(c.prompt) for c in cases]
    results = sgc.run_group(worker, cases, run.stop_ids)
    rows = [judge(run, model, c, r, e, kind, True) for c, r, e in zip(cases, results, expected)]
    return rows + [missing(n, kind) for n in names if n not in run.cases]


def rows_ok(rows: Sequence[Dict[str, Any]]) -> bool:
    return bool(rows) and all(r.get("match") and r.get("cached_ok") for r in rows)


def ratio(a: Optional[float], b: Optional[float]) -> Optional[float]:
    return round(a / b, 3) if a and b else None


# ----------------------------------------------------------------------------
# Prompt plan and reference runs
# ----------------------------------------------------------------------------

def split_sizes(args: argparse.Namespace, sizes: Sequence[int]) -> Tuple[List[int], List[int], List[int]]:
    """Prompt sizes for the --slots engine, for the --slots 1 engine with --long-ctx, and those that fit neither."""
    main = [s for s in sizes if s + CTX_HEADROOM <= args.slot_ctx]
    long_ = [s for s in sizes if s not in main and s + CTX_HEADROOM <= args.long_ctx]
    return main, long_, [s for s in sizes if s not in main and s not in long_]


def reference_main(run: Run, worker: "serve.EngineWorker", stages: set, main_sizes: Sequence[int]) -> None:
    """Reference replies of everything that runs on the --slots engine."""
    args, tok = run.args, run.tok
    if "b" in stages:
        system = sized_system(tok, 300, run.prompt_tokens, sgc.QUESTIONS[0], run.chunk)
        turns = run.reference_conversation(worker, "chat", system, [sgc.QUESTIONS[0]] + FOLLOW_UPS, args.parity_tokens)
        first = run.cases["chat/turn1"].prompt
        variants = [("nospec", "nospec", 0.0, 0), ("dflash2", "dflash2", 0.0, 0)]
        if worker.sampling_enabled:
            variants.append(("seed31", "hybrid", 0.7, 31))
        for label, mode, temperature, seed in variants:
            run.add(f"chat/turn1/{label}", first, args.parity_tokens, mode, temperature, seed)
            run.reference(worker, f"chat/turn1/{label}")
        if len(turns) >= 2:
            # A client that sends the first reply back changed (reasoning dropped, text edited): the prompt
            # leaves the cached one inside that reply.
            reply = turns[0][1] or ""
            rewritten = [(turns[0][0], reply[:len(reply) // 2] + " (shortened by the client)"), (turns[1][0], None)]
            run.add("chat/turn2_rewritten", render_chat(tok, system, rewritten), args.parity_tokens)
            run.reference(worker, "chat/turn2_rewritten")
        run.add("shared/turn1", render_chat(tok, system, [(sgc.QUESTIONS[1], None)]), args.parity_tokens)
        run.reference(worker, "shared/turn1")
        for name, seed, size in [("other", 301, run.prompt_tokens), ("new", 320, run.prompt_tokens)] + \
                                [(f"filler{i}", 310 + i, 1000) for i in range(worker.slots)]:
            question = sgc.QUESTIONS[seed % len(sgc.QUESTIONS)]
            run.add(f"{name}/turn1", render_chat(tok, sized_system(tok, seed, size, question, run.chunk), [(question, None)]), args.parity_tokens)
            run.reference(worker, f"{name}/turn1")
        edge_q = sgc.QUESTIONS[2 % len(sgc.QUESTIONS)]
        edge_system = sized_system(tok, 330, run.prompt_tokens, edge_q, run.chunk, at_most=1500)
        edge_turns = run.reference_conversation(worker, "edge", edge_system, [edge_q], args.parity_tokens)
        if edge_turns:
            base = last_boundary(len(run.cases["edge/turn1"].prompt), run.chunk)
            ids = padded_turn(tok, edge_system, edge_turns, FOLLOW_UPS[0], base + Q8_EDGE[0] + 8, base + Q8_EDGE[1] - 8)
            if ids is not None:
                run.add("edge/turn2", ids, args.parity_tokens)
                run.reference(worker, "edge/turn2")
        # A prompt of several chunks, to cancel in the middle of its prefill
        size = max(run.prompt_tokens, 4 * run.chunk + run.chunk // 2)
        if size + CTX_HEADROOM <= worker.slot_ctx:
            question = sgc.QUESTIONS[3 % len(sgc.QUESTIONS)]
            run.add("cancel/turn1", render_chat(tok, sized_system(tok, 340, size, question, run.chunk), [(question, None)]), args.parity_tokens)
            run.reference(worker, "cancel/turn1")
    if "c" in stages:
        reference_ttft(run, worker, main_sizes, shared_for=main_sizes[:1])
    if "d" in stages:
        for i in range(args.evict_conversations):
            question = sgc.QUESTIONS[i % len(sgc.QUESTIONS)]
            system = sized_system(tok, 500 + i, run.prompt_tokens, question, run.chunk)
            run.reference_conversation(worker, f"evict{i}", system, [question, FOLLOW_UPS[0]], args.turn_tokens)


def reference_ttft(run: Run, worker: "serve.EngineWorker", sizes: Sequence[int], shared_for: Sequence[int] = ()) -> None:
    for size in sizes:
        question = sgc.QUESTIONS[size % len(sgc.QUESTIONS)]
        system = sized_system(run.tok, 1000 + size, size, question, run.chunk)
        run.reference_conversation(worker, f"ttft{size}", system, [question] + FOLLOW_UPS, run.args.turn_tokens)
        if size in shared_for:
            other = sgc.QUESTIONS[(size + 1) % len(sgc.QUESTIONS)]
            run.add(f"ttft{size}_shared/turn1", render_chat(run.tok, system, [(other, None)]), run.args.turn_tokens)
            run.reference(worker, f"ttft{size}_shared/turn1")


def baseline_cases(run: Run) -> List[sgc.Case]:
    """Short prompts in every decode mode, greedy and sampled, for the comparison with the `slots` build."""
    cases: List[sgc.Case] = []
    for i, question in enumerate(sgc.SHORT_QUESTIONS[:2]):
        ids = sgc.render(run.tok, None, question)
        for mode in ("hybrid", "dflash2", "nospec"):
            cases.append(sgc.Case(f"short{i}/{mode}/greedy", ids, run.args.parity_tokens, mode))
        cases.append(sgc.Case(f"short{i}/hybrid/seed{11 + i}", ids, run.args.parity_tokens, "hybrid", 0.7, 11 + i))
    ids = sgc.chat_prompt(run.tok, 100, run.args.prompt_tokens, sgc.QUESTIONS[0])
    cases.append(sgc.Case("chat/hybrid/greedy", ids, run.args.parity_tokens, "hybrid"))
    cases.append(sgc.Case("chat/hybrid/seed21", ids, run.args.parity_tokens, "hybrid", 0.7, 21))
    return cases


def run_alone(worker: "serve.EngineWorker", cases: Sequence[sgc.Case], stop_ids: List[int]) -> Dict[str, Dict[str, Any]]:
    usable = [c for c in cases if worker.sampling_enabled or c.temperature == 0]
    sgc.run_case(worker, usable[0], stop_ids)  # warm-up, not counted
    return {c.name: sgc.run_case(worker, c, stop_ids) for c in usable}


def compare_with_baseline(ours: Dict[str, Dict[str, Any]], baseline: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """`--cache-ram 0 --slots 1` of this build against the `slots` build: same tokens, same speed."""
    stage: Dict[str, Any] = {"cases": []}
    decode: List[float] = []
    prefill: List[float] = []
    for name, ref in baseline.items():
        if name not in ours:
            continue
        row = sgc.compare(ref, ours[name])
        for key, ratios in (("decode_tps", decode), ("prefill_tps", prefill)):
            base, new = (ref.get("engine") or {}).get(key) or 0.0, (ours[name].get("engine") or {}).get(key) or 0.0
            row[f"baseline_{key}"], row[f"cache_off_{key}"] = base, new
            # the prefill speed of a prompt of a few chunks is a few steps' latency, too noisy to compare
            if base > 0 and new > 0 and (key == "decode_tps" or ours[name]["prompt_tokens"] >= 1024):
                ratios.append(new / base)
        stage["cases"].append(row)
    stage["tokens_identical"] = bool(stage["cases"]) and all(c["match"] for c in stage["cases"])
    stage["decode_speed_ratio_mean"] = round(sum(decode) / len(decode), 4) if decode else None
    stage["prefill_speed_ratio_mean"] = round(sum(prefill) / len(prefill), 4) if prefill else None
    # Same code path with the cache off; 3% covers run-to-run noise of the engine's own timing.
    stage["speed_unchanged"] = bool(decode) and stage["decode_speed_ratio_mean"] >= 0.97 and (not prefill or stage["prefill_speed_ratio_mean"] >= 0.97)
    stage["pass"] = stage["tokens_identical"] and stage["speed_unchanged"]
    return stage


# ----------------------------------------------------------------------------
# Stages on a caching engine
def live_cache_status(worker: "serve.EngineWorker") -> Dict[str, Any]:
    """The cache counters as they are now; `cache_status()` alone gives those of the last finished request."""
    return worker.cache_status(worker.engine_stat(timeout=30.0))


# ----------------------------------------------------------------------------

def cancelled_then_reused(run: Run, worker: "serve.EngineWorker", model: CacheModel, name: str) -> Dict[str, Any]:
    """
    Cancel the request halfway to its cold TTFT, which is in the middle of its prefill, then send it again: the
    reference tokens, continued from a chunk boundary that the cancelled request had read up to.
    """
    kind = "again after a cancel mid-prefill"
    case, ref = run.cases.get(name), run.refs.get(name)
    if case is None or ref is None:
        return missing(name, kind)
    after_s = 0.5 * (sgc.timing(ref).get("ttft_s") or 0.0)
    cancelled: Dict[str, Any] = {}
    lease = worker.acquire()
    timer = threading.Timer(after_s, lease.cancel)
    try:
        timer.start()
        for event, payload in lease.stream_tokens(case.prompt, case.max_new, run.stop_ids, mode=case.mode,
                                                  temperature=0.0, top_p=1.0, top_k=0, seed=0):
            if event == "done":
                cancelled = dict(payload)
    except Exception as e:  # a failed request is a finding, not a crash of the check
        cancelled = {"error": f"{type(e).__name__}: {e}"}
    finally:
        timer.cancel()
        lease.release()
    row = judge(run, model, case, sgc.run_case(worker, case, run.stop_ids), last_boundary(len(case.prompt), run.chunk), kind, exact=False)
    row["cancelled_request"] = {"after_s": round(after_s, 3), **cancelled}
    # In the middle of prefill: the engine stopped it before its first token, and chunks it read were there for this request
    row["cancel_mid_prefill"] = (cancelled.get("status") == "cancelled" and cancelled.get("completion_tokens") == 0
                                 and (row.get("cached_tokens") or 0) > 0)
    return row


def stage_parity(run: Run, worker: "serve.EngineWorker", model: CacheModel) -> Dict[str, Any]:
    stage: Dict[str, Any] = {"cases": []}
    rows: List[Dict[str, Any]] = stage["cases"]

    def one(name: str, kind: str) -> None:
        rows.append(cached_request(run, worker, model, name, kind))

    one("chat/turn1", "miss")
    one("chat/turn1", "full hit")
    for label in ("nospec", "dflash2") + (("seed31",) if worker.sampling_enabled else ()):
        one(f"chat/turn1/{label}", f"full hit, {label}")
    one("chat/turn2", "next turn")
    one("chat/turn3", "next turn")
    one("chat/turn2_rewritten", "earlier reply rewritten")
    one("shared/turn1", "same system prompt, another user")
    one("other/turn1", "miss")
    one("edge/turn1", "miss")
    one("edge/turn2", f"{Q8_EDGE[0]}..{Q8_EDGE[1]} past its checkpoint")
    if "cancel/turn1" in run.cases:
        rows.append(cancelled_then_reused(run, worker, model, "cancel/turn1"))
        stage["cancel_mid_prefill"] = rows[-1].get("cancel_mid_prefill", False)
    else:
        stage["cancel_mid_prefill"] = None  # a prompt of four chunks does not fit --slot-ctx

    # Other prompts take every slot, so no slot holds the conversation's KV any more: its next request gets the
    # KV from host RAM. The engine counts a hit that found all its KV in a slot as a slot hit; this one must not be.
    rows.extend(cached_group(run, worker, model, [f"filler{i}/turn1" for i in range(worker.slots)], "miss, fills every slot"))
    before = live_cache_status(worker)
    one("chat/turn3", "KV restored from host RAM")
    after = live_cache_status(worker)
    if "hits" in before and "hits" in after:
        stage["ram_restore"] = {k: after[k] - before[k] for k in ("hits", "slot_hits")}
        stage["restored_from_ram"] = stage["ram_restore"] == {"hits": 1, "slot_hits": 0}
    else:
        stage["restored_from_ram"] = None  # the engine did not answer STAT

    if worker.slots >= 2:
        names = ["chat/turn2", "new/turn1", "shared/turn1", "chat/turn1/seed31" if worker.sampling_enabled else "chat/turn1"]
        switches = int(worker.engine_stat().get("switches", 0))
        rows.extend(cached_group(run, worker, model, names[:worker.slots], "while other slots run"))
        stage["slot_switches_during_group"] = int(worker.engine_stat().get("switches", 0)) - switches
        stage["time_sliced"] = stage["slot_switches_during_group"] > 0
    else:
        stage["time_sliced"] = None  # needs --slots 2 or more

    stage["tokens_identical"] = bool(rows) and all(r.get("match") for r in rows)
    stage["resumed_where_expected"] = bool(rows) and all(r.get("cached_ok") for r in rows)
    # Report only: after a hit the drafter's context is not bit-equal to a cold run's, so it may draft differently
    diffs = [abs(r["avg_accept"] - r["cold_avg_accept"]) for r in rows
             if r.get("avg_accept") is not None and r.get("cold_avg_accept") is not None]
    stage["draft_acceptance"] = {"requests": len(diffs), "differing": sum(d > 0 for d in diffs),
                                 "max_abs_diff": round(max(diffs), 3) if diffs else None}
    stage["pass"] = (stage["tokens_identical"] and stage["resumed_where_expected"] and stage["cancel_mid_prefill"] is not False
                     and stage["restored_from_ram"] is not False and stage["time_sliced"] is not False)
    return stage


def stage_ttft(run: Run, worker: "serve.EngineWorker", model: CacheModel, sizes: Sequence[int], stage: Dict[str, Any]) -> None:
    args = run.args
    for size in sizes:
        rows = [cached_request(run, worker, model, f"ttft{size}/turn{k}", "miss" if k == 1 else "next turn") for k in (1, 2, 3)]
        first = rows[0]
        n_first = first.get("prompt_tokens") or size
        need = args.min_speedup_long if n_first >= LONG_PROMPT else args.min_speedup
        for row in rows[1:]:
            row["speedup_vs_turn1"] = ratio(first.get("ttft_s"), row.get("ttft_s"))
            row["speedup_vs_cold"] = ratio(row.get("cold_ttft_s"), row.get("ttft_s"))
            # A turn resumes at a prefill chunk boundary (2048 tokens on a 24 GB card), so how much sooner it
            # can answer is bounded by the tokens it still reads: the bar is `need`, or 0.6 of that bound
            # where the chunk size puts the bound itself below `need`.
            to_read = max(1, (row.get("prompt_tokens") or 0) - (row.get("expected_cached_tokens") or 0))
            row["min_speedup_required"] = round(min(need, 0.6 * n_first / to_read), 2)
        entry: Dict[str, Any] = {
            "target_prompt_tokens": size, "slots": worker.slots, "turns": rows, "min_speedup_required": need,
            # what a miss pays for writing its checkpoints and KV to host RAM: turn 1 here against turn 1
            # with --cache-ram 0
            "miss_slowdown": ratio(first.get("ttft_s"), first.get("cold_ttft_s")),
        }
        entry["turns_faster"] = all((r.get("speedup_vs_turn1") or 0.0) >= r["min_speedup_required"] for r in rows[1:])
        miss, cold = first.get("ttft_s"), first.get("cold_ttft_s")
        entry["miss_not_slower"] = bool(miss and cold) and miss <= cold * args.max_miss_slowdown + args.miss_slack_s
        entry["pass"] = rows_ok(rows) and entry["turns_faster"] and entry["miss_not_slower"]
        stage["sizes"].append(entry)

        name = f"ttft{size}_shared/turn1"
        if name in run.cases:
            row = cached_request(run, worker, model, name, "same system prompt, another user")
            row["speedup_vs_cold"] = ratio(row.get("cold_ttft_s"), row.get("ttft_s"))
            row["min_speedup_required"] = args.min_speedup_shared
            row["pass"] = (bool(row.get("match")) and bool(row.get("cached_ok")) and (row.get("cached_tokens") or 0) >= run.chunk
                           and (row["speedup_vs_cold"] or 0.0) >= args.min_speedup_shared)
            stage["shared_system_prompt"] = row


def stage_eviction(run: Run, worker: "serve.EngineWorker", model: CacheModel) -> Dict[str, Any]:
    stage: Dict[str, Any] = {"cases": [], "cache_ram_mib": worker.cache_ram}
    rows: List[Dict[str, Any]] = stage["cases"]
    status: Dict[str, Any] = {}
    peak = 0

    def one(name: str, kind: str) -> None:
        nonlocal status, peak
        rows.append(cached_request(run, worker, model, name, kind, exact=False))  # with evictions the model is an upper bound
        status = live_cache_status(worker)
        peak = max(peak, int(status.get("ram_bytes", 0)))

    n = run.args.evict_conversations
    for i in range(n):
        one(f"evict{i}/turn1", "miss")
        one(f"evict{i}/turn2", "next turn")
    one(f"evict{n - 1}/turn2", "newest conversation again")
    one("evict0/turn2", "oldest conversation again")

    stage["status"] = status
    stage["peak_ram_mib"] = round(peak / 1048576.0, 1)
    stage["evictions"] = status.get("evictions")
    stage["evicted"] = (status.get("evictions") or 0) > 0
    # the engine's own budget: lower than --small-cache-ram if it could not pin that much
    stage["within_budget"] = "ram_mib" in status and peak <= int(status["ram_mib"]) * 1048576
    # a turn sent right after the one before it finds that turn's checkpoint, however small the budget
    recent = [r for r in rows if r["kind"] in ("next turn", "newest conversation again")]
    stage["recent_turns_hit"] = bool(recent) and all((r.get("cached_tokens") or 0) > 0 for r in recent)
    stage["pass"] = rows_ok(rows) and stage["evicted"] and stage["within_budget"] and stage["recent_turns_hit"]
    return stage


def stage_memory(args: argparse.Namespace, reference: Dict[str, Any], cached: Dict[str, Any]) -> Dict[str, Any]:
    """`reference` / `cached`: memory samples at `start` (after the warm-up request) and `end` of each engine's run."""
    stage: Dict[str, Any] = {"cache_off": reference, "cache_on": cached, "vram_tolerance_mib": args.vram_tolerance_mib}
    status = cached.get("status") or {}

    def grew(samples: Dict[str, Any], key: str) -> Optional[float]:
        a, b = (samples.get("start") or {}).get(key), (samples.get("end") or {}).get(key)
        return round(b - a, 1) if a is not None and b is not None else None

    on, off = grew(cached, "vram_mib"), grew(reference, "vram_mib")
    stage["vram_growth_cache_on_mib"], stage["vram_growth_cache_off_mib"] = on, off
    end_on, end_off = (cached.get("end") or {}).get("vram_mib"), (reference.get("end") or {}).get("vram_mib")
    if on is None or off is None or end_on is None or end_off is None:
        stage["vram_unchanged"] = None  # nvidia-smi gave no numbers
    else:
        # the engine with the cache holds no more VRAM than the one without, at the end and in growth over its run
        stage["vram_end_difference_mib"] = round(end_on - end_off, 1)
        stage["vram_unchanged"] = on - off <= args.vram_tolerance_mib and end_on - end_off <= args.vram_tolerance_mib
    stage["cache_ram_mib"] = round(int(status.get("ram_bytes", 0)) / 1048576.0, 1) if "ram_bytes" in status else None
    stage["cache_within_budget"] = None if "ram_bytes" not in status else int(status["ram_bytes"]) <= int(status["ram_mib"]) * 1048576
    # Pinned memory may or may not count as the process's RSS; either way the process must not grow by more
    # than the cache budget plus slack. The whole host's available memory is reported, not judged.
    rss = grew(cached, "rss_mib")
    stage["rss_growth_mib"] = rss
    stage["host_available_drop_mib"] = None if grew(cached, "host_available_mib") is None else -grew(cached, "host_available_mib")
    stage["rss_within_budget"] = None if rss is None or "ram_mib" not in status else rss <= int(status["ram_mib"]) + args.ram_slack_mib
    checks = [stage["vram_unchanged"], stage["cache_within_budget"], stage["rss_within_budget"]]
    stage["pass"] = None if all(c is None for c in checks) else all(c is not False for c in checks)
    return stage


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------

def summarize(report: Dict[str, Any]) -> List[str]:
    def mark(v: Optional[bool]) -> str:
        return "PASS" if v else ("SKIP" if v is None else "FAIL")

    def request_line(r: Dict[str, Any]) -> str:
        line = (f"      {r['name']:<26} {r.get('kind', ''):<34} tokens {'same' if r.get('match') else 'DIFFER'}, "
                f"cached {r.get('cached_tokens')}/{r.get('prompt_tokens')} (expected {r.get('expected_cached_tokens')}), TTFT {r.get('ttft_s')} s")
        if r.get("speedup_vs_turn1") is not None:
            line += f", {r['speedup_vs_turn1']}x turn 1 (needs {r.get('min_speedup_required')}x)"
        if r.get("avg_accept") is not None and r.get("cold_avg_accept") is not None and r["avg_accept"] != r["cold_avg_accept"]:
            line += f", accept {r['avg_accept']} (cold {r['cold_avg_accept']})"
        if r.get("error"):
            line += f", ERROR {r['error']}"
        return line

    lines: List[str] = []
    for label, error in (report.get("engine_start_errors") or {}).items():
        lines.append(f"engine did not start ({label}): {error}")
    ref = report.get("reference")
    if ref:
        lines.append(f"[ref] --cache-ram 0 answers every prompt, with the protocol of a build without cache: {mark(ref['pass'])}"
                     f" ({ref['requests']} requests, {len(ref['errors'])} failed)")
    base = report.get("cache_off_vs_baseline")
    if base:
        lines.append(f"[ref] --cache-ram 0 --slots 1 vs baseline build: {mark(base['pass'])}" + (
            f" ({base['skipped']})" if base.get("skipped") else
            f" (tokens identical={base['tokens_identical']}, decode speed x{base['decode_speed_ratio_mean']}, prefill speed x{base['prefill_speed_ratio_mean']})"))
    b = report.get("b_parity")
    if b:
        lines.append(f"[b] parity with --cache-ram 0: {mark(b['pass'])} (tokens identical={b['tokens_identical']}, "
                     f"resumed where expected={b['resumed_where_expected']}, restored from RAM={b['restored_from_ram']}, "
                     f"time-sliced={b['time_sliced']}, cancel mid-prefill={b['cancel_mid_prefill']})")
        acc = b["draft_acceptance"]
        lines.append(f"    draft acceptance against --cache-ram 0 (report only): {acc['differing']} of {acc['requests']} requests differ, "
                     f"largest difference {acc['max_abs_diff']}")
        lines.extend(request_line(r) for r in b["cases"])
    c = report.get("c_ttft")
    if c:
        lines.append(f"[c] TTFT of later turns: {mark(c['pass'])}")
        for entry in c["sizes"]:
            lines.append(f"    ~{entry['target_prompt_tokens']} tokens, --slots {entry['slots']}: {mark(entry['pass'])} "
                         f"(bar {entry['min_speedup_required']}x turn 1, less where a turn still reads more; a miss takes x{entry['miss_slowdown']} of --cache-ram 0)")
            lines.extend(request_line(r) for r in entry["turns"])
        for size in c.get("do_not_fit", []):
            lines.append(f"    ~{size} tokens: FAIL, fits neither --slot-ctx nor --long-ctx")
        shared = c.get("shared_system_prompt")
        if shared:
            lines.append(f"    new user, same system prompt: {mark(shared['pass'])} (x{shared['speedup_vs_cold']} of its cold TTFT {shared.get('cold_ttft_s')} s, "
                         f"needs {shared['min_speedup_required']}x)")
            lines.append(request_line(shared))
    d = report.get("d_eviction")
    if d:
        lines.append(f"[d] eviction with --cache-ram {d.get('cache_ram_mib')}: {mark(d['pass'])} (evictions={d.get('evictions')}, "
                     f"peak {d.get('peak_ram_mib')} MiB, within budget={d.get('within_budget')}, recent turns hit={d.get('recent_turns_hit')})")
        lines.extend(request_line(r) for r in d["cases"] if not (r.get("match") and r.get("cached_ok")))
    e = report.get("e_memory")
    if e:
        lines.append(f"[e] memory: {mark(e['pass'])} (VRAM growth over the run: cache on {e.get('vram_growth_cache_on_mib')} MiB, "
                     f"cache off {e.get('vram_growth_cache_off_mib')} MiB; cache holds {e.get('cache_ram_mib')} MiB of host RAM, "
                     f"RSS grew {e.get('rss_growth_mib')} MiB, host available fell {e.get('host_available_drop_mib')} MiB)")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default=str(sgc.REPO_ROOT / "qwen4_fast_iq"), help="Engine binary built from this branch")
    ap.add_argument("--baseline-engine", default=None, help="Engine binary built from `slots`; omit to skip that comparison")
    ap.add_argument("--models-dir", default=str(Path.home() / ".qwen4_fast" / "models"))
    ap.add_argument("--track", default="ud_iq4_xs", choices=["ud_iq4_xs", "iq3_xxs"])
    ap.add_argument("--kv", default="int8", choices=["bf16", "int8", "int4"], help="KV precision of every engine started here")
    ap.add_argument("--slots", type=int, default=4, help="Slots of the engine under test")
    ap.add_argument("--slot-ctx", type=int, default=32768, help="Per-slot context of the engine under test")
    ap.add_argument("--long-ctx", type=int, default=131072, help="Context of the --slots 1 engine that reads the prompts beyond --slot-ctx")
    ap.add_argument("--cache-ram", type=int, default=6144, help="Cache budget in MiB of the engine under test")
    ap.add_argument("--ctx-checkpoints", type=int, default=8)
    ap.add_argument("--small-cache-ram", type=int, default=512, help="Cache budget in MiB of the eviction stage")
    ap.add_argument("--evict-conversations", type=int, default=10, help="Conversations of the eviction stage, two turns each")
    ap.add_argument("--sizes", default="3000,30000,120000", help="Prompt sizes of the TTFT stage")
    ap.add_argument("--prompt-tokens", type=int, default=3000, help="Prompt size of the parity and eviction conversations")
    ap.add_argument("--parity-tokens", type=int, default=200, help="Output tokens per parity request")
    ap.add_argument("--turn-tokens", type=int, default=96, help="Output tokens per turn of the TTFT and eviction conversations")
    ap.add_argument("--min-speedup", type=float, default=2.0,
                    help="Turns 2 and 3 reach their first token this many times sooner than turn 1, or 0.6 x (turn 1 tokens / tokens the turn still reads) where that is less")
    ap.add_argument("--min-speedup-long", type=float, default=10.0, help=f"The same for prompts of {LONG_PROMPT} tokens and more")
    ap.add_argument("--min-speedup-shared", type=float, default=1.3, help="A new user with a cached system prompt, against the same prompt with --cache-ram 0")
    ap.add_argument("--max-miss-slowdown", type=float, default=1.25, help="TTFT of a miss against the same prompt with --cache-ram 0 ...")
    ap.add_argument("--miss-slack-s", type=float, default=0.2, help="... plus this many seconds")
    ap.add_argument("--vram-tolerance-mib", type=int, default=64, help="VRAM the engine with the cache may hold beyond the one without")
    ap.add_argument("--ram-slack-mib", type=int, default=1024, help="RSS the engine may gain beyond its cache budget")
    ap.add_argument("--stages", default="b,c,d,e")
    ap.add_argument("--request-timeout", type=float, default=900.0, help="Seconds before a request without a result is cancelled and counted as failed")
    ap.add_argument("--out", default="cache_gpu_check.json")
    args = ap.parse_args()
    sgc.REQUEST_TIMEOUT_S = args.request_timeout

    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    sizes = [int(x) for x in args.sizes.split(",") if x.strip()] if "c" in stages else []
    main_sizes, long_sizes, no_fit = split_sizes(args, sizes)
    if not Path(args.engine).is_file():
        sys.exit(f"ERROR: engine binary not found: {args.engine}")
    if args.prompt_tokens + CTX_HEADROOM > args.slot_ctx:
        sys.exit(f"ERROR: --prompt-tokens {args.prompt_tokens} needs --slot-ctx {args.prompt_tokens + CTX_HEADROOM} or more")
    if "e" in stages and not ("b" in stages or main_sizes):
        sys.exit("ERROR: stage e measures the engine while stage b or c runs on it; add one of them")

    tok = serve.load_qwen4_tokenizer(Path(args.models_dir).expanduser() / "tokenizer-compat")
    stop_ids = [tid if tid >= 0 else fallback for tid, fallback in (
        (tok.convert_tokens_to_ids("<|im_end|>"), serve.STOP_TOKEN_IM_END),
        (tok.convert_tokens_to_ids("<|endoftext|>"), serve.STOP_TOKEN_EOS),
    )]
    run = Run(args, tok, stop_ids)
    warm_up = sgc.Case("warm-up", sgc.render(tok, None, sgc.SHORT_QUESTIONS[0]), 16)  # shorter than a chunk: leaves nothing cached

    report: Dict[str, Any] = {
        "engine": args.engine, "baseline_engine": args.baseline_engine, "track": args.track, "kv": args.kv,
        "slots": args.slots, "slot_ctx": args.slot_ctx, "long_ctx": args.long_ctx, "cache_ram": args.cache_ram,
        "ctx_checkpoints": args.ctx_checkpoints, "small_cache_ram": args.small_cache_ram,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    plain: List[bool] = []            # each --cache-ram 0 engine: READY and DONE as a build without cache
    memory: Dict[str, Dict[str, Any]] = {"reference": {}, "cached": {}}

    def with_engine(label: str, binary: str, slots: int, ctx: int, cache_ram: Optional[int],
                    body: Callable[["serve.EngineWorker"], None]) -> None:
        try:
            worker = start_engine(args, binary, slots, ctx, cache_ram)
        except RuntimeError as e:
            report.setdefault("engine_start_errors", {})[label] = f"{e} (see the engine's ERROR lines above)"
            return
        try:
            if worker.prefill_chunk <= 0:
                report.setdefault("engine_start_errors", {})[label] = "the engine did not print its prefill chunk (pf_chunk=N) at startup"
                return
            run.chunk = worker.prefill_chunk  # prompts are sized by it, and the cache keeps state on its multiples
            report.setdefault("prefill_chunk", {})[label] = run.chunk
            sgc.run_case(worker, warm_up, stop_ids)
            body(worker)
        finally:
            worker.stop()

    def caching(body: Callable[["serve.EngineWorker", CacheModel], None]) -> Callable[["serve.EngineWorker"], None]:
        def start(worker: "serve.EngineWorker") -> None:
            report.setdefault("cache_geometry", worker.cache_report)
            if worker.cache_ram <= 0:
                report.setdefault("engine_start_errors", {})["cache"] = "the engine started without a prompt cache (see its [cache] line above)"
                return
            body(worker, CacheModel(run.chunk))
        return start

    # ---- reference: --cache-ram 0 --------------------------------------------------------------------
    def ref_main(worker: "serve.EngineWorker") -> None:
        memory["reference"]["start"] = memory_sample(worker)
        reference_main(run, worker, stages, main_sizes)
        memory["reference"]["end"] = memory_sample(worker)
        plain.append(worker.cache_ram == 0)

    ours_alone: Dict[str, Dict[str, Any]] = {}

    def ref_long(worker: "serve.EngineWorker") -> None:
        reference_ttft(run, worker, long_sizes)
        if args.baseline_engine:
            ours_alone.update(run_alone(worker, baseline_cases(run), stop_ids))
        plain.append(worker.cache_ram == 0)

    if stages & {"b", "d"} or main_sizes:
        with_engine("reference", args.engine, args.slots, args.slot_ctx, 0, ref_main)
    if long_sizes or args.baseline_engine:
        with_engine("reference, --slots 1", args.engine, 1, args.long_ctx, 0, ref_long)
    failed = sorted(name for name, res in run.refs.items() if res.get("error"))
    report["reference"] = {
        "requests": len(run.refs), "errors": failed,
        "protocol_without_cache": bool(plain) and all(plain) and not any("cached_tokens" in (r.get("engine") or {}) for r in run.refs.values()),
    }
    report["reference"]["pass"] = bool(run.refs) and not failed and report["reference"]["protocol_without_cache"]

    if args.baseline_engine:
        theirs: Dict[str, Dict[str, Any]] = {}
        with_engine("baseline", args.baseline_engine, 1, args.long_ctx, None,
                    lambda worker: theirs.update(run_alone(worker, baseline_cases(run), stop_ids)))
        report["cache_off_vs_baseline"] = compare_with_baseline(ours_alone, theirs)
    else:
        report["cache_off_vs_baseline"] = {"skipped": "no --baseline-engine given", "pass": None}

    # ---- the engine under test ------------------------------------------------------------------------
    ttft: Dict[str, Any] = {"sizes": [], "do_not_fit": no_fit}

    def cached_main(worker: "serve.EngineWorker", model: CacheModel) -> None:
        memory["cached"]["start"] = memory_sample(worker)
        if "b" in stages:
            report["b_parity"] = stage_parity(run, worker, model)
        stage_ttft(run, worker, model, main_sizes, ttft)
        memory["cached"]["end"] = memory_sample(worker)
        memory["cached"]["status"] = live_cache_status(worker)

    if "b" in stages or main_sizes:
        with_engine("cache", args.engine, args.slots, args.slot_ctx, args.cache_ram, caching(cached_main))
    if long_sizes:
        with_engine("cache, --slots 1", args.engine, 1, args.long_ctx, args.cache_ram,
                    caching(lambda worker, model: stage_ttft(run, worker, model, long_sizes, ttft)))
    if "c" in stages:
        shared = ttft.get("shared_system_prompt")
        ttft["pass"] = (bool(ttft["sizes"]) and len(ttft["sizes"]) == len(sizes) and all(e["pass"] for e in ttft["sizes"])
                        and (shared is None or shared["pass"]))
        report["c_ttft"] = ttft
    if "d" in stages:
        with_engine("cache, small budget", args.engine, args.slots, args.slot_ctx, args.small_cache_ram,
                    caching(lambda worker, model: report.update(d_eviction=stage_eviction(run, worker, model))))
    if "e" in stages and memory["cached"].get("end"):
        report["e_memory"] = stage_memory(args, memory["reference"], memory["cached"])

    wanted = {"b": "b_parity", "c": "c_ttft", "d": "d_eviction", "e": "e_memory"}
    report["stages_missing"] = sorted(key for stage, key in wanted.items() if stage in stages and key not in report)
    checks = [v.get("pass") for v in report.values() if isinstance(v, dict) and "pass" in v]
    report["all_passed"] = (bool(checks) and all(p is not False for p in checks)
                            and "engine_start_errors" not in report and not report["stages_missing"])
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== prompt cache GPU check ===")
    for line in summarize(report):
        print(line)
    if report["stages_missing"]:
        print(f"stages that did not run: {', '.join(report['stages_missing'])}")
    print(f"{'ALL PASSED' if report['all_passed'] else 'FAILED'} — full report: {args.out}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
