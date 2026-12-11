#!/usr/bin/env python3
"""
GPU validation of parallel slots in `qwen4_fast_iq` (run on the target GPU; needs the model files).

Stages:
  a  `--slots 1` build vs a baseline build (binary from `main`): same tokens, same speed
  b  every request served together with others (2 and 4 at once) returns the tokens it returns alone; every
     group whose requests really ran at the same time must show slot switches, and one pass switches after
     every step (--slot-quantum-steps 1) and must park a session between two prefill chunks.
     `--stages b --concurrency 2` reruns just this at one level
  c  decode tok/s per request and in aggregate at 1 / 2 / 4 concurrent chat-like requests
  d  time to first token under load, and a long prefill not stalling a running stream
  e  VRAM report and expert residency (also for the extra --vram-ctx sizes)
  f  CANCEL frees a slot at once and leaves the other requests intact

Example:
  python3 tools/slots_gpu_check.py --baseline-engine /path/to/qwen4_fast_iq.main --out slots_gpu_check.json

Writes a JSON report (--out) and prints a summary; exit code 0 only if every check passed.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import serve  # noqa: E402

NOUNS = ["cable", "adapter", "keyboard", "monitor", "router", "battery", "charger", "speaker", "camera", "sensor",
         "bracket", "panel", "filter", "valve", "module", "controller", "antenna", "switch", "relay", "housing"]
ADJECTIVES = ["compact", "rugged", "wireless", "modular", "silent", "portable", "industrial", "low-power", "sealed", "braided"]
NOTES = [
    "ships within two working days from the central warehouse",
    "carries a twelve month replacement warranty",
    "is discounted by ten percent for orders above twenty units",
    "needs the matching mounting kit, sold separately",
    "was restocked this week after a supplier delay",
    "cannot be returned once the seal is opened",
    "is the most requested item among repeat customers",
    "comes with a printed quick start guide in three languages",
]
QUESTIONS = [
    "Summarise the pricing and warranty rules in this knowledge base in about 250 words, then list the five cheapest items.",
    "A customer wants 25 units of three different items for a small office. Recommend a bundle and explain the costs step by step.",
    "Write a polite reply to a customer whose order was delayed, citing the relevant stock and shipping notes from the knowledge base.",
    "Compare the wireless and the industrial items: which sell best, which have return limits, and what would you promote this month?",
]
SHORT_QUESTIONS = [
    "Explain in a few sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number, with a short docstring.",
    "List three practical tips for writing clear commit messages.",
]


def to_ids(encoded: Any) -> List[int]:
    if hasattr(encoded, "keys"):
        encoded = encoded["input_ids"]
    return [int(x) for x in encoded]


def render(tok: Any, system: Optional[str], user: str) -> List[int]:
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return to_ids(tok.apply_chat_template(messages, tools=None, add_generation_prompt=True, tokenize=True, enable_thinking=False))


def knowledge_base(seed: int, items: int) -> str:
    rng = random.Random(seed)
    lines = [f"You are the support assistant of shop #{seed}. Answer only from this knowledge base.", ""]
    for i in range(items):
        lines.append(
            f"- SKU {seed}-{i:04d}: {rng.choice(ADJECTIVES)} {rng.choice(NOUNS)}, price {rng.randrange(15, 990) * 1000} VND, "
            f"stock {rng.randrange(0, 400)}; it {rng.choice(NOTES)}."
        )
    return "\n".join(lines)


def chat_prompt(tok: Any, seed: int, target_tokens: int, question: str) -> List[int]:
    """A chat prompt of about `target_tokens` tokens: a seeded knowledge base as system message plus a question."""
    per_item = (len(render(tok, knowledge_base(seed, 60), question)) - len(render(tok, knowledge_base(seed, 20), question))) / 40.0
    items = max(1, int(target_tokens / per_item))
    ids = render(tok, knowledge_base(seed, items), question)
    while len(ids) > target_tokens and items > 1:
        items -= max(1, int((len(ids) - target_tokens) / per_item))
        ids = render(tok, knowledge_base(seed, items), question)
    return ids


def gpu_memory_used_mib() -> Optional[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL)
        return max(int(x) for x in out.split())
    except Exception:
        return None


def engine_cmd(args: argparse.Namespace, binary: str, slots: int, ctx: int, quantum_steps: int = 0) -> Tuple[List[str], bool]:
    """Engine command line as serve.py builds it, for `binary`; and whether that binary samples (GEN_S)."""
    cmd, _desc = serve.build_default_engine_cmd(
        repo_root=REPO_ROOT, models_dir=Path(args.models_dir).expanduser(), track=args.track, prec_flag="--fp6",
        max_seq=ctx, kv_mode=args.kv, expert_profile=None, slots=slots, slot_ctx=ctx if slots > 1 else None,
    )
    cmd[0] = binary
    if quantum_steps > 0:
        cmd.extend(["--slot-quantum-steps", str(quantum_steps)])
    sampling = serve.binary_supports_sampling(binary)
    if sampling:
        cmd.append("--allow-sampling")
    return cmd, sampling


def start_worker(args: argparse.Namespace, binary: str, slots: int, ctx: int, quantum_steps: int = 0) -> "serve.EngineWorker":
    cmd, sampling = engine_cmd(args, binary, slots, ctx, quantum_steps)
    return serve.EngineWorker(cmd, default_mode="hybrid", sampling_enabled=sampling, max_queue=64, queue_timeout=1800.0)


class Case:
    def __init__(self, name: str, prompt: List[int], max_new: int, mode: str = "hybrid",
                 temperature: float = 0.0, seed: int = 0):
        self.name = name
        self.prompt = prompt
        self.max_new = max_new
        self.mode = mode
        self.temperature = temperature
        self.seed = seed


REQUEST_TIMEOUT_S = 900.0  # set from --request-timeout


def run_case(worker: "serve.EngineWorker", case: Case, stop_ids: List[int], on_tokens: Any = None) -> Dict[str, Any]:
    """Run one request to its end, or cancel it after REQUEST_TIMEOUT_S. Times are time.monotonic() seconds."""
    res: Dict[str, Any] = {"name": case.name, "prompt_tokens": len(case.prompt), "tokens": [], "token_times": []}
    deadline = time.monotonic() + REQUEST_TIMEOUT_S
    lease: Optional["serve.SlotLease"] = None
    try:
        # The lease polls this while it waits for a slot and for tokens, so a hung engine cannot hang the check.
        lease = worker.acquire(client_gone=lambda: time.monotonic() > deadline)
        res["t_start"] = time.monotonic()
        sampling = {"temperature": case.temperature, "top_p": 0.95 if case.temperature > 0 else 1.0,
                    "top_k": 20 if case.temperature > 0 else 0, "seed": case.seed}
        for kind, payload in lease.stream_tokens(case.prompt, case.max_new, stop_ids, mode=case.mode, **sampling):
            now = time.monotonic()
            if kind == "done":
                res["engine"] = payload
            else:
                res["tokens"].extend(payload)
                res["token_times"].append((now, len(payload)))
                if on_tokens is not None:
                    on_tokens(lease, res)
    except serve.ClientGone:
        res["error"] = f"no result within {REQUEST_TIMEOUT_S:g} s (request cancelled)"
    except Exception as e:  # a failed request is a finding, not a crash of the check
        res["error"] = f"{type(e).__name__}: {e}"
    finally:
        if lease is not None:
            lease.release()  # also when the request never reached the engine
    res.setdefault("t_start", time.monotonic())
    res["t_end"] = time.monotonic()
    return res


def timing(res: Dict[str, Any]) -> Dict[str, Any]:
    """Per-request numbers from a run_case result."""
    times = res["token_times"]
    out: Dict[str, Any] = {
        "name": res["name"], "prompt_tokens": res["prompt_tokens"], "completion_tokens": len(res["tokens"]),
        "wall_s": round(res["t_end"] - res["t_start"], 3), "engine": res.get("engine"), "error": res.get("error"),
    }
    if times:
        first, last = times[0][0], times[-1][0]
        after_first = len(res["tokens"]) - times[0][1]
        out["ttft_s"] = round(first - res["t_start"], 3)
        out["decode_tps_wall"] = round(after_first / (last - first), 1) if last > first else None
        out["max_gap_s"] = round(max((b[0] - a[0] for a, b in zip(times, times[1:])), default=0.0), 3)
    return out


def run_group(worker: "serve.EngineWorker", cases: List[Case], stop_ids: List[int], stagger: float = 0.0) -> List[Dict[str, Any]]:
    """Run the cases at the same time (each `stagger` seconds after the previous one)."""
    now = time.monotonic()
    results: List[Dict[str, Any]] = [
        {"name": c.name, "prompt_tokens": len(c.prompt), "tokens": [], "token_times": [], "t_start": now, "t_end": now,
         "error": "request thread did not finish"} for c in cases]
    start = threading.Barrier(len(cases))

    def work(i: int) -> None:
        start.wait()
        if stagger:
            time.sleep(i * stagger)
        results[i] = run_case(worker, cases[i], stop_ids)

    threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(len(cases))]
    for t in threads:
        t.start()
    give_up = time.monotonic() + 2 * REQUEST_TIMEOUT_S + 60.0  # queue wait + generation, each bounded by run_case
    for t in threads:
        t.join(max(0.0, give_up - time.monotonic()))
    return results


def first_difference(a: List[int], b: List[int]) -> Optional[int]:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare(reference: Dict[str, Any], got: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"name": got["name"], "tokens": len(got["tokens"]), "reference_tokens": len(reference["tokens"])}
    if got.get("error") or reference.get("error"):
        out.update(match=False, error=got.get("error") or f"reference failed: {reference.get('error')}")
        return out
    diff = first_difference(reference["tokens"], got["tokens"])
    out["match"] = diff is None and len(got["tokens"]) > 0
    if diff is not None:
        out["first_difference_at"] = diff
        out["reference_slice"] = reference["tokens"][max(0, diff - 3):diff + 5]
        out["got_slice"] = got["tokens"][max(0, diff - 3):diff + 5]
    return out


def stat_totals(worker: "serve.EngineWorker") -> Tuple[int, float, int]:
    """(slot switches so far, total milliseconds spent switching, switches that parked a session mid-prefill)."""
    stat = worker.engine_stat()
    switches = int(stat.get("switches", 0))
    return switches, switches * float(stat.get("switch_ms_avg", 0.0)), int(stat.get("switches_mid_prefill", 0))


def parity_cases(tok: Any, args: argparse.Namespace) -> List[Case]:
    cases: List[Case] = []
    for i, q in enumerate(SHORT_QUESTIONS):
        ids = render(tok, None, q)
        for mode in ("hybrid", "dflash2", "nospec"):
            cases.append(Case(f"short{i}/{mode}/greedy", ids, args.parity_tokens, mode))
        cases.append(Case(f"short{i}/hybrid/seed{11 + i}", ids, args.parity_tokens, "hybrid", 0.7, 11 + i))
    for i in range(2):
        ids = chat_prompt(tok, 100 + i, args.prompt_tokens, QUESTIONS[i])
        cases.append(Case(f"chat{i}/hybrid/greedy", ids, args.parity_tokens, "hybrid"))
        cases.append(Case(f"chat{i}/hybrid/seed{21 + i}", ids, args.parity_tokens, "hybrid", 0.7, 21 + i))
    return cases


def stage_a(args: argparse.Namespace, cases: List[Case], stop_ids: List[int], report: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Baseline binary vs this build at --slots 1. Returns this build's results by case name."""
    stage: Dict[str, Any] = {"cases": []}
    report["a_slots1_vs_baseline"] = stage
    runs: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for label, binary in (("baseline", args.baseline_engine), ("slots1", args.engine)):
        if not binary:
            continue
        worker = start_worker(args, binary, 1, args.single_ctx)
        try:
            sampling = worker.sampling_enabled
            stage[f"{label}_vram_used_mib"] = gpu_memory_used_mib()
            if label == "slots1":
                stage["slots1_report"] = worker.slot_report
            usable = [c for c in cases if sampling or c.temperature == 0]
            run_case(worker, usable[0], stop_ids)  # warm-up, not counted
            runs[label] = {c.name: run_case(worker, c, stop_ids) for c in usable}
        finally:
            worker.stop()
    new = runs.get("slots1", {})
    if "baseline" not in runs:
        stage["skipped"] = "no --baseline-engine given"
        stage["pass"] = None
        return new
    speed: List[float] = []
    for name, ref in runs["baseline"].items():
        if name not in new:
            continue
        cmp = compare(ref, new[name])
        base_tps = (ref.get("engine") or {}).get("decode_tps") or 0.0
        new_tps = (new[name].get("engine") or {}).get("decode_tps") or 0.0
        cmp.update(baseline_decode_tps=base_tps, slots1_decode_tps=new_tps)
        if base_tps > 0 and new_tps > 0:
            speed.append(new_tps / base_tps)
        stage["cases"].append(cmp)
    stage["tokens_identical"] = bool(stage["cases"]) and all(c["match"] for c in stage["cases"])
    stage["decode_speed_ratio_mean"] = round(sum(speed) / len(speed), 4) if speed else None
    stage["decode_speed_ratio_min"] = round(min(speed), 4) if speed else None
    # Same code path at --slots 1; 3% covers run-to-run noise of the engine's own decode timing.
    stage["speed_unchanged"] = bool(speed) and stage["decode_speed_ratio_mean"] >= 0.97
    stage["pass"] = stage["tokens_identical"] and stage["speed_unchanged"]
    return new


def spans_overlap(spans: List[Tuple[float, float]]) -> bool:
    """True when two of the (begin, end) spans share more than an instant."""
    latest_end = float("-inf")
    for begin, end in sorted(spans):
        if begin < latest_end:
            return True
        latest_end = max(latest_end, end)
    return False


def group_record(cases: List[Case], results: List[Dict[str, Any]], t0: float, stagger: float, switches: int) -> Dict[str, Any]:
    """What one parity group did, with times in seconds since the group started (t0, time.monotonic())."""
    requests: List[Dict[str, Any]] = []
    for res in results:
        times = res["token_times"]
        requests.append({
            "name": res["name"], "prompt_tokens": res["prompt_tokens"], "completion_tokens": len(res["tokens"]),
            "t_start": round(res["t_start"] - t0, 4),
            "t_first_token": round(times[0][0] - t0, 4) if times else None,
            "t_last_token": round(times[-1][0] - t0, 4) if times else None,
            "t_end": round(res["t_end"] - t0, 4),
            "error": res.get("error"),
        })
    return {
        "stagger_s": stagger,
        "cases": [c.name for c in cases],
        "prompt_tokens": [len(c.prompt) for c in cases],
        "requests": requests,
        "wall_s": round(max(res["t_end"] for res in results) - t0, 4),
        "group_slot_switches": switches,
        # One request's first token arrived before another's last one: the engine had to alternate between them.
        "concurrent": spans_overlap([(r["token_times"][0][0], r["token_times"][-1][0]) for r in results if r["token_times"]]),
        # Weaker: one request was sent before another had finished.
        "overlapped": spans_overlap([(r["t_start"], r["t_end"]) for r in results]),
    }


def interleaving_gate(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Whether the groups prove that sessions took turns on the GPU; identical tokens prove nothing otherwise.
    A staggered group whose first request ends before the next one produces a token never needed a switch,
    so it is counted apart instead of failing the check.
    """
    concurrent = [r for r in records if r["concurrent"]]
    by_stagger: Dict[str, int] = {}
    for r in records:
        key = f"{r['stagger_s']:g}"
        by_stagger[key] = by_stagger.get(key, 0) + (r["group_slot_switches"] > 0)
    out: Dict[str, Any] = {
        "groups": len(records),
        "groups_concurrent": len(concurrent),
        "groups_not_concurrent": len(records) - len(concurrent),
        "groups_without_switch": sum(1 for r in concurrent if r["group_slot_switches"] == 0),
        # Started together and alive at the same time, yet never switched.
        "stagger0_overlapped_without_switch": sum(
            1 for r in records if r["stagger_s"] == 0 and r["overlapped"] and r["group_slot_switches"] == 0),
        "switched_groups_by_stagger": by_stagger,
    }
    out["interleaved"] = (out["groups_without_switch"] == 0 and out["stagger0_overlapped_without_switch"] == 0
                          and bool(by_stagger) and all(n >= 1 for n in by_stagger.values()))
    return out


def parity_groups(worker: "serve.EngineWorker", usable: List[Case], solo: Dict[str, Dict[str, Any]], stop_ids: List[int],
                  n: int) -> Dict[str, Any]:
    """Serve every case together with n-1 others and compare its tokens with the ones it produced alone."""
    results: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []
    mid0 = stat_totals(worker)[2]
    # Mixed groups so short and long prompts, and all decode modes, share the GPU; twice, started together
    # and then 0.3 s apart so one request's prefill overlaps the others' decode.
    order = usable[::2] + usable[1::2]
    for stagger in (0.0, 0.3):
        for g in range(0, len(order), n):
            group = order[g:g + n]
            while len(group) < n:
                group.append(order[(g + len(group)) % len(order)])
            before = stat_totals(worker)[0]
            t0 = time.monotonic()
            got = run_group(worker, group, stop_ids, stagger)
            switches = stat_totals(worker)[0] - before
            records.append(group_record(group, got, t0, stagger, switches))
            for case, res in zip(group, got):
                cmp = compare(solo[case.name], res)
                cmp.update(stagger_s=stagger, group_slot_switches=switches)
                results.append(cmp)
    level = {
        "requests": len(results),
        "identical": all(c["match"] for c in results),
        "mismatches": [c for c in results if not c["match"]],
        "slot_switches": sum(r["group_slot_switches"] for r in records),
        "switches_mid_prefill": stat_totals(worker)[2] - mid0,
        **interleaving_gate(records),
        "group_detail": records,
    }
    level["pass"] = level["identical"] and level["interleaved"]
    return level


def stage_b(worker: "serve.EngineWorker", cases: List[Case], stop_ids: List[int], levels: List[int],
            slots1: Dict[str, Dict[str, Any]], report: Dict[str, Any]) -> Tuple[List[Case], Dict[str, Dict[str, Any]]]:
    """Returns the cases this engine can run and their solo results, for the one-step-quantum pass."""
    stage: Dict[str, Any] = {"levels": {}}
    report["b_concurrent_vs_solo"] = stage
    usable = [c for c in cases if worker.sampling_enabled or c.temperature == 0]
    solo = {c.name: run_case(worker, c, stop_ids) for c in usable}
    # Comparing against solo only means something if the engine repeats itself when nothing else runs.
    again = [compare(solo[c.name], run_case(worker, c, stop_ids)) for c in usable]
    stage["solo_repeatable"] = {"identical": all(c["match"] for c in again), "mismatches": [c for c in again if not c["match"]]}
    if slots1:
        vs1 = [compare(slots1[n], r) for n, r in solo.items() if n in slots1]
        stage["solo_vs_slots1_build"] = {"identical": all(c["match"] for c in vs1), "mismatches": [c for c in vs1 if not c["match"]]}
    for n in levels:
        if n >= 2:
            stage["levels"][str(n)] = parity_groups(worker, usable, solo, stop_ids, n)
    # Not a slots check (no "pass"): the repo's gate that greedy speculative decoding equals plain decoding,
    # each run alone. A mismatch here is a decoding bug that exists without slots too.
    pairs = [(solo[c.name.replace("/hybrid/", "/nospec/")], solo[c.name]) for c in usable
             if c.mode == "hybrid" and c.temperature == 0 and c.name.replace("/hybrid/", "/nospec/") in solo]
    gate = [compare(plain, spec) for plain, spec in pairs]
    report["info_nospec_vs_hybrid_solo"] = {"requests": len(gate), "identical": all(c["match"] for c in gate),
                                            "mismatches": [c for c in gate if not c["match"]]}
    ok = all(lv["pass"] for lv in stage["levels"].values()) and stage["solo_repeatable"]["identical"]
    if "solo_vs_slots1_build" in stage:
        ok = ok and stage["solo_vs_slots1_build"]["identical"]
    stage["pass"] = ok and bool(stage["levels"])
    return usable, solo


def stage_b_quantum1(args: argparse.Namespace, usable: List[Case], solo: Dict[str, Dict[str, Any]], stop_ids: List[int],
                     n: int, report: Dict[str, Any]) -> None:
    """The parity groups again on an engine that switches slots after every prefill chunk and decode step."""
    stage = report["b_concurrent_vs_solo"]
    try:
        worker = start_worker(args, args.engine, args.slots, args.slot_ctx, quantum_steps=1)
    except RuntimeError as e:
        stage["quantum_steps_1"] = {"pass": False, "error": f"engine did not start with --slot-quantum-steps 1: {e}"}
        stage["pass"] = False
        return
    try:
        level = parity_groups(worker, usable, solo, stop_ids, n)
    finally:
        worker.stop()
    level["concurrency"] = n
    if level["switches_mid_prefill"] == 0:
        level["pass"] = False
        level["error"] = ("no session was parked between two prefill chunks, so an interrupted prefill was not tested: "
                          "raise --prompt-tokens above the engine's prefill chunk (2048 tokens on a 24 GB GPU)")
    stage["quantum_steps_1"] = level
    stage["pass"] = stage["pass"] and level["pass"]


def stage_c_d(worker: "serve.EngineWorker", tok: Any, args: argparse.Namespace, stop_ids: List[int],
              levels: List[int], report: Dict[str, Any]) -> None:
    bench = [Case(f"bench{i}", chat_prompt(tok, 200 + i, args.prompt_tokens, QUESTIONS[i % len(QUESTIONS)]), args.bench_tokens)
             for i in range(max(levels))]
    run_case(worker, bench[0], stop_ids)  # warm-up
    stage: Dict[str, Any] = {"prompt_tokens": [len(c.prompt) for c in bench], "max_new": args.bench_tokens, "levels": {}}
    report["c_throughput"] = stage
    ttft: Dict[str, Any] = {"levels": {}}
    report["d_ttft_under_load"] = ttft
    single_tps: Optional[float] = None
    for n in levels:
        rounds: List[Dict[str, Any]] = []
        # Every level serves the same prompts (all of `bench`, in groups of n), so the levels compare like with like.
        for g in list(range(0, len(bench), n)) * args.bench_rounds:
            group = [bench[(g + i) % len(bench)] for i in range(n)]
            sw0, ms0, _ = stat_totals(worker)
            results = run_group(worker, group, stop_ids)
            sw1, ms1, _ = stat_totals(worker)
            ok = [x for x in results if not x.get("error") and x["token_times"]]
            if not ok:
                rounds.append({"error": [x.get("error") for x in results]})
                continue
            total = sum(len(x["tokens"]) for x in ok)
            t0 = min(x["t_start"] for x in ok)
            first = min(x["token_times"][0][0] for x in ok)
            last_first = max(x["token_times"][0][0] for x in ok)
            end = max(x["t_end"] for x in ok)
            # Aggregate decode rate over the span where every request is decoding (after the last first token).
            decoding = sum(k for x in ok for (t, k) in x["token_times"] if t > last_first)
            rounds.append({
                "requests": [timing(x) for x in results],
                "aggregate_tps_incl_prefill": round(total / (end - t0), 1),
                "aggregate_decode_tps": round(decoding / (end - last_first), 1) if end > last_first else None,
                "span_first_token_to_end_s": round(end - first, 3),
                "slot_switches": sw1 - sw0,
                "switch_ms_total": round(ms1 - ms0, 1),
                "switch_share_of_wall_pct": round(100.0 * (ms1 - ms0) / 1000.0 / (end - t0), 2),
            })
        good = [r for r in rounds if "error" not in r and r["aggregate_decode_tps"]]
        level: Dict[str, Any] = {"rounds": rounds}
        if good:
            per_req = [q["decode_tps_wall"] for r in good for q in r["requests"] if q.get("decode_tps_wall")]
            level["aggregate_decode_tps"] = round(sum(r["aggregate_decode_tps"] for r in good) / len(good), 1)
            level["per_request_decode_tps"] = round(sum(per_req) / len(per_req), 1) if per_req else None
            level["switch_share_of_wall_pct"] = round(sum(r["switch_share_of_wall_pct"] for r in good) / len(good), 2)
            if n == 1:
                single_tps = level["aggregate_decode_tps"]
            if single_tps:
                level["aggregate_vs_single_pct"] = round(100.0 * level["aggregate_decode_tps"] / single_tps, 1)
            ttfts = sorted(q["ttft_s"] for r in good for q in r["requests"] if "ttft_s" in q)
            ttft["levels"][str(n)] = {"ttft_s_min": ttfts[0], "ttft_s_median": ttfts[len(ttfts) // 2], "ttft_s_max": ttfts[-1]}
        stage["levels"][str(n)] = level
    top = stage["levels"].get(str(max(levels)), {})
    stage["aggregate_loss_pct_at_max"] = round(100.0 - top["aggregate_vs_single_pct"], 1) if "aggregate_vs_single_pct" in top else None
    # Target: under 10% aggregate throughput lost to slot switching at the highest concurrency.
    stage["pass"] = stage["aggregate_loss_pct_at_max"] is not None and stage["aggregate_loss_pct_at_max"] < 10.0

    # A long prefill arriving while another request streams: the stream must keep producing tokens.
    long_tokens = min(args.long_prompt_tokens, worker.slot_ctx - 256) if worker.slot_ctx else args.long_prompt_tokens
    long_case = Case("long_prefill", chat_prompt(tok, 300, long_tokens, QUESTIONS[0]), 16)
    stream_case = Case("stream", bench[0].prompt, max(args.bench_tokens, 400))
    box: Dict[str, Any] = {}
    started = threading.Event()

    def on_tokens(_lease: Any, res: Dict[str, Any]) -> None:
        if len(res["tokens"]) >= 24:
            started.set()

    def stream_thread() -> None:
        box["stream"] = run_case(worker, stream_case, stop_ids, on_tokens=on_tokens)
        started.set()  # an answer shorter than 24 tokens must not hold up the check

    t_stream = threading.Thread(target=stream_thread)
    t_stream.start()
    started.wait(600)
    box["long"] = run_case(worker, long_case, stop_ids)
    t_stream.join()
    stream, long_res = box["stream"], box["long"]
    pf: Dict[str, Any] = {"long_prompt_tokens": len(long_case.prompt), "long": timing(long_res), "stream": timing(stream)}
    ttft["long_prefill_beside_stream"] = pf
    if long_res.get("token_times") and stream.get("token_times"):
        p0, p1 = long_res["t_start"], long_res["token_times"][0][0]
        during = [t for (t, _k) in stream["token_times"] if p0 <= t <= p1]
        before = [t for (t, _k) in stream["token_times"] if t < p0]
        edges = [p0] + during + [p1]
        pf["prefill_s"] = round(p1 - p0, 3)
        pf["stream_steps_during_prefill"] = len(during)
        pf["stream_max_gap_during_prefill_s"] = round(max(b - a for a, b in zip(edges, edges[1:])), 3)
        pf["stream_max_gap_before_s"] = round(max((b - a for a, b in zip(before, before[1:])), default=0.0), 3)
        if stream["t_end"] < p0 + 0.5 * (p1 - p0):
            pf["pass"] = None
            pf["inconclusive"] = "the stream ended before the prefill was half done; raise --bench-tokens"
        else:
            # Not stalled: the stream kept stepping, with no gap near the whole prefill time.
            pf["pass"] = len(during) >= 2 and pf["stream_max_gap_during_prefill_s"] < 0.5 * (p1 - p0)
    else:
        pf["pass"] = False
    ttft["pass"] = pf["pass"] is not False and bool(ttft["levels"])


def stage_f(worker: "serve.EngineWorker", tok: Any, args: argparse.Namespace, stop_ids: List[int], report: Dict[str, Any]) -> None:
    n = worker.slots
    stage: Dict[str, Any] = {"slots": n}
    report["f_cancel_frees_slot"] = stage
    longs = [Case(f"long{i}", chat_prompt(tok, 400 + i, 600, QUESTIONS[i % len(QUESTIONS)]), args.cancel_tokens) for i in range(n)]
    probe = Case("after_cancel", render(tok, None, SHORT_QUESTIONS[0]), 32)
    solo = {c.name: run_case(worker, c, stop_ids) for c in longs[1:] + [probe]}

    results: List[Dict[str, Any]] = [{} for _ in longs]
    all_streaming = threading.Barrier(n + 1)
    announced = [False] * n
    cancel_at: Dict[str, float] = {}
    victim_cancel = threading.Event()

    def make_cb(i: int) -> Any:
        def cb(lease: Any, res: Dict[str, Any]) -> None:
            if not announced[i] and len(res["tokens"]) >= 16:
                announced[i] = True
                try:
                    all_streaming.wait(600)
                except threading.BrokenBarrierError:
                    pass
            if i == 0 and victim_cancel.is_set() and "t" not in cancel_at:
                cancel_at["t"] = time.monotonic()
                lease.cancel()
        return cb

    def request_thread(i: int) -> None:
        results[i] = run_case(worker, longs[i], stop_ids, on_tokens=make_cb(i))
        if not announced[i]:
            all_streaming.abort()  # ended before 16 tokens: the others must not wait for it

    threads = [threading.Thread(target=request_thread, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    try:
        all_streaming.wait(600)
    except threading.BrokenBarrierError:
        stage.update(error="not all requests started streaming", **{"pass": False})
        for t in threads:
            t.join()
        return
    stage["busy_before_cancel"] = int(worker.engine_stat().get("busy", -1))
    victim_cancel.set()
    threads[0].join()
    victim = results[0]
    stage["cancel_to_done_s"] = round(victim["t_end"] - cancel_at.get("t", victim["t_end"]), 3)
    stage["victim_status"] = (victim.get("engine") or {}).get("status")
    stage["victim_tokens"] = len(victim["tokens"])
    stage["busy_after_cancel"] = int(worker.engine_stat().get("busy", -1))
    after = run_case(worker, probe, stop_ids)  # takes the freed slot while the others still run
    still_running = sum(1 for t in threads[1:] if t.is_alive())
    for t in threads[1:]:
        t.join()
    stage["after_cancel_request"] = timing(after)
    stage["others_still_running_when_new_request_finished"] = still_running
    stage["after_cancel_matches_solo"] = compare(solo[probe.name], after)["match"]
    others = [compare(solo[c.name], r) for c, r in zip(longs[1:], results[1:])]
    stage["others_match_solo"] = all(c["match"] for c in others)
    stage["others_mismatches"] = [c for c in others if not c["match"]]
    stage["pass"] = (
        stage["victim_status"] == "cancelled"
        and stage["victim_tokens"] < args.cancel_tokens
        and stage["busy_after_cancel"] == stage["busy_before_cancel"] - 1
        and stage["cancel_to_done_s"] < 1.0
        and not after.get("error")
        and stage["after_cancel_matches_solo"]
        and stage["others_match_solo"]
    )


def probe_startup(args: argparse.Namespace, slots: int, ctx: int) -> Dict[str, Any]:
    """Start the engine with `slots` x `ctx`, record its VRAM report (or why it refused to start), stop it."""
    cmd, _sampling = engine_cmd(args, args.engine, slots, ctx)
    out: Dict[str, Any] = {"slots": slots, "slot_ctx": ctx, "ready": False}
    with tempfile.TemporaryFile(mode="w+") as err:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1)
        assert proc.stdout is not None and proc.stdin is not None
        for line in proc.stdout:
            s = line.strip()
            if s.startswith("[slots] "):
                out["report"] = dict(kv.split("=", 1) for kv in s.split()[1:] if "=" in kv)
            if s.startswith("READY"):
                out["ready"] = True
                out["nvidia_smi_used_mib"] = gpu_memory_used_mib()
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                break
        try:
            out["exit_code"] = proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            out["exit_code"] = proc.wait()
        err.seek(0)
        out["stderr_tail"] = [ln.rstrip() for ln in err.read().splitlines() if "[slots]" in ln or "ERROR" in ln][-6:]
    return out


def summarize(report: Dict[str, Any]) -> List[str]:
    def mark(v: Optional[bool]) -> str:
        return "SKIP" if v is None else ("PASS" if v else "FAIL")

    lines: List[str] = []
    a = report.get("a_slots1_vs_baseline")
    if a:
        lines.append(f"[a] --slots 1 vs baseline: {mark(a.get('pass'))}"
                     + (f"  ({a['skipped']})" if a.get("skipped") else
                        f"  tokens identical={a.get('tokens_identical')} over {len(a['cases'])} requests, "
                        f"decode speed ratio mean={a.get('decode_speed_ratio_mean')} min={a.get('decode_speed_ratio_min')}"))
    b = report.get("b_concurrent_vs_solo")
    if b:
        parts = [f"solo repeatable={b['solo_repeatable']['identical']}"]
        for n, lv in list(b["levels"].items()) + ([("every step, " + str(b["quantum_steps_1"].get("concurrency")), b["quantum_steps_1"])]
                                                  if "quantum_steps_1" in b else []):
            if "requests" not in lv:
                parts.append(f"{n} at once: {lv.get('error')}")
                continue
            parts.append(f"{n} at once: {lv['requests'] - len(lv['mismatches'])}/{lv['requests']} identical, "
                         f"{lv['slot_switches']} switches ({lv['switches_mid_prefill']} mid-prefill), "
                         f"{lv['groups_without_switch']}/{lv['groups_concurrent']} concurrent groups never switched, "
                         f"{lv['groups_not_concurrent']} of {lv['groups']} groups not concurrent, "
                         f"switched groups per stagger {lv['switched_groups_by_stagger']}"
                         + (f" [{lv['error']}]" if lv.get("error") else ""))
        lines.append(f"[b] concurrent vs solo: {mark(b['pass'])}  " + "; ".join(parts))
    g = report.get("info_nospec_vs_hybrid_solo")
    if g:
        lines.append(f"    (not a slots check) greedy hybrid vs nospec, each alone: "
                     f"{g['requests'] - len(g['mismatches'])}/{g['requests']} identical")
    c = report.get("c_throughput")
    if c:
        lines.append(f"[c] throughput: {mark(c['pass'])}  aggregate loss at max concurrency = {c.get('aggregate_loss_pct_at_max')}% (target < 10%)")
        for n, lv in c["levels"].items():
            lines.append(f"      {n} concurrent: per-request {lv.get('per_request_decode_tps')} tok/s, aggregate {lv.get('aggregate_decode_tps')} tok/s "
                         f"({lv.get('aggregate_vs_single_pct')}% of single), switching {lv.get('switch_share_of_wall_pct')}% of wall time")
    d = report.get("d_ttft_under_load")
    if d:
        lines.append(f"[d] TTFT under load: {mark(d['pass'])}")
        for n, lv in d["levels"].items():
            lines.append(f"      {n} concurrent: TTFT min/median/max = {lv['ttft_s_min']}/{lv['ttft_s_median']}/{lv['ttft_s_max']} s")
        pf = d.get("long_prefill_beside_stream", {})
        lines.append(f"      {pf.get('long_prompt_tokens')}-token prefill took {pf.get('prefill_s')} s; the running stream stepped "
                     f"{pf.get('stream_steps_during_prefill')} times, longest gap {pf.get('stream_max_gap_during_prefill_s')} s "
                     f"(before: {pf.get('stream_max_gap_before_s')} s)")
    e = report.get("e_vram")
    if e:
        lines.append(f"[e] VRAM and expert residency: {mark(e['pass'])}")
        for row in e["configs"]:
            rep = row.get("report") or {}
            if row.get("ready"):
                lines.append(f"      {row['slots']} x {row['slot_ctx']}: per slot {rep.get('per_slot_state_mib')} MiB, all slots {rep.get('total_state_mib')} MiB, "
                             f"experts {rep.get('experts_resident')} (offload: {rep.get('expert_offload')}), "
                             f"VRAM {rep.get('vram_used_mib')}/{rep.get('vram_total_mib')} MiB")
            else:
                lines.append(f"      {row['slots']} x {row['slot_ctx']}: engine refused to start: {' | '.join(row.get('stderr_tail', []))}")
    f = report.get("f_cancel_frees_slot")
    if f:
        lines.append(f"[f] cancel frees a slot: {mark(f['pass'])}  DONE {f.get('cancel_to_done_s')} s after CANCEL, busy "
                     f"{f.get('busy_before_cancel')} -> {f.get('busy_after_cancel')}, new request TTFT "
                     f"{(f.get('after_cancel_request') or {}).get('ttft_s')} s, others intact={f.get('others_match_solo')}")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default=str(REPO_ROOT / "qwen4_fast_iq"), help="Engine binary built from this branch")
    ap.add_argument("--baseline-engine", default=None, help="Engine binary built from `main` (stage a); omit to skip that comparison")
    ap.add_argument("--models-dir", default=str(Path.home() / ".qwen4_fast" / "models"))
    ap.add_argument("--track", default="ud_iq4_xs", choices=["ud_iq4_xs", "iq3_xxs"])
    ap.add_argument("--kv", default="int8", choices=["bf16", "int8", "int4"],
                    help="KV precision of every engine started here (default: int8, so the 1-slot and N-slot runs use the same one)")
    ap.add_argument("--slots", type=int, default=4, help="Slots of the engine under test")
    ap.add_argument("--slot-ctx", type=int, default=32768, help="Per-slot context of the engine under test")
    ap.add_argument("--single-ctx", type=int, default=65536, help="--max-seq of the single-slot runs in stage a")
    ap.add_argument("--concurrency", default="1,2,4", help="Concurrency levels for stages b-d")
    ap.add_argument("--vram-ctx", default="59000", help="Extra per-slot contexts to start the engine with for stage e ('' = none)")
    ap.add_argument("--prompt-tokens", type=int, default=3000, help="Chat prompt size for the throughput runs")
    ap.add_argument("--bench-tokens", type=int, default=300, help="Output tokens per throughput request")
    ap.add_argument("--bench-rounds", type=int, default=3)
    ap.add_argument("--parity-tokens", type=int, default=200, help="Output tokens per parity request")
    ap.add_argument("--long-prompt-tokens", type=int, default=16000, help="Prompt size of the long prefill in stage d")
    ap.add_argument("--cancel-tokens", type=int, default=600, help="Output tokens of the long requests in stage f")
    ap.add_argument("--stages", default="a,b,c,d,e,f")
    ap.add_argument("--request-timeout", type=float, default=900.0, help="Seconds before a request without a result is cancelled and counted as failed")
    ap.add_argument("--out", default="slots_gpu_check.json")
    args = ap.parse_args()
    global REQUEST_TIMEOUT_S
    REQUEST_TIMEOUT_S = args.request_timeout

    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    levels = sorted({int(x) for x in args.concurrency.split(",") if x.strip()})
    if max(levels) > args.slots:
        sys.exit(f"ERROR: --concurrency {max(levels)} needs --slots {max(levels)} or more")
    if not Path(args.engine).is_file():
        sys.exit(f"ERROR: engine binary not found: {args.engine}")

    tok = serve.load_qwen4_tokenizer(Path(args.models_dir).expanduser() / "tokenizer-compat")
    stop_ids = [tid if tid >= 0 else fallback for tid, fallback in (
        (tok.convert_tokens_to_ids("<|im_end|>"), serve.STOP_TOKEN_IM_END),
        (tok.convert_tokens_to_ids("<|endoftext|>"), serve.STOP_TOKEN_EOS),
    )]
    cases = parity_cases(tok, args)

    report: Dict[str, Any] = {
        "engine": args.engine, "baseline_engine": args.baseline_engine, "track": args.track,
        "slots": args.slots, "slot_ctx": args.slot_ctx, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    slots1: Dict[str, Dict[str, Any]] = {}
    if "a" in stages:
        slots1 = stage_a(args, cases, stop_ids, report)

    vram: Dict[str, Any] = {"configs": []}
    parity: Optional[Tuple[List[Case], Dict[str, Dict[str, Any]]]] = None
    if stages & {"b", "c", "d", "e", "f"}:
        try:
            worker = start_worker(args, args.engine, args.slots, args.slot_ctx)
        except RuntimeError as e:
            worker = None
            report["engine_start_error"] = f"{e} (see the engine's ERROR lines above)"
        if worker is not None:
            try:
                vram["configs"].append({"slots": worker.slots, "slot_ctx": worker.slot_ctx, "ready": True,
                                        "report": worker.slot_report, "nvidia_smi_used_mib": gpu_memory_used_mib()})
                if "b" in stages:
                    parity = stage_b(worker, cases, stop_ids, levels, slots1, report)
                if stages & {"c", "d"}:
                    stage_c_d(worker, tok, args, stop_ids, levels, report)
                if "f" in stages:
                    stage_f(worker, tok, args, stop_ids, report)
            finally:
                worker.stop()
        if parity is not None and max(levels) >= 2:
            stage_b_quantum1(args, parity[0], parity[1], stop_ids, max(levels), report)
    if "e" in stages:
        for ctx in [int(x) for x in args.vram_ctx.split(",") if x.strip()]:
            if ctx != args.slot_ctx:
                vram["configs"].append(probe_startup(args, args.slots, ctx))
        # The configuration under test must run with every expert in VRAM; the extra sizes are reported as found.
        main_cfg = vram["configs"][0] if vram["configs"] and vram["configs"][0]["slot_ctx"] == args.slot_ctx else None
        vram["pass"] = bool(main_cfg and main_cfg["ready"] and (main_cfg.get("report") or {}).get("expert_offload") == "none")
        report["e_vram"] = vram

    checks = [v.get("pass") for k, v in report.items() if isinstance(v, dict) and "pass" in v]
    report["all_passed"] = bool(checks) and all(p is not False for p in checks) and "engine_start_error" not in report
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\n=== slots GPU check ===")
    if "engine_start_error" in report:
        print(f"engine under test did not start: {report['engine_start_error']}")
    for line in summarize(report):
        print(line)
    print(f"{'ALL PASSED' if report['all_passed'] else 'FAILED'} — full report: {args.out}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
