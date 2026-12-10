#!/usr/bin/env python3
"""
Mock of the `qwen4_fast_iq --serve-stdin` engine for testing tools/serve.py without a GPU.

It speaks the engine's line protocol and schedules like it: up to --slots requests are active, and one
step (a prefill chunk or a decode step) of one request runs at a time, round-robin. A request beyond
--slots gets `ERR <id> busy`; queueing is the client's job.

  in : GEN <id> <mode> <max_new> <stops|-> <ids>
       GEN_S <id> <mode> <max_new> <temp> <top_p> <top_k> <seed> <stops|-> <ids>
       CANCEL <id> | STAT | QUIT
  out: [slots] slots=N slot_ctx=T ... expert_offload=none ...   (startup report, before READY)
       READY slots=N slot_ctx=T
       T <id> <ids>
       DONE <id> <n_out> <pf_tps> <dec_tps> <avg_accept> <ok|cancelled>
       ERR <id> <bad_request|empty_prompt|prompt_too_long n max|duplicate_id|busy>
       STAT slots=N busy=B slot_ctx=T switches=S switches_mid_prefill=P switch_ms_avg=0.000 switch_ms_last=0.000

With --untagged it speaks the one-request protocol of `qwen4_fast` / `qwen4_fast_metal` instead: no ids,
no CANCEL, a bare `READY`.

Token ids below 200000 are Unicode code points, so a prompt can carry directives as plain text:
  [[emit:1,2,3]]  answer with exactly these token ids, then the stop token
  [[run:N]]       answer with N filler tokens (a function of the prompt and seed), then the stop token
  [[delay:MS]]    this request's decode steps take MS milliseconds instead of --step-ms
  [[crash]]       the engine process dies after the first decode step
Without [[emit]] / [[run]] the answer is 16 filler tokens and the stop token. An answer is cut at max_new.
"""

from __future__ import annotations

import argparse
import queue
import re
import sys
import threading
import time
import zlib
from collections import deque
from typing import Deque, List, Optional

DEFAULT_STOP_ID = 248046  # <|im_end|>
CHAR_ID_LIMIT = 200000
DIRECTIVE_RE = re.compile(r"\[\[(emit|run|delay|crash)(?::([^\]]*))?\]\]")
FILLER = "abcdefghijklmnopqrstuvwxyz "


class Session:
    def __init__(self, rid: str, prompt: List[int], max_new: int, stops: List[int], seed: int, args: argparse.Namespace):
        self.rid = rid
        self.prompt = prompt
        self.pf_left = len(prompt)
        self.out_n = 0
        self.step_s = args.step_ms / 1000.0
        self.crash = False
        self.t0 = time.monotonic()
        self.t_dec0 = 0.0
        self.pf_sec = 0.0

        text = "".join(chr(t) if 0 <= t < CHAR_ID_LIMIT else "\0" for t in prompt)
        script: Optional[List[int]] = None
        run = 16
        for m in DIRECTIVE_RE.finditer(text):
            name, val = m.group(1), m.group(2) or ""
            if name == "emit":
                script = [int(x) for x in val.split(",") if x.strip()]
            elif name == "run":
                run = int(val)
            elif name == "delay":
                self.step_s = float(val) / 1000.0
            elif name == "crash":
                self.crash = True
        if script is None:
            state = zlib.crc32(",".join(map(str, prompt)).encode()) ^ (seed & 0xFFFFFFFF)
            script = []
            for _ in range(run):
                state = (state * 1103515245 + 12345) & 0x7FFFFFFF
                script.append(ord(FILLER[(state >> 16) % len(FILLER)]))
        script.append(stops[0] if stops else DEFAULT_STOP_ID)
        self.script = script[:max_new]


def main() -> int:
    ap = argparse.ArgumentParser(description="Mock qwen4_fast_iq --serve-stdin engine")
    ap.add_argument("--serve-stdin", action="store_true")
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--slot-ctx", type=int, default=32768)
    ap.add_argument("--step-ms", type=float, default=2.0, help="Duration of one decode step")
    ap.add_argument("--step-tokens", type=int, default=1, help="Tokens emitted per decode step")
    ap.add_argument("--prefill-chunk", type=int, default=1024, help="Prompt tokens per prefill step")
    ap.add_argument("--prefill-ms", type=float, default=0.0, help="Duration of one prefill step")
    ap.add_argument("--untagged", action="store_true", help="Speak the id-less one-request protocol")
    ap.add_argument("--log", default=None, help="Append every received command line (first 160 chars) to this file")
    ap.add_argument("--advertise-slots", type=int, default=0,
                    help="Report this many slots in READY while serving --slots: as if another client held the rest")
    args, _unknown = ap.parse_known_args()  # serve.py may append engine flags such as --allow-sampling
    n_slots = 1 if args.untagged else max(1, args.slots)
    ready_slots = args.advertise_slots or n_slots

    out = sys.stdout
    log = open(args.log, "a", encoding="utf-8") if args.log else None

    def send(line: str) -> None:
        out.write(line + "\n")
        out.flush()

    lines: "queue.Queue[Optional[str]]" = queue.Queue()

    def read_stdin() -> None:
        for raw in sys.stdin:
            line = raw.strip()
            if line:
                lines.put(line)
        lines.put(None)

    threading.Thread(target=read_stdin, daemon=True).start()
    if args.untagged:
        send("READY")
    else:
        send(f"[slots] slots={n_slots} slot_ctx={args.slot_ctx} kv=INT8 per_slot_state_mib=423.0 total_state_mib={423.0 * n_slots:.1f} "
             f"experts_resident=10240/10240 expert_offload=none vram_used_mib=21000 vram_total_mib=24576")
        send(f"READY slots={ready_slots} slot_ctx={args.slot_ctx}")

    active: Deque[Session] = deque()
    switches = 0
    switches_mid_prefill = 0
    last_rid: Optional[str] = None
    last_in_prefill = False

    def tag(rid: str) -> str:
        return "" if args.untagged else f" {rid}"

    def report_done(s: Session, cancelled: bool) -> None:
        pf_tps = len(s.prompt) / s.pf_sec if s.pf_sec > 0 else 0.0
        dec_s = time.monotonic() - s.t_dec0 if s.t_dec0 else 0.0
        dec_tps = (s.out_n - 1) / dec_s if s.out_n > 1 and dec_s > 0 else 0.0
        status = "" if args.untagged else (" cancelled" if cancelled else " ok")
        send(f"DONE{tag(s.rid)} {s.out_n} {pf_tps:.1f} {dec_tps:.1f} 1.000{status}")

    def handle(line: str) -> bool:
        if log:
            log.write(line[:160] + "\n")
            log.flush()
        parts = line.split()
        cmd = parts[0]
        if cmd == "QUIT":
            return False
        if cmd == "STAT":
            send(f"STAT slots={n_slots} busy={len(active)} slot_ctx={args.slot_ctx} switches={switches} "
                 f"switches_mid_prefill={switches_mid_prefill} switch_ms_avg=0.000 switch_ms_last=0.000")
            return True
        rest = parts[1:]
        if args.untagged:
            rid = "-"
        elif not rest:
            send("ERR - bad_request")
            return True
        else:
            rid, rest = rest[0], rest[1:]
        if cmd == "CANCEL":
            for s in active:
                if s.rid == rid:
                    report_done(s, True)
                    active.remove(s)
                    break
            return True
        seed = 0
        try:
            if cmd == "GEN_S":
                _mode, max_new, _temp, _top_p, _top_k, seed, stops_s, ids_s = (
                    rest[0], int(rest[1]), float(rest[2]), float(rest[3]), int(rest[4]), int(rest[5]), rest[6], rest[7])
            elif cmd == "GEN":
                _mode, max_new, stops_s, ids_s = rest[0], int(rest[1]), rest[2], rest[3]
            else:
                raise ValueError(cmd)
        except (IndexError, ValueError):
            send(f"ERR{tag(rid)} bad_request")
            return True
        if any(s.rid == rid for s in active):
            send(f"ERR{tag(rid)} duplicate_id")
            return True
        prompt = [int(x) for x in ids_s.split(",") if x]
        if not prompt:
            send(f"ERR{tag(rid)} empty_prompt")
            return True
        avail = args.slot_ctx - len(prompt) - 16
        if avail < 1:
            send(f"ERR{tag(rid)} prompt_too_long {len(prompt)} {args.slot_ctx}")
            return True
        if len(active) >= n_slots:
            send(f"ERR{tag(rid)} busy")
            return True
        stops = [] if stops_s == "-" else [int(x) for x in stops_s.split(",") if x]
        active.append(Session(rid, prompt, min(max(max_new, 1), avail), stops, seed, args))
        return True

    while True:
        # Commands are taken between steps, like the engine: a CANCEL waits for one step at most.
        try:
            line = lines.get(block=not active)
        except queue.Empty:
            line = ""
        while line != "":
            if line is None or not handle(line):
                return 0
            try:
                line = lines.get_nowait()
            except queue.Empty:
                line = ""
        if not active:
            continue

        s = active[0]
        if last_rid is not None and last_rid != s.rid:
            switches += 1
            switches_mid_prefill += last_in_prefill
        last_rid = s.rid
        if s.pf_left > 0:
            time.sleep(args.prefill_ms / 1000.0)
            s.pf_left -= min(args.prefill_chunk, s.pf_left)
            last_in_prefill = s.pf_left > 0
            if s.pf_left == 0:
                s.pf_sec = max(time.monotonic() - s.t0, 1e-9)
                s.t_dec0 = time.monotonic()
        else:
            last_in_prefill = False
            time.sleep(s.step_s)
            chunk = s.script[s.out_n:s.out_n + max(1, args.step_tokens)]
            s.out_n += len(chunk)
            send(f"T{tag(s.rid)} {','.join(map(str, chunk))}")
            if s.crash:
                out.flush()
                return 3
        if s.pf_left == 0 and s.out_n >= len(s.script):
            report_done(s, False)
            active.popleft()
        else:
            active.rotate(-1)


if __name__ == "__main__":
    sys.exit(main())
