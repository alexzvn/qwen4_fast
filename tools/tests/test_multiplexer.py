"""EngineWorker: slot admission, queue limits, per-request demux, cancel, engine errors and restarts."""

from __future__ import annotations

import os
import threading
import time
import unittest
from typing import Any, Dict, List

import harness
from harness import emit, make_worker, read_log, text_ids, wait_until

serve = harness.serve
STOP = serve.STOP_TOKEN_IM_END


def prompt(text: str) -> List[int]:
    return [ord(c) for c in text]


def run(lease: "serve.SlotLease", text: str, max_new: int = 4096, **kw: Any) -> Dict[str, Any]:
    """Run one generation to its end: {"tokens": [...], "stats": {...}}."""
    tokens: List[int] = []
    stats: Dict[str, Any] = {}
    for kind, payload in lease.stream_tokens(prompt(text), max_new, [STOP], **kw):
        if kind == "done":
            stats = payload
        else:
            tokens.extend(payload)
    return {"tokens": tokens, "stats": stats}


class WorkerCase(unittest.TestCase):
    worker_kw: Dict[str, Any] = {}

    def setUp(self) -> None:
        self.worker, self.log_path = make_worker(**self.worker_kw)

    def tearDown(self) -> None:
        self.worker.stop()
        os.unlink(self.log_path)

    def assert_idle(self) -> None:
        self.assertTrue(wait_until(lambda: self.worker.slot_status()["busy"] == 0), self.worker.slot_status())
        self.assertEqual(self.worker.slot_status()["queued"], 0)


class ParallelSlots(WorkerCase):
    worker_kw = {"slots": 4, "step_ms": 5}

    def test_each_request_gets_exactly_its_own_tokens_while_all_run_together(self) -> None:
        texts = [f"answer {i} " + chr(ord("A") + i) * 30 for i in range(4)]
        results: List[Dict[str, Any]] = [{} for _ in texts]
        first_token_at = [0.0] * 4
        done_at = [0.0] * 4

        def client(i: int) -> None:
            lease = self.worker.acquire()
            tokens: List[int] = []
            for kind, payload in lease.stream_tokens(prompt(emit(texts[i])), 4096, [STOP]):
                if kind == "tokens":
                    if not tokens:
                        first_token_at[i] = time.monotonic()
                    tokens.extend(payload)
            done_at[i] = time.monotonic()
            results[i] = {"tokens": tokens}

        threads = [threading.Thread(target=client, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(20)
        for i, text in enumerate(texts):
            self.assertEqual(results[i]["tokens"], text_ids(text) + [STOP])
        # Time-sliced, not one after another: every request produced tokens before the first one finished.
        self.assertLess(max(first_token_at), min(done_at))
        self.assertGreater(int(self.worker.engine_stat()["switches"]), 4)
        self.assert_idle()

    def test_status_counts_busy_slots(self) -> None:
        leases = [self.worker.acquire() for _ in range(3)]
        status = self.worker.slot_status()
        self.assertEqual((status["total"], status["busy"], status["free"], status["queued"]), (4, 3, 1, 0))
        for lease in leases:
            lease.release()
        self.assert_idle()


class Queueing(WorkerCase):
    worker_kw = {"slots": 1, "step_ms": 5, "max_queue": 1, "queue_timeout": 30.0}

    def test_request_beyond_slots_waits_and_runs_after(self) -> None:
        started: List[str] = []
        first = self.worker.acquire()

        def second() -> None:
            lease = self.worker.acquire()
            started.append("second")
            self.assertEqual(run(lease, emit("two"))["tokens"], text_ids("two") + [STOP])

        t = threading.Thread(target=second)
        t.start()
        self.assertTrue(wait_until(lambda: self.worker.slot_status()["queued"] == 1))
        time.sleep(0.2)
        self.assertEqual(started, [])  # still waiting while the only slot is held
        self.assertEqual(run(first, emit("one"))["tokens"], text_ids("one") + [STOP])
        t.join(10)
        self.assertEqual(started, ["second"])
        self.assert_idle()

    def test_full_queue_rejects_at_once(self) -> None:
        first = self.worker.acquire()
        waiter = threading.Thread(target=lambda: self.worker.acquire().release())
        waiter.start()
        self.assertTrue(wait_until(lambda: self.worker.slot_status()["queued"] == 1))
        t0 = time.monotonic()
        with self.assertRaises(serve.QueueFull):
            self.worker.acquire()
        self.assertLess(time.monotonic() - t0, 0.5)
        first.release()
        waiter.join(5)
        self.assert_idle()

    def test_waiter_whose_client_left_gives_up_its_place(self) -> None:
        first = self.worker.acquire()
        with self.assertRaises(serve.ClientGone):
            self.worker.acquire(client_gone=lambda: True)
        self.assertEqual(self.worker.slot_status()["queued"], 0)
        first.release()
        self.assert_idle()


class QueueTimeout(WorkerCase):
    worker_kw = {"slots": 1, "step_ms": 5, "queue_timeout": 0.3}

    def test_waiter_times_out_and_running_request_is_unaffected(self) -> None:
        first = self.worker.acquire()
        t0 = time.monotonic()
        with self.assertRaises(serve.QueueTimeout):
            self.worker.acquire()
        self.assertGreaterEqual(time.monotonic() - t0, 0.3)
        self.assertEqual(self.worker.slot_status()["queued"], 0)
        self.assertEqual(run(first, emit("still fine"))["tokens"], text_ids("still fine") + [STOP])
        self.assert_idle()


class Cancel(WorkerCase):
    worker_kw = {"slots": 2, "step_ms": 5}

    def test_abandoned_generation_is_cancelled_in_the_engine_and_frees_its_slot(self) -> None:
        lease = self.worker.acquire()
        gen = lease.stream_tokens(prompt("[[run:4000]]"), 4096, [STOP])  # 20 s if left to finish
        for _ in range(3):
            next(gen)
        t0 = time.monotonic()
        gen.close()
        self.assert_idle()
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertIn(f"CANCEL {lease.rid}", read_log(self.log_path))

    def test_cancel_reports_stats_and_leaves_the_other_request_intact(self) -> None:
        long_lease = self.worker.acquire()
        other: Dict[str, Any] = {}
        t = threading.Thread(target=lambda: other.update(run(self.worker.acquire(), emit("neighbour " * 8))))
        t.start()
        seen = 0
        stats: Dict[str, Any] = {}
        for kind, payload in long_lease.stream_tokens(prompt("[[run:4000]]"), 4096, [STOP]):
            if kind == "done":
                stats = payload
                break
            seen += len(payload)
            if seen >= 5:
                long_lease.cancel()
        self.assertEqual(stats["status"], "cancelled")
        self.assertLess(stats["completion_tokens"], 100)
        t.join(10)
        self.assertEqual(other["tokens"], text_ids("neighbour " * 8) + [STOP])
        self.assertEqual(other["stats"]["status"], "ok")
        self.assert_idle()

    def test_client_that_hangs_up_mid_generation_is_cancelled(self) -> None:
        gone = threading.Event()
        lease = self.worker.acquire(client_gone=gone.is_set)
        gen = lease.stream_tokens(prompt("[[run:4000]]"), 4096, [STOP])
        next(gen)
        gone.set()
        with self.assertRaises(serve.ClientGone):
            for _ in gen:
                pass
        self.assert_idle()
        self.assertIn(f"CANCEL {lease.rid}", read_log(self.log_path))

    def test_unused_lease_returns_its_slot(self) -> None:
        self.worker.acquire().release()
        self.assert_idle()

    def test_max_new_cuts_the_answer(self) -> None:
        out = run(self.worker.acquire(), emit("abcdefghij"), max_new=4)
        self.assertEqual(out["tokens"], text_ids("abcd"))
        self.assertEqual(out["stats"]["completion_tokens"], 4)


class EngineFailures(WorkerCase):
    worker_kw = {"slots": 2, "step_ms": 2, "engine_args": ("--slot-ctx", "64")}

    def test_engine_error_reaches_the_request_and_frees_the_slot(self) -> None:
        self.assertEqual(self.worker.slot_ctx, 64)
        with self.assertRaises(ValueError) as cm:
            run(self.worker.acquire(), "x" * 80)
        self.assertEqual(str(cm.exception), "prompt_too_long 80 64")
        self.assert_idle()
        self.assertEqual(run(self.worker.acquire(), emit("ok"))["tokens"], text_ids("ok") + [STOP])

    def test_engine_crash_fails_running_requests_and_next_request_restarts_it(self) -> None:
        errors: List[BaseException] = []

        def bystander() -> None:
            try:
                run(self.worker.acquire(), "[[run:40]][[delay:20]]")
            except RuntimeError as e:
                errors.append(e)

        t = threading.Thread(target=bystander)
        t.start()
        self.assertTrue(wait_until(lambda: self.worker.slot_status()["busy"] == 1))
        with self.assertRaises(RuntimeError):
            run(self.worker.acquire(), "[[crash]]")
        t.join(10)
        self.assertEqual(len(errors), 1)
        self.assert_idle()
        self.assertEqual(run(self.worker.acquire(), emit("back"))["tokens"], text_ids("back") + [STOP])

    def test_engine_that_died_before_a_request_was_sent_is_restarted_for_it(self) -> None:
        # The engine dies while idle and its reader thread is gone; the request's own liveness check still
        # sees it alive (the window between that check and registering the request).
        dead = self.worker.proc
        lease = self.worker.acquire()
        dead.kill()
        dead.wait()
        self.assertTrue(wait_until(lambda: self.worker._routed is not dead))
        dead.poll = lambda: None
        result: List[Dict[str, Any]] = []
        t = threading.Thread(target=lambda: result.append(run(lease, emit("served"))), daemon=True)
        t.start()
        t.join(10)
        self.assertFalse(t.is_alive(), "the request waits forever for an engine nobody reads")
        self.assertEqual(result[0]["tokens"], text_ids("served") + [STOP])
        self.assert_idle()


class Sampling(WorkerCase):
    worker_kw = {"slots": 1, "sampling": True}

    def test_sampling_request_is_sent_as_gen_s_with_its_id(self) -> None:
        lease = self.worker.acquire()
        run(lease, "hi", max_new=8, mode="dflash2", temperature=0.7, top_p=0.9, top_k=20, seed=7)
        self.assertIn(f"GEN_S {lease.rid} dflash2 8 0.7 0.9 20 7 {STOP} 104,105", read_log(self.log_path))

    def test_same_seed_same_tokens_and_other_seed_differs(self) -> None:
        a = run(self.worker.acquire(), "[[run:24]]", temperature=0.7, seed=1)["tokens"]
        b = run(self.worker.acquire(), "[[run:24]]", temperature=0.7, seed=1)["tokens"]
        c = run(self.worker.acquire(), "[[run:24]]", temperature=0.7, seed=2)["tokens"]
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)


class UntaggedEngine(WorkerCase):
    """`qwen4_fast` (nvfp4) and `qwen4_fast_metal` speak the id-less protocol: one request at a time, no CANCEL."""
    worker_kw = {"slots": 4, "step_ms": 5, "engine_args": ("--untagged",)}

    def test_one_slot_and_plain_gen_lines(self) -> None:
        self.assertEqual(self.worker.slots, 1)
        self.assertEqual(run(self.worker.acquire(), emit("plain"))["tokens"], text_ids("plain") + [STOP])
        self.assertTrue(read_log(self.log_path)[0].startswith("GEN hybrid 4096 "))

    def test_abandoned_request_holds_the_slot_until_the_engine_finishes_it(self) -> None:
        lease = self.worker.acquire()
        gen = lease.stream_tokens(prompt("[[run:40]]"), 4096, [STOP])
        next(gen)
        gen.close()
        self.assertEqual(self.worker.slot_status()["busy"], 1)
        # The next request must not be handed the abandoned one's remaining tokens.
        self.assertEqual(run(self.worker.acquire(), emit("mine"))["tokens"], text_ids("mine") + [STOP])
        self.assertNotIn("CANCEL", " ".join(read_log(self.log_path)))
        self.assert_idle()


if __name__ == "__main__":
    unittest.main()
