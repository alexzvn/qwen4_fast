"""serve.py with an engine that has a prompt cache: cached tokens in usage, cache counters, flags to the engine."""

from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest import mock

import harness
from harness import Server, chat_body, emit

CHUNK = 16  # the mock engine checkpoints on these boundaries
QUESTION = "what is the capital of Vietnam, and how many people live there? "


def cache_args(ram: int = 64) -> Tuple[str, ...]:
    return ("--cache-ram", str(ram), "--prefill-chunk", str(CHUNK))


def last_boundary(n_prompt: int) -> int:
    """What a resent n_prompt-token prompt continues from: the deepest boundary that leaves a token to read."""
    return (n_prompt - 1) // CHUNK * CHUNK


class CacheCase(unittest.TestCase):
    server_kw: Dict[str, Any] = {"slots": 2, "step_ms": 1, "engine_args": cache_args()}

    def setUp(self) -> None:
        self.srv = Server(**self.server_kw)

    def tearDown(self) -> None:
        self.srv.close()

    def chat(self, messages: List[Dict[str, Any]], **extra: Any) -> Dict[str, Any]:
        status, _h, body = self.srv.post("/v1/chat/completions", {"model": "mock", "messages": messages, **extra})
        self.assertEqual(status, 200, body)
        return body

    def shared_prefix(self) -> int:
        """Tokens the last two rendered prompts have in common (the fake tokenizer makes one token per character)."""
        return len(os.path.commonprefix(self.srv.tok.prompts[-2:]))


class ChatUsage(CacheCase):
    def test_resent_prompt_is_cached_up_to_its_last_chunk_boundary(self) -> None:
        messages = [{"role": "user", "content": QUESTION * 3}]
        first, second = self.chat(messages), self.chat(messages)
        n = first["usage"]["prompt_tokens"]
        self.assertEqual(first["usage"]["prompt_tokens_details"], {"cached_tokens": 0})
        self.assertEqual(second["usage"]["prompt_tokens_details"], {"cached_tokens": last_boundary(n)})
        # cached tokens are still prompt tokens, and the reply is the one a full read gives
        self.assertEqual(second["usage"]["prompt_tokens"], n)
        self.assertEqual(second["usage"]["total_tokens"], n + second["usage"]["completion_tokens"])
        self.assertEqual(second["choices"][0]["message"]["content"], first["choices"][0]["message"]["content"])

    def test_stream_usage_reports_cached_tokens(self) -> None:
        body = chat_body(QUESTION * 3 + emit("Hà Nội"), stream=True, stream_options={"include_usage": True})
        first = self.srv.sse("/v1/chat/completions", body)[-2][1]["usage"]
        second = self.srv.sse("/v1/chat/completions", body)[-2][1]["usage"]
        self.assertEqual(first["prompt_tokens_details"], {"cached_tokens": 0})
        self.assertEqual(second["prompt_tokens_details"], {"cached_tokens": last_boundary(second["prompt_tokens"])})

    def test_next_turn_continues_from_the_previous_prompt(self) -> None:
        turn1 = [{"role": "user", "content": QUESTION * 3}]
        first = self.chat(turn1)
        reply = first["choices"][0]["message"]["content"]
        second = self.chat(turn1 + [{"role": "assistant", "content": reply}, {"role": "user", "content": "and of Laos?"}])
        cached = second["usage"]["prompt_tokens_details"]["cached_tokens"]
        self.assertEqual(cached % CHUNK, 0)
        # the first prompt's deepest checkpoint lies in its last chunk; the engine cannot have cached more than it read
        self.assertGreater(cached, self.shared_prefix() - 2 * CHUNK)
        self.assertLessEqual(cached, first["usage"]["prompt_tokens"])

    def test_other_conversation_continues_from_the_shared_system_prompt(self) -> None:
        system = {"role": "system", "content": "You are a careful assistant for a travel agency. " * 6}
        self.chat([system, {"role": "user", "content": "Plan three days in Huế. " * 4}])
        other = self.chat([system, {"role": "user", "content": "Is Đà Lạt cold in December? " * 4}])
        shared = self.shared_prefix()
        cached = other["usage"]["prompt_tokens_details"]["cached_tokens"]
        self.assertGreater(shared, 8 * CHUNK)
        # checkpoints inside a prompt sit on power-of-two chunk boundaries, so more than half of the shared part is cached
        self.assertGreater(cached, shared // 2)
        self.assertLessEqual(cached, shared)


class OtherApis(CacheCase):
    def test_responses_usage_reports_cached_tokens(self) -> None:
        body = {"model": "mock", "input": QUESTION * 3 + emit("Hà Nội")}
        first = self.srv.post("/v1/responses", body)[2]["usage"]
        second = self.srv.post("/v1/responses", body)[2]["usage"]
        cached = last_boundary(first["input_tokens"])
        self.assertEqual(first["input_tokens_details"], {"cached_tokens": 0})
        self.assertEqual(second["input_tokens_details"], {"cached_tokens": cached})
        self.assertEqual(second["input_tokens"], first["input_tokens"])

        events = self.srv.sse("/v1/responses", {**body, "stream": True})
        done = [data for name, data in events if name == "response.completed"]
        self.assertEqual(done[0]["response"]["usage"]["input_tokens_details"], {"cached_tokens": cached})

    def test_anthropic_usage_counts_cached_tokens_apart_from_input_tokens(self) -> None:
        body = {"model": "mock", "max_tokens": 512, "messages": [{"role": "user", "content": QUESTION * 3 + emit("Hà Nội")}]}
        first = self.srv.post("/v1/messages", body)[2]["usage"]
        second = self.srv.post("/v1/messages", body)[2]["usage"]
        n = first["input_tokens"]
        cached = last_boundary(n)
        self.assertEqual((first["cache_read_input_tokens"], first["cache_creation_input_tokens"]), (0, 0))
        self.assertEqual(second, {
            "input_tokens": n - cached,
            "output_tokens": first["output_tokens"],
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": cached,
        })

        events = self.srv.sse("/v1/messages", {**body, "stream": True})
        final = [data for name, data in events if name == "message_delta"][0]["usage"]
        self.assertEqual((final["input_tokens"], final["cache_read_input_tokens"]), (n - cached, cached))


class Counters(CacheCase):
    def test_health_and_slots_report_the_engine_cache(self) -> None:
        messages = [{"role": "user", "content": QUESTION * 3}]
        n = self.chat(messages)["usage"]["prompt_tokens"]
        self.chat(messages)
        # /health shows the counters the engine last sent; they follow a finished request within moments
        deadline = time.monotonic() + 5.0
        while True:
            status, health = self.srv.get("/health")
            self.assertEqual(status, 200)
            cache = health["cache"]
            if cache.get("hits") == 1 or time.monotonic() > deadline:
                break
            time.sleep(0.01)
        self.assertEqual(
            {k: cache[k] for k in ("enabled", "ram_mib", "hits", "misses", "cached_tokens", "entries", "evictions")},
            {"enabled": True, "ram_mib": 64, "hits": 1, "misses": 1, "cached_tokens": last_boundary(n), "entries": 1, "evictions": 0},
        )
        self.assertGreater(cache["ram_bytes"], 0)
        self.assertEqual((cache["checkpoint_mib"], cache["kv_bytes_per_token"]), (1.0, 0))  # sizes from the engine's startup report
        status, slots = self.srv.get("/slots")
        self.assertEqual(status, 200)
        self.assertEqual(slots["cache"], cache)
        self.assertEqual(slots["cache"]["slot_hits"], 1)  # the slot that read the prompt still held it

    def test_health_does_not_wait_for_a_busy_engine(self) -> None:
        srv = Server(slots=1, step_ms=1, engine_args=("--cache-ram", "64", "--prefill-chunk", "4096", "--prefill-ms", "1500"))
        try:
            request = threading.Thread(target=lambda: srv.post("/v1/chat/completions", chat_body(QUESTION, max_tokens=2)))
            request.start()
            time.sleep(0.4)  # the engine is inside its one prefill step and answers nothing until it ends
            t0 = time.monotonic()
            status, health = srv.get("/health")
            waited = time.monotonic() - t0
            request.join()
        finally:
            srv.close()
        self.assertEqual(status, 200)
        self.assertLess(waited, 0.5)
        self.assertEqual((health["cache"]["hits"], health["cache"]["misses"]), (0, 0))  # as the engine reported at startup


class Eviction(CacheCase):
    server_kw = {"slots": 2, "step_ms": 1, "engine_args": cache_args(ram=2)}

    def test_small_budget_evicts_the_oldest_prompt(self) -> None:
        prompts = [[{"role": "user", "content": f"{topic} " * 20}] for topic in ("rivers", "mountains", "islands")]
        for messages in prompts:
            self.chat(messages)
        cache = self.srv.get("/slots")[1]["cache"]
        self.assertGreater(cache["evictions"], 0)
        self.assertLessEqual(cache["ram_bytes"], 2 << 20)
        newest = self.chat(prompts[2])["usage"]
        self.assertEqual(newest["prompt_tokens_details"], {"cached_tokens": last_boundary(newest["prompt_tokens"])})
        oldest = self.chat(prompts[0])["usage"]
        self.assertLess(oldest["prompt_tokens_details"]["cached_tokens"], last_boundary(oldest["prompt_tokens"]))


class CacheOff(CacheCase):
    server_kw = {"slots": 2, "step_ms": 1}

    def test_engine_without_cache_reports_no_cached_tokens(self) -> None:
        messages = [{"role": "user", "content": QUESTION * 3}]
        self.chat(messages)
        usage = self.chat(messages)["usage"]
        self.assertEqual(set(usage), {"prompt_tokens", "completion_tokens", "total_tokens"})
        anthropic = self.srv.post("/v1/messages", {"model": "mock", "max_tokens": 64, "messages": messages})[2]["usage"]
        self.assertEqual(set(anthropic), {"input_tokens", "output_tokens"})
        self.assertEqual(self.srv.get("/health")[1]["cache"], {"enabled": False})
        self.assertEqual(self.srv.get("/slots")[1]["cache"], {"enabled": False})


class EngineFlags(unittest.TestCase):
    def engine_cmd(self, **kw: Any) -> List[str]:
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "qwen4_fast_iq").touch()
            with mock.patch.object(harness.serve.sys, "platform", "linux"), \
                 mock.patch.object(harness.serve, "detect_nvidia_gpu", return_value=("RTX 3090", 24576, 8)):
                cmd, _desc = harness.serve.build_default_engine_cmd(
                    repo_root=Path(root), models_dir=Path(root) / "models", track="ud_iq4_xs", prec_flag="--fp6",
                    max_seq=None, kv_mode=None, expert_profile=None, **kw)
        return cmd

    def flag(self, cmd: List[str], name: str) -> str:
        return cmd[cmd.index(name) + 1]

    def test_cache_flags_reach_the_engine(self) -> None:
        cmd = self.engine_cmd(slots=4, cache_ram=512, ctx_checkpoints=4)
        self.assertEqual((self.flag(cmd, "--cache-ram"), self.flag(cmd, "--ctx-checkpoints")), ("512", "4"))

    def test_cache_ram_zero_is_passed_on_to_turn_the_cache_off(self) -> None:
        self.assertEqual(self.flag(self.engine_cmd(cache_ram=0), "--cache-ram"), "0")

    def test_unset_flags_leave_the_engine_defaults(self) -> None:
        cmd = self.engine_cmd()
        self.assertNotIn("--cache-ram", cmd)
        self.assertNotIn("--ctx-checkpoints", cmd)


if __name__ == "__main__":
    unittest.main()
