"""serve.py HTTP endpoints against the mock engine: concurrent requests, queue limits, disconnects, slot status."""

from __future__ import annotations

import json
import threading
import time
import unittest
from typing import Any, Dict, List

import harness
from harness import Server, chat_body, emit, stream_text, wait_until

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}},
    },
}
TOOL_CALL = (
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nHà Nội\n</parameter>\n"
    "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"
)


class ServerCase(unittest.TestCase):
    server_kw: Dict[str, Any] = {"slots": 4, "step_ms": 1}

    def setUp(self) -> None:
        self.srv = Server(**self.server_kw)

    def tearDown(self) -> None:
        self.srv.close()

    def assert_idle(self) -> None:
        self.assertTrue(wait_until(lambda: self.srv.slots()["busy"] == 0), self.srv.slots())


class ChatCompletions(ServerCase):
    def test_non_stream_reply(self) -> None:
        status, _h, body = self.srv.post("/v1/chat/completions", chat_body(emit("Xin chào!")))
        self.assertEqual(status, 200)
        choice = body["choices"][0]
        self.assertEqual(choice["message"]["content"], "Xin chào!")
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(body["usage"]["completion_tokens"], len("Xin chào!") + 1)
        self.assertEqual(body["usage"]["total_tokens"], body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"])

    def test_stream_reply_with_usage(self) -> None:
        events = self.srv.sse("/v1/chat/completions", chat_body(
            emit("streamed answer"), stream=True, stream_options={"include_usage": True}))
        self.assertEqual(stream_text(events), "streamed answer")
        self.assertEqual(events[-1][1], "[DONE]")
        final = events[-2][1]
        self.assertEqual(final["choices"][0]["finish_reason"], "stop")
        self.assertEqual(final["usage"]["completion_tokens"], len("streamed answer") + 1)

    def test_max_tokens_reports_length(self) -> None:
        _s, _h, body = self.srv.post("/v1/chat/completions", chat_body(emit("0123456789"), max_tokens=4))
        self.assertEqual(body["choices"][0]["message"]["content"], "0123")
        self.assertEqual(body["choices"][0]["finish_reason"], "length")

    def test_reasoning_is_separated_from_content(self) -> None:
        reply = emit("weighing options</think>\n\nfinal answer")
        _s, _h, body = self.srv.post("/v1/chat/completions", chat_body(reply, reasoning_effort="high"))
        msg = body["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "weighing options")
        self.assertEqual(msg["content"].strip(), "final answer")

        events = self.srv.sse("/v1/chat/completions", chat_body(reply, reasoning_effort="high", stream=True))
        self.assertEqual(stream_text(events, "reasoning_content"), "weighing options")
        self.assertEqual(stream_text(events), "final answer")

    def test_tool_call_non_stream_and_stream(self) -> None:
        req = chat_body(emit(TOOL_CALL), tools=[WEATHER_TOOL])
        _s, _h, body = self.srv.post("/v1/chat/completions", req)
        choice = body["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        call = choice["message"]["tool_calls"][0]
        self.assertEqual(call["function"]["name"], "get_weather")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"city": "Hà Nội", "days": 3})

        events = self.srv.sse("/v1/chat/completions", {**req, "stream": True})
        calls = [tc for _n, ev in events if isinstance(ev, dict) and ev.get("choices")
                 for tc in ev["choices"][0]["delta"].get("tool_calls") or []]
        self.assertEqual(len(calls), 1)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Hà Nội", "days": 3})
        self.assertEqual(events[-2][1]["choices"][0]["finish_reason"], "tool_calls")

    def test_stop_string_ends_the_reply_and_cancels_the_rest(self) -> None:
        reply = emit("keep this #" + "x" * 3000)  # 3 s of tokens after the stop string
        t0 = time.monotonic()
        events = self.srv.sse("/v1/chat/completions", chat_body(reply, stream=True, stop=["#"]))
        self.assertLess(time.monotonic() - t0, 1.5)
        self.assertEqual(stream_text(events), "keep this ")
        self.assertEqual(events[-2][1]["choices"][0]["finish_reason"], "stop")
        self.assertTrue(any(line.startswith("CANCEL ") for line in self.srv.engine_log()))
        self.assert_idle()

    def test_prompt_longer_than_the_slot_context_is_rejected(self) -> None:
        status, _h, body = self.srv.post("/v1/chat/completions", chat_body("x" * 33000))
        self.assertEqual(status, 400)
        self.assertIn("maximum context length is 32768", body["error"]["message"])
        self.assertEqual(self.srv.slots()["busy"], 0)


class ConcurrentEndpoints(ServerCase):
    server_kw = {"slots": 4, "step_ms": 3}

    def test_five_mixed_requests_on_four_slots_each_get_their_own_reply(self) -> None:
        texts = {name: f"{name}: " + ch * 40 for name, ch in
                 [("chat", "a"), ("chat_stream", "b"), ("anthropic", "c"), ("anthropic_stream", "d"), ("responses", "e")]}
        got: Dict[str, str] = {}
        errors: List[BaseException] = []
        start = threading.Barrier(len(texts))

        def anthropic_body(text: str, **extra: Any) -> Dict[str, Any]:
            return {"model": "mock", "max_tokens": 512, "messages": [{"role": "user", "content": emit(text)}], **extra}

        def chat() -> str:
            return self.srv.post("/v1/chat/completions", chat_body(emit(texts["chat"])))[2]["choices"][0]["message"]["content"]

        def chat_stream() -> str:
            return stream_text(self.srv.sse("/v1/chat/completions", chat_body(emit(texts["chat_stream"]), stream=True)))

        def anthropic() -> str:
            body = self.srv.post("/v1/messages", anthropic_body(texts["anthropic"]))[2]
            return "".join(b["text"] for b in body["content"] if b["type"] == "text")

        def anthropic_stream() -> str:
            events = self.srv.sse("/v1/messages", anthropic_body(texts["anthropic_stream"], stream=True))
            return "".join(ev["delta"]["text"] for name, ev in events
                           if name == "content_block_delta" and ev["delta"]["type"] == "text_delta")

        def responses() -> str:
            body = self.srv.post("/v1/responses", {"model": "mock", "input": emit(texts["responses"])})[2]
            return "".join(part["text"] for item in body["output"] if item["type"] == "message"
                           for part in item["content"] if part["type"] == "output_text")

        def client(name: str, fn: Any) -> None:
            try:
                start.wait(5)
                got[name] = fn()
            except BaseException as e:  # reported by the main thread
                errors.append(e)

        calls = {"chat": chat, "chat_stream": chat_stream, "anthropic": anthropic,
                 "anthropic_stream": anthropic_stream, "responses": responses}
        threads = [threading.Thread(target=client, args=item) for item in calls.items()]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        self.assertEqual(errors, [])
        self.assertEqual(got, texts)
        self.assertGreater(int(self.srv.worker.engine_stat()["switches"]), 4)
        self.assert_idle()


class QueueLimits(ServerCase):
    server_kw = {"slots": 1, "step_ms": 5, "max_queue": 1, "queue_timeout": 0.4}

    def hold_slot(self) -> Any:
        sock = self.srv.open_raw("/v1/chat/completions", chat_body("[[run:4000]]"))
        self.assertTrue(wait_until(lambda: self.srv.slots()["busy"] == 1))
        return sock

    def test_full_queue_answers_429_and_timed_out_waiter_503(self) -> None:
        holder = self.hold_slot()
        waiter_result: List[Any] = []
        waiter = threading.Thread(target=lambda: waiter_result.append(
            self.srv.post("/v1/chat/completions", chat_body(emit("late")))))
        waiter.start()
        self.assertTrue(wait_until(lambda: self.srv.slots()["queued"] == 1))

        status, headers, body = self.srv.post("/v1/chat/completions", chat_body(emit("no room")))
        self.assertEqual(status, 429)
        self.assertEqual(body["error"]["type"], "rate_limit_error")
        self.assertEqual(body["error"]["code"], "queue_full")
        self.assertEqual(headers["Retry-After"], "5")

        waiter.join(5)
        status, _headers, body = waiter_result[0]
        self.assertEqual(status, 503)
        self.assertEqual(body["error"]["code"], "queue_timeout")
        holder.close()
        self.assert_idle()

    def test_anthropic_endpoint_uses_its_own_error_shape(self) -> None:
        holder = self.hold_slot()
        status, _h, body = self.srv.post("/v1/messages", {
            "model": "mock", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 503)
        self.assertEqual(body, {"type": "error", "error": {"type": "overloaded_error", "message": body["error"]["message"]}})
        holder.close()
        self.assert_idle()


class EngineOutOfSlots(ServerCase):
    """The engine itself refuses a request (`ERR <id> busy`): something else holds one of its slots."""
    server_kw = {"slots": 1, "step_ms": 5, "engine_args": ("--advertise-slots", "2")}

    def test_engine_busy_is_a_503_to_retry_not_a_client_error(self) -> None:
        holder = self.srv.open_raw("/v1/chat/completions", chat_body("[[run:4000]]"))
        self.assertTrue(wait_until(lambda: self.srv.slots()["busy"] == 1))
        status, headers, body = self.srv.post("/v1/chat/completions", chat_body(emit("refused")))
        self.assertEqual(status, 503)
        self.assertEqual(body["error"]["type"], "server_error")
        self.assertEqual(body["error"]["code"], "engine_busy")
        self.assertEqual(headers["Retry-After"], "5")
        status, _h, body = self.srv.post("/v1/messages", {
            "model": "mock", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 503)
        self.assertEqual(body["error"]["type"], "overloaded_error")
        holder.close()
        self.assert_idle()


class Disconnects(ServerCase):
    server_kw = {"slots": 1, "step_ms": 5}

    def test_closing_a_non_stream_request_cancels_it(self) -> None:
        sock = self.srv.open_raw("/v1/chat/completions", chat_body("[[run:4000]]"))  # 20 s if left to finish
        self.assertTrue(wait_until(lambda: self.srv.slots()["busy"] == 1))
        t0 = time.monotonic()
        sock.close()
        self.assert_idle()
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertTrue(any(line.startswith("CANCEL ") for line in self.srv.engine_log()))
        # The freed slot serves the next request straight away.
        self.assertEqual(self.srv.post("/v1/chat/completions", chat_body(emit("next")))[2]["choices"][0]["message"]["content"], "next")

    def test_closing_a_stream_cancels_it(self) -> None:
        sock = self.srv.open_raw("/v1/chat/completions", chat_body("[[run:4000]]", stream=True))
        received = b""
        while b"data: " not in received:
            received += sock.recv(4096)
        sock.close()
        self.assert_idle()
        self.assertTrue(any(line.startswith("CANCEL ") for line in self.srv.engine_log()))

    def test_closing_while_queued_leaves_the_queue(self) -> None:
        holder = self.srv.open_raw("/v1/chat/completions", chat_body("[[run:4000]]"))
        self.assertTrue(wait_until(lambda: self.srv.slots()["busy"] == 1))
        queued = self.srv.open_raw("/v1/chat/completions", chat_body(emit("never sent")))
        self.assertTrue(wait_until(lambda: self.srv.slots()["queued"] == 1))
        queued.close()
        self.assertTrue(wait_until(lambda: self.srv.slots()["queued"] == 0))
        self.assertEqual(self.srv.slots()["busy"], 1)
        holder.close()
        self.assert_idle()


class SlotStatus(ServerCase):
    server_kw = {"slots": 3, "step_ms": 5, "max_queue": 7}

    def test_health_and_slots_report_busy_and_queue(self) -> None:
        holder = self.srv.open_raw("/v1/chat/completions", chat_body("[[run:4000]]"))
        self.assertTrue(wait_until(lambda: self.srv.slots()["busy"] == 1))
        status, health = self.srv.get("/health")
        self.assertEqual(status, 200)
        self.assertEqual({k: health["slots"][k] for k in ("total", "busy", "free", "queued", "max_queue")},
                         {"total": 3, "busy": 1, "free": 2, "queued": 0, "max_queue": 7})
        status, slots = self.srv.get("/slots")
        self.assertEqual(status, 200)
        self.assertEqual((slots["total"], slots["busy"], slots["slot_ctx"]), (3, 1, 32768))
        self.assertEqual(slots["engine"]["busy"], "1")
        self.assertEqual((slots["vram"]["expert_offload"], slots["vram"]["experts_resident"]), ("none", "10240/10240"))
        holder.close()
        self.assert_idle()


if __name__ == "__main__":
    unittest.main()
