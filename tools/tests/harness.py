"""Shared fixtures: tools/serve.py running in-process against tools/tests/mock_engine.py, no GPU or model files."""

from __future__ import annotations

import http.client
import json
import os
import socket
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent))

import serve  # noqa: E402

MOCK_ENGINE = str(TESTS_DIR / "mock_engine.py")

SPECIAL_IDS = {
    "<|im_end|>": serve.STOP_TOKEN_IM_END,
    "<|endoftext|>": serve.STOP_TOKEN_EOS,
    "<think>": serve.TOK_THINK_START,
    "</think>": serve.TOK_THINK_END,
    "<tool_call>": serve.TOK_TOOL_CALL_START,
    "</tool_call>": serve.TOK_TOOL_CALL_END,
}
SPECIAL_TEXT = {v: k for k, v in SPECIAL_IDS.items()}


def text_ids(text: str) -> List[int]:
    """Token ids of `text` under the mock convention: one id per character, special tokens as their Qwen4 ids."""
    ids: List[int] = []
    i = 0
    while i < len(text):
        for tok, tid in SPECIAL_IDS.items():
            if text.startswith(tok, i):
                ids.append(tid)
                i += len(tok)
                break
        else:
            ids.append(ord(text[i]))
            i += 1
    return ids


def emit(text: str) -> str:
    """Prompt directive that makes the mock engine answer with exactly `text`."""
    return "[[emit:" + ",".join(map(str, text_ids(text))) + "]]"


class FakeTokenizer:
    """One token per character; renders a ChatML-like prompt and remembers every rendered prompt."""

    def __init__(self) -> None:
        self.prompts: List[str] = []

    def convert_tokens_to_ids(self, tok: str) -> int:
        return SPECIAL_IDS.get(tok, -1)

    def apply_chat_template(self, messages: List[Dict[str, Any]], tools: Any = None, **_kw: Any) -> List[int]:
        parts: List[str] = []
        if tools:
            parts.append("<tools>" + json.dumps(tools, ensure_ascii=False) + "</tools>\n")
        for m in messages:
            content = m.get("content")
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
            parts.append(f"<|im_start|>{m.get('role')}\n{content}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        text = "".join(parts)
        self.prompts.append(text)
        return [ord(c) for c in text]

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return "".join(SPECIAL_TEXT.get(i) or chr(i) for i in ids)


def make_worker(
    slots: int = 2,
    step_ms: float = 2.0,
    max_queue: int = 32,
    queue_timeout: float = 30.0,
    sampling: bool = False,
    engine_args: Tuple[str, ...] = (),
) -> Tuple["serve.EngineWorker", str]:
    """EngineWorker on a mock engine, and the path of the file where the engine logs each command it receives."""
    fd, log_path = tempfile.mkstemp(prefix="q4mock_", suffix=".log")
    os.close(fd)
    cmd = [sys.executable, MOCK_ENGINE, "--serve-stdin", "--slots", str(slots), "--step-ms", str(step_ms),
           "--log", log_path, *engine_args]
    worker = serve.EngineWorker(cmd, default_mode="hybrid", sampling_enabled=sampling,
                                max_queue=max_queue, queue_timeout=queue_timeout)
    return worker, log_path


def wait_until(cond: Callable[[], bool], timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.01)
    return cond()


def read_log(path: str) -> List[str]:
    with open(path, encoding="utf-8") as f:
        return f.read().splitlines()


class Server:
    """serve.py's HTTP handler on 127.0.0.1:<free port>, backed by a mock engine."""

    def __init__(self, reasoning: str = "off", **worker_kw: Any) -> None:
        self.worker, self.log_path = make_worker(**worker_kw)
        self.tok = FakeTokenizer()
        self.ctx = serve.ServerContext(
            worker=self.worker,
            tokenizer=self.tok,
            model_id="mock",
            default_reasoning_effort=reasoning,
            default_max_tokens=4096,
            backend_desc="mock",
            max_seq=self.worker.slot_ctx,
        )
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(self.ctx))
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.worker.stop()
        os.unlink(self.log_path)

    def engine_log(self) -> List[str]:
        return read_log(self.log_path)

    def slots(self) -> Dict[str, Any]:
        return self.worker.slot_status()

    def request(self, method: str, path: str, body: Optional[Dict[str, Any]] = None, timeout: float = 20.0):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            raw = json.dumps(body).encode() if body is not None else None
            conn.request(method, path, body=raw, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            data = resp.read()
            return resp.status, dict(resp.getheaders()), data
        finally:
            conn.close()

    def get(self, path: str) -> Tuple[int, Dict[str, Any]]:
        status, _headers, data = self.request("GET", path)
        return status, json.loads(data)

    def post(self, path: str, body: Dict[str, Any], timeout: float = 20.0) -> Tuple[int, Dict[str, str], Dict[str, Any]]:
        status, headers, data = self.request("POST", path, body, timeout)
        return status, headers, json.loads(data)

    def sse(self, path: str, body: Dict[str, Any], timeout: float = 20.0) -> List[Tuple[str, Any]]:
        """POST and read a whole SSE reply: [(event name or '', parsed data or '[DONE]'), ...]."""
        status, _headers, data = self.request("POST", path, body, timeout)
        if status != 200:
            raise AssertionError(f"HTTP {status}: {data[:300]!r}")
        events: List[Tuple[str, Any]] = []
        for block in data.decode("utf-8").split("\n\n"):
            name, payload = "", None
            for line in block.splitlines():
                if line.startswith("event:"):
                    name = line[6:].strip()
                elif line.startswith("data:"):
                    payload = line[5:].strip()
            if payload is not None:
                events.append((name, payload if payload == "[DONE]" else json.loads(payload)))
        return events

    def open_raw(self, path: str, body: Dict[str, Any]) -> socket.socket:
        """Send a POST on a bare socket and return it, so a test can hang up mid-request."""
        raw = json.dumps(body).encode()
        sock = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        sock.sendall(
            f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(raw)}\r\n\r\n".encode() + raw
        )
        return sock


def chat_body(user: str, **extra: Any) -> Dict[str, Any]:
    return {"model": "mock", "messages": [{"role": "user", "content": user}], **extra}


def stream_text(events: List[Tuple[str, Any]], key: str = "content") -> str:
    """Concatenated `key` deltas of an OpenAI chat SSE reply."""
    return "".join(
        ev["choices"][0]["delta"].get(key) or ""
        for _name, ev in events
        if isinstance(ev, dict) and ev.get("choices")
    )
