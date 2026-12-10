"""`response_format` on /v1/chat/completions: the JSON extractor, the added instruction, stream and non-stream."""

from __future__ import annotations

import glob
import json
import unittest
from typing import Any, Dict, List

import harness
from harness import Server, chat_body, emit, stream_text

serve = harness.serve
extract = serve.extract_json_text

# Replies qwen4 gave to a json_object classify request (schema: {"data": {"id": str, "name": str}}).
RECORDED = [
    '```json\n{\n  "data": {\n    "id": "l1",\n    "name": "Hỏi giá / hỏi thông tin"\n  }\n}\n```',
    '```json\n{\n  "data": { "id": "l4", "name": "Khiếu nại / hỗ trợ sau mua" }\n}\n```',
    '```json\n{\n  "data": {\n    "id": "l4",\n    "name": "Khiếu nại / hỗ trợ sau mua"\n  }\n}\n```\n\n'
    '**Lý do:** Khách gửi ID game (`9720817`) và yêu cầu "Check" — tức là đang ở bước {B3/B4} trong quy trình.',
    '```json\n{\n  "data": { "id": "l1", "name": "Hỏi giá / hỏi thông tin" }\n}\n```\n\n'
    "**Giải thích:** Người mua chỉ mới \"tham khảo\" dịch vụ/chính sách.",
]
CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {"data": {"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}},
                            "required": ["id", "name"]}},
    "required": ["data"],
}


def is_classify_answer(text: str) -> bool:
    data = json.loads(text).get("data")
    return isinstance(data, dict) and isinstance(data.get("id"), str) and isinstance(data.get("name"), str)


class Extractor(unittest.TestCase):
    def test_recorded_fenced_replies_become_the_classify_object(self) -> None:
        for reply in RECORDED:
            cleaned = extract(reply, "object")
            self.assertIsNotNone(cleaned, reply)
            self.assertTrue(is_classify_answer(cleaned), cleaned)

    def test_every_recorded_qeval_classify_output_with_an_object_parses(self) -> None:
        files = sorted(glob.glob("/tmp/qeval/camp-q4*.json"))
        if not files:
            self.skipTest("/tmp/qeval/camp-q4*.json not present")
        checked = 0
        for path in files:
            with open(path, encoding="utf-8") as f:
                for item in json.load(f):
                    content = item.get("content") or ""
                    if item.get("kind") != "classify" or "{" not in content:
                        continue
                    cleaned = extract(content, "object")
                    self.assertIsNotNone(cleaned, f"{path} {item.get('id')}: {content[:200]!r}")
                    self.assertTrue(is_classify_answer(cleaned), f"{path} {item.get('id')}: {cleaned!r}")
                    checked += 1
        self.assertGreater(checked, 0)

    def test_plain_json_is_returned_as_is(self) -> None:
        self.assertEqual(extract('  {"a": 1}\n', "object"), '{"a": 1}')
        self.assertEqual(extract("[1, 2]", "array"), "[1, 2]")
        self.assertEqual(extract('"just a string"'), '"just a string"')

    def test_fenced_answer_is_found_when_no_bracket_comes_before_the_fence(self) -> None:
        self.assertEqual(extract('```\n[{"a": 1}]\n```\ntrailing', "array"), '[{"a": 1}]')
        self.assertEqual(extract('Kết quả:\n```json\n{"id": "l1"}\n```\nXem thêm {B3} và [1].', "object"), '{"id": "l1"}')
        self.assertEqual(extract('Đây:\n```json\n[1, 2]\n```'), "[1, 2]")
        self.assertEqual(extract('```json\r\n{"id": "l1"}\r\n```', "object"), '{"id": "l1"}')
        self.assertEqual(extract('```json {"id": "l1"}```', "object"), '{"id": "l1"}')
        # The closing fence was never written.
        self.assertEqual(extract('```json\n{"id": "l1"}\n', "object"), '{"id": "l1"}')

    def test_fence_after_a_bracket_is_not_taken_as_the_answer(self) -> None:
        # The fence may follow the answer or sit inside it; brackets before it may be prose. None either way.
        self.assertIsNone(extract('Theo mẫu {id, name}:\n```json\n{"id": "l1"}\n```', "object"))
        self.assertIsNone(extract(
            '{"data": {"id": "l2", "name": "Muốn mua"}}\nVí dụ khác:\n```json\n{"id": "l9"}\n```', "object"))
        self.assertIsNone(extract('{"data": {"id": "l2"},}\n```json\n{"x": 1}\n```', "object"))
        self.assertIsNone(extract('{"reply": "Dùng:\n```json\n{"a": 1}\n```\nnhé", "ok": true}', "object"))

    def test_unfenced_answer_is_found_between_prose_without_brackets(self) -> None:
        text = '{"note": "use } and ] and \\" freely", "ok": true}'
        self.assertEqual(extract("Result: " + text + " done", "object"), text)
        self.assertEqual(extract('Đây là kết quả:\n{"id": "l1"}\nHy vọng giúp ích!', "object"), '{"id": "l1"}')
        self.assertEqual(extract("Các nhãn: [1, 2]. Hết", "array"), "[1, 2]")

    def test_without_a_wanted_kind_only_the_whole_reply_or_a_fence_counts(self) -> None:
        self.assertIsNone(extract('x {"a": 1} y'))
        self.assertIsNone(extract('Theo [1]: {"a": 1}'))

    def test_value_inside_a_value_of_the_other_kind_gives_none(self) -> None:
        self.assertIsNone(extract('[{"a": 1}]', "object"))
        self.assertIsNone(extract('["x]", {"a": 1}]', "object"))
        self.assertIsNone(extract('{"k": [1, 2]}', "array"))
        self.assertIsNone(extract('{k: [1, 2]}', "array"))
        # A prose bracket of the other kind before the answer cannot be told from an enclosing one.
        self.assertIsNone(extract('Theo nguồn [1] và [2]: {"id": "l1"}', "object"))

    def test_broken_answer_never_yields_a_value_nested_in_it(self) -> None:
        frag = '{"id": "l2", "name": "Muốn mua / chốt đơn"}'
        for reply in (
            # A stray quote, then a string holding a bracket.
            '{"r": "a" b", "c": "}", "data": {"id": "l1", "name": "x"}}',
            '{"r": "27" inch", "tags": ["x]", "y"], "data": {"id": "l1", "name": "x"}}',
            '{"reason": "màn 27" ok", "note": "a}b", "data": ' + frag + "}",
            # An outer object that is not JSON.
            "{data: " + frag + "}",
            "{'data': " + frag + "}",
            '{\n  // classify\n  "data": ' + frag + "\n}",
            '{ ... , "data": ' + frag + "}",
            "```json\n{data: " + frag + "}\n```",
            # A broken first fence, valid JSON after it.
            '```json\n{"data": {"id": "l2", "name": "x"},}\n```\nVí dụ khác: {"id": "l9"}',
            '```json\n{"data": {"id": "l2"},}\n```\n```json\n{"x": 1}\n```',
            # Earlier shapes of the same mistake.
            '{"items": [{"a": 1}, {"b": 2},]}',
            '{"reply": "ok", "meta": {"k": 1}, "tags": ["a" "b"]}',
            '{"reply": "Màn hình 27" rất đẹp", "data": {"id": "l1", "name": "x"}}',
            '{"a": [1}  {"b": 2}',
            '[\n  {"a": 1},\n  {"b": 2',
            # Cut off.
            '```json\n{"data": {"id": "l1", "name": "Hỏi',
            '{"data": {"id": "l1", "name": "x"}, "more": [',
        ):
            self.assertIsNone(extract(reply, "object"), reply)
        self.assertIsNone(extract("[\n  [1, 2],\n  [3, 4],\n]", "array"))

    def test_more_than_one_candidate_gives_none(self) -> None:
        # Nothing says which is the answer.
        self.assertIsNone(extract('{"a": 1} {"b": 2}', "object"))
        self.assertIsNone(extract('Template {name} -> {"a": 1}', "object"))

    def test_brackets_nested_past_the_parser_limit_give_none(self) -> None:
        self.assertIsNone(extract("[" * 20000, "object"))
        self.assertIsNone(extract("[" * 200000, "array"))

    def test_no_json_gives_none(self) -> None:
        self.assertIsNone(extract("Tôi không chắc.", "object"))
        self.assertIsNone(extract("", "object"))

    def test_wrong_root_kind_gives_none(self) -> None:
        self.assertIsNone(extract("[1, 2, 3]", "object"))
        self.assertIsNone(extract('```json\n[{"a": 1}]\n```', "object"))


class RequestParsing(unittest.TestCase):
    def test_text_and_absent_mean_no_json_mode(self) -> None:
        self.assertIsNone(serve.parse_response_format(None))
        self.assertIsNone(serve.parse_response_format({"type": "text"}))

    def test_json_schema_keeps_name_schema_and_root_kind(self) -> None:
        fmt = serve.parse_response_format({"type": "json_schema", "json_schema": {
            "name": "labels", "strict": True, "schema": {"type": "array", "items": {"type": "string"}}}})
        self.assertEqual((fmt["type"], fmt["want"], fmt["name"]), ("json_schema", "array", "labels"))
        self.assertEqual(fmt["schema"]["items"], {"type": "string"})

    def test_malformed_values_are_rejected(self) -> None:
        for bad in ("json_object", {"type": "xml"}, {"type": "json_schema"}, {"type": "json_schema", "json_schema": {"schema": 3}}):
            with self.assertRaises(ValueError):
                serve.parse_response_format(bad)

    def test_instruction_joins_an_existing_system_message_or_becomes_one(self) -> None:
        fmt = serve.parse_response_format({"type": "json_object"})
        original = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}]
        out = serve.add_json_instruction(original, fmt)
        self.assertTrue(out[0]["content"].startswith("Be brief.\n\nRespond with exactly one valid JSON object"))
        self.assertEqual(original[0]["content"], "Be brief.")
        self.assertEqual(len(out), 2)

        out = serve.add_json_instruction([{"role": "user", "content": "hi"}], fmt)
        self.assertEqual([m["role"] for m in out], ["system", "user"])


class ChatWithResponseFormat(unittest.TestCase):
    def setUp(self) -> None:
        self.srv = Server(slots=2, step_ms=1)

    def tearDown(self) -> None:
        self.srv.close()

    def post(self, reply: str, **extra: Any):
        return self.srv.post("/v1/chat/completions", chat_body(emit(reply), **extra))

    def test_json_object_returns_only_the_json(self) -> None:
        status, headers, body = self.post(RECORDED[2], response_format={"type": "json_object"})
        self.assertEqual(status, 200)
        content = body["choices"][0]["message"]["content"]
        self.assertEqual(json.loads(content), {"data": {"id": "l4", "name": "Khiếu nại / hỗ trợ sau mua"}})
        self.assertEqual(body["qwen4_response_format"], {"type": "json_object", "valid_json": True})
        self.assertEqual(headers["X-Qwen4-Response-Format"], "json")
        self.assertIn("Respond with exactly one valid JSON object", self.srv.tok.prompts[-1])

    def test_json_schema_puts_the_schema_in_the_prompt(self) -> None:
        fmt = {"type": "json_schema", "json_schema": {"name": "classify", "strict": True, "schema": CLASSIFY_SCHEMA}}
        _s, _h, body = self.post(RECORDED[0], response_format=fmt)
        self.assertTrue(is_classify_answer(body["choices"][0]["message"]["content"]))
        prompt = self.srv.tok.prompts[-1]
        self.assertIn("JSON Schema `classify`", prompt)
        self.assertIn(json.dumps(CLASSIFY_SCHEMA, ensure_ascii=False), prompt)

    def test_reasoning_stays_out_of_the_json(self) -> None:
        reply = "Khách hỏi giá nên là {l1}.</think>\n\n" + RECORDED[3]
        _s, _h, body = self.post(reply, response_format={"type": "json_object"}, reasoning_effort="high")
        msg = body["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "Khách hỏi giá nên là {l1}.")
        self.assertEqual(json.loads(msg["content"]), {"data": {"id": "l1", "name": "Hỏi giá / hỏi thông tin"}})

    def test_stream_sends_reasoning_live_and_the_json_as_one_final_delta(self) -> None:
        reply = "thinking it over " * 4 + "</think>\n\n" + RECORDED[2]
        events = self.srv.sse("/v1/chat/completions", chat_body(
            emit(reply), stream=True, reasoning_effort="high", response_format={"type": "json_object"}))
        deltas: List[Dict[str, Any]] = [ev["choices"][0]["delta"] for _n, ev in events
                                        if isinstance(ev, dict) and ev.get("choices")]
        reasoning_at = [i for i, d in enumerate(deltas) if d.get("reasoning_content")]
        content_at = [i for i, d in enumerate(deltas) if d.get("content")]
        self.assertGreater(len(reasoning_at), 3)
        self.assertEqual(len(content_at), 1)
        self.assertGreater(content_at[0], reasoning_at[-1])
        self.assertEqual(json.loads(deltas[content_at[0]]["content"]),
                         {"data": {"id": "l4", "name": "Khiếu nại / hỗ trợ sau mua"}})
        self.assertEqual(stream_text(events, "reasoning_content"), ("thinking it over " * 4))
        final = events[-2][1]
        self.assertEqual(final["choices"][0]["finish_reason"], "stop")
        self.assertEqual(final["qwen4_response_format"], {"type": "json_object", "valid_json": True})

    def test_reply_without_json_comes_back_unchanged_and_flagged(self) -> None:
        raw = "Xin lỗi, tôi không phân loại được tin nhắn này."
        _s, headers, body = self.post(raw, response_format={"type": "json_object"})
        self.assertEqual(body["choices"][0]["message"]["content"], raw)
        self.assertEqual(body["qwen4_response_format"], {"type": "json_object", "valid_json": False})
        self.assertEqual(headers["X-Qwen4-Response-Format"], "extraction-failed")

        events = self.srv.sse("/v1/chat/completions", chat_body(emit(raw), stream=True, response_format={"type": "json_object"}))
        self.assertEqual(stream_text(events), raw)
        self.assertEqual(events[-2][1]["qwen4_response_format"], {"type": "json_object", "valid_json": False})

    def test_text_format_changes_nothing(self) -> None:
        _s, headers, body = self.post(RECORDED[0], response_format={"type": "text"})
        self.assertEqual(body["choices"][0]["message"]["content"], RECORDED[0])
        self.assertNotIn("qwen4_response_format", body)
        self.assertNotIn("X-Qwen4-Response-Format", headers)
        self.assertNotIn("Respond with exactly one", self.srv.tok.prompts[-1])

    def test_unknown_format_is_a_400_and_takes_no_slot(self) -> None:
        status, _h, body = self.post("x", response_format={"type": "yaml"})
        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["param"], "response_format")
        self.assertEqual(self.srv.engine_log(), [])

    def test_tool_call_reply_is_not_flagged_as_failed_json(self) -> None:
        tool = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}
        reply = "<tool_call>\n<function=lookup>\n<parameter=q>\ngiá\n</parameter>\n</function>\n</tool_call>"
        _s, headers, body = self.post(reply, tools=[tool], response_format={"type": "json_object"})
        self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")
        self.assertNotIn("qwen4_response_format", body)
        self.assertNotIn("X-Qwen4-Response-Format", headers)


if __name__ == "__main__":
    unittest.main()
