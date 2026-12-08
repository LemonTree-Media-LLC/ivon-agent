# AI_OWNED
"""AnthropicProvider against a fake Messages client, offline: requests as Claude's API wants
them, turns as the loop wants them.

	.venv/bin/python -m pytest tests/test_anthropic.py
"""
import json
from types import SimpleNamespace as NS

import anthropic
import pytest

from agent_loop import providers
from agent_loop.loop import AnswerStream
from agent_loop.providers import AnthropicProvider, default_model, is_retryable, make_provider

MODEL = "claude-haiku-5-5"
TOOLS = [
	{"type": "function", "name": "find", "description": "Find moments.",
	 "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}},
	{"type": "function", "name": "done", "description": "Answer.",
	 "parameters": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}},
]


class FakeUsage:
	def __init__(self, **kw):
		self.kw = kw

	def model_dump(self):
		return dict(self.kw)


class FakeStream:
	def __init__(self, events):
		self.events = events

	def __enter__(self):
		return iter(self.events)

	def __exit__(self, *exc):
		return False


class FakeClient:
	def __init__(self, reply):
		self.calls = []
		self.reply = reply
		self.messages = NS(create=self.create)

	def create(self, **kw):
		self.calls.append(kw)
		return FakeStream(self.reply) if kw.get("stream") else self.reply


def message(*content, stop="tool_use", **usage):
	usage = {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 0,
	         "cache_creation_input_tokens": 0, **usage}
	return NS(content=list(content), stop_reason=stop, usage=FakeUsage(**usage))


def provider(reply, **kw):
	return AnthropicProvider(client=FakeClient(reply), **kw)


def test_a_tool_call_comes_back_as_the_loops_tool_call_with_its_cost():
	p = provider(message(NS(type="text", text="Looking."),
	                     NS(type="tool_use", id="toolu_1", name="find", input={"q": "horse"}),
	                     cache_read_input_tokens=900, cache_creation_input_tokens=0))
	turn = p.generate("Where is the horse?", MODEL, TOOLS, tool_choice="required")
	sent = p.client.calls[0]
	assert sent["tool_choice"] == {"type": "any"}
	assert sent["tools"][0] == {"name": "find", "description": "Find moments.",
	                            "input_schema": TOOLS[0]["parameters"]}
	assert "eager_input_streaming" not in sent["tools"][0]  # only when streaming
	assert sent["messages"] == [{"role": "user", "content": [{"type": "text", "text": "Where is the horse?"}]}]
	assert turn.text == "Looking."
	assert [(c.id, c.name, json.loads(c.arguments)) for c in turn.tool_calls] == [("toolu_1", "find", {"q": "horse"})]
	assert turn.stop_reason == "completed"
	# Claude counts cache reads apart from input; the loop counts them inside it.
	assert (turn.usage.input_tokens, turn.usage.cached_input_tokens, turn.usage.output_tokens) == (1000, 900, 20)
	assert turn.usage.cost_usd == pytest.approx((100 * 0.10 + 900 * 0.01 + 20 * 0.50) / 1e6)


def test_tool_choice_auto_and_none_and_no_tools():
	for choice, want in [(None, {"type": "auto"}), ("auto", {"type": "auto"}), ("none", {"type": "none"})]:
		p = provider(message(NS(type="text", text="ok"), stop="end_turn"))
		p.generate("hi", MODEL, TOOLS, tool_choice=choice)
		assert p.client.calls[0]["tool_choice"] == want
	p = provider(message(NS(type="text", text="ok"), stop="end_turn"))
	turn = p.generate("hi", MODEL, None)
	assert "tools" not in p.client.calls[0] and "tool_choice" not in p.client.calls[0]
	assert turn.tool_calls is None and turn.text == "ok"


def test_history_becomes_system_and_alternating_blocks():
	history = [
		{"role": "system", "content": "You are Ivon."},
		{"role": "user", "content": "Who rides?"},
		{"role": "assistant", "content": "Checking."},
		{"type": "function_call", "call_id": "call.1", "name": "find", "arguments": '{"q": "ride"}'},
		{"type": "function_call", "call_id": "call_2", "name": "find", "arguments": '{"q": "horse'},  # cut off
		{"type": "function_call_output", "call_id": "call.1", "output": "3 a_1f 0:12-0:20 riding"},
		{"type": "function_call_output", "call_id": "call_2", "output": ""},
		{"role": "user", "content": "Keep going."},
	]
	system, chat = AnthropicProvider._to_messages(history)
	assert system == "You are Ivon."
	assert [m["role"] for m in chat] == ["user", "assistant", "user"]
	assert chat[1]["content"] == [
		{"type": "text", "text": "Checking."},
		{"type": "tool_use", "id": "call_1", "name": "find", "input": {"q": "ride"}},
		{"type": "tool_use", "id": "call_2", "name": "find", "input": {"truncated": '{"q": "horse'}},
	]
	assert chat[2]["content"] == [
		{"type": "tool_result", "tool_use_id": "call_1", "content": "3 a_1f 0:12-0:20 riding"},
		{"type": "tool_result", "tool_use_id": "call_2"},
		{"type": "text", "text": "Keep going."},
	]


def test_images_become_image_blocks_and_respect_the_limit():
	jpeg = {"type": "input_image", "image_url": "data:image/jpeg;base64,QUJD"}
	web = {"type": "input_image", "image_url": "https://example.com/f.png"}
	p = provider(message(NS(type="text", text="a tape"), stop="end_turn"))
	p.generate([{"role": "user", "content": [{"type": "input_text", "text": "What is it?"}, jpeg, web]}], MODEL, TOOLS)
	assert p.client.calls[0]["messages"][0]["content"] == [
		{"type": "text", "text": "What is it?"},
		{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJD"}},
		{"type": "image", "source": {"type": "url", "url": "https://example.com/f.png"}},
	]
	with pytest.raises(ValueError, match="at most 8 images"):
		p.generate([{"role": "user", "content": [jpeg] * 9}], MODEL, TOOLS)


def test_effort_and_thinking(monkeypatch):
	monkeypatch.delenv("REASONING_EFFORT", raising=False)
	cases = [({}, None, {"type": "adaptive"}, None),
	         ({"reasoning_effort": "low"}, None, {"type": "adaptive"}, {"effort": "low"}),
	         ({"reasoning_effort": "low"}, True, {"type": "adaptive"}, {"effort": "high"}),
	         ({"reasoning_effort": "max"}, False, {"type": "disabled"}, {"effort": "low"})]
	for kw, thinking, want_thinking, want_config in cases:
		p = provider(message(NS(type="text", text="ok"), stop="end_turn"), **kw)
		p.generate("hi", MODEL, TOOLS, thinking=thinking)
		sent = p.client.calls[0]
		assert sent["thinking"] == want_thinking
		assert sent.get("output_config") == want_config
		assert not {"temperature", "top_p", "top_k"} & set(sent)  # Haiku 5.5 rejects them
	monkeypatch.setenv("REASONING_EFFORT", "medium")
	p = provider(message(NS(type="text", text="ok"), stop="end_turn"))
	p.generate("hi", MODEL, TOOLS)
	assert p.client.calls[0]["output_config"] == {"effort": "medium"}
	with pytest.raises(ValueError, match="effort 'none'"):
		provider(message(), reasoning_effort="none").generate("hi", MODEL, TOOLS)


def _events(answer_parts):
	ev = [NS(type="message_start", message=NS(usage=FakeUsage(input_tokens=50, output_tokens=1,
	                                                           cache_read_input_tokens=0, cache_creation_input_tokens=400))),
	      NS(type="content_block_start", index=0, content_block=NS(type="thinking", thinking="")),
	      NS(type="content_block_delta", index=0, delta=NS(type="thinking_delta", thinking="")),
	      NS(type="content_block_stop", index=0),
	      NS(type="content_block_start", index=1, content_block=NS(type="text", text="")),
	      NS(type="content_block_delta", index=1, delta=NS(type="text_delta", text="One sec.")),
	      NS(type="content_block_stop", index=1),
	      NS(type="content_block_start", index=2, content_block=NS(type="tool_use", id="toolu_9", name="done", input={}))]
	ev += [NS(type="content_block_delta", index=2, delta=NS(type="input_json_delta", partial_json=p)) for p in answer_parts]
	ev += [NS(type="content_block_stop", index=2),
	       NS(type="message_delta", delta=NS(stop_reason="tool_use"), usage=FakeUsage(output_tokens=30)),
	       NS(type="message_stop")]
	return ev


def test_streaming_hands_the_done_answer_over_as_it_is_written():
	parts = ['{"ans', 'wer": "The horse ', 'is at 0:12', ' [1]."}']
	p = provider(_events(parts))
	texts, events = [], []
	tap = AnswerStream(events.append)
	turn = p.generate("Where?", MODEL, TOOLS, stream=True, on_text=texts.append, on_tool_call=tap, tool_choice="required")
	sent = p.client.calls[0]
	assert sent["stream"] is True and all(t["eager_input_streaming"] for t in sent["tools"])
	assert texts == ["One sec."]
	assert "".join(e["delta"] for e in events) == "The horse is at 0:12 [1]."
	assert len(events) >= 2  # in pieces, not one burst at the end
	assert turn.text == "One sec."
	assert [(c.id, c.name, c.arguments) for c in turn.tool_calls] == [("toolu_9", "done", "".join(parts))]
	assert (turn.usage.input_tokens, turn.usage.output_tokens) == (450, 30)
	# The 400 cache-write tokens cost a quarter more than plain input.
	assert turn.usage.cost_usd == pytest.approx((450 * 0.10 + 400 * 0.025 + 30 * 0.50) / 1e6)


def test_a_cut_off_stream_is_incomplete_and_keeps_the_fragment():
	ev = _events(['{"answer": "The ho'])
	ev[-2] = NS(type="message_delta", delta=NS(stop_reason="max_tokens"), usage=FakeUsage(output_tokens=64))
	turn = provider(ev).generate("Where?", MODEL, TOOLS, stream=True)
	assert turn.stop_reason == "incomplete"
	assert turn.tool_calls[0].arguments == '{"answer": "The ho'


def test_factory_default_model_and_retries(monkeypatch):
	monkeypatch.delenv("MODEL", raising=False)
	assert default_model("anthropic") == MODEL
	assert providers.model_spec(MODEL, "anthropic").vision
	monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
	with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
		make_provider("anthropic")
	monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
	assert isinstance(make_provider("anthropic"), AnthropicProvider)
	httpx = providers._httpx  # the SDKs vendor their transport (httpx2)
	req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
	overloaded = anthropic.APIStatusError("overloaded", response=httpx.Response(529, request=req), body=None)
	bad = anthropic.BadRequestError("bad", response=httpx.Response(400, request=req), body=None)
	assert is_retryable(overloaded) and is_retryable(anthropic.APIConnectionError(request=req))
	assert not is_retryable(bad)
