# AI_OWNED
"""Headless MCP-only mode (`python -m agent_loop -p`), offline, plus one live run.

	.venv/bin/python -m pytest tests/test_headless.py
	AGENT_LOOP_LIVE=1 .venv/bin/python -m pytest tests/test_headless.py -k live   # real Qwen

The model is a local stub speaking OpenAI Chat Completions (streamed, as the loop asks);
the tools come from tests/fake_mcp.py. Nothing here needs Docker.
"""

import base64
from copy import deepcopy
import importlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import nullcontext, redirect_stderr
from dataclasses import asdict
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

from openai import OpenAI
from PIL import Image

from agent_loop import embed
from agent_loop.loop import TurnControl
from agent_loop.providers import (
	CATALOG, RETRY_WAIT, TRACKER, ChatProvider, CostTracker, FallbackProvider, ModelFallbackProvider, ModelTurn, RetryWait, Stopped, ToolCall, Usage, compute_cost, with_retries, _httpx as httpx,
)
from agent_loop import web
from agent_loop.tools import BUILTIN_TOOLS, Tool, ToolResult, build_registry

from tests.test_providers import FailingClient, FakeClient, status_error

loop = importlib.import_module("agent_loop.loop")
main_module = importlib.import_module("agent_loop.__main__")

ROOT = Path(__file__).resolve().parent.parent
FAKE = str(Path(__file__).with_name("fake_mcp.py"))


def png() -> str:
	out = BytesIO()
	Image.new("RGB", (64, 48), "red").save(out, format="PNG")
	return base64.b64encode(out.getvalue()).decode()


# ---------------------------------------------------------------------------
# A model: OpenAI Chat Completions, streamed
# ---------------------------------------------------------------------------

class Model(BaseHTTPRequestHandler):
	"""Calls the tool the prompt names (`use <tool> <text>`), then `done` with what it returned.
	With no such tool on offer it calls `done` at once."""
	requests: list = []
	tokenizer_requests: list = []

	def log_message(self, *_):
		pass

	def do_POST(self):
		body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
		if self.path.endswith("/tokenize"):
			Model.tokenizer_requests.append(body)
			self.send_response(200)
			self.send_header("Content-Type", "application/json")
			self.end_headers()
			self.wfile.write(json.dumps({"count": 100, "tokens": [42] * 100, "max_model_len": 32768}).encode())
			return
		Model.requests.append(body)
		messages = body["messages"]
		names = [t["function"]["name"] for t in body.get("tools", [])]
		start = self.turn_start(messages)
		call = ("done", json.dumps({"answer": "Nothing to do."}))
		if start is not None:
			tool, text = re.match(r"use (\S+) ?(.*)", messages[start]["content"].split("\n")[0]).groups()
			results = [m["content"] for m in messages[start:] if m["role"] == "tool"]
			if results:
				call = ("done", json.dumps({"answer": f"The tool said \"{results[-1]}\"."}))
			elif f"mcp__fake__{tool}" in names:
				call = (f"mcp__fake__{tool}", json.dumps({"text": text} if tool == "echo" else {}))
		self.stream(call)

	@staticmethod
	def turn_start(messages):
		"""Index of this turn's prompt: the last `use ...` user message."""
		for i in range(len(messages) - 1, -1, -1):
			m = messages[i]
			if m["role"] == "user" and isinstance(m["content"], str) and m["content"].startswith("use "):
				return i
		return None

	def stream(self, call):
		name, args = call
		self.send_response(200)
		self.send_header("Content-Type", "text/event-stream")
		self.end_headers()
		chunk = lambda delta, finish=None: {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",  # noqa: E731
		                                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
		events = [chunk({"role": "assistant", "tool_calls": [
			{"index": 0, "id": f"call_{len(Model.requests)}", "type": "function", "function": {"name": name, "arguments": ""}}]})]
		# Arguments in small pieces, so `done`'s answer can be streamed as text.
		for i in range(0, len(args), 7):
			events.append(chunk({"tool_calls": [{"index": 0, "function": {"arguments": args[i:i + 7]}}]}))
		events.append(chunk({}, "tool_calls"))
		events.append({"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m", "choices": [],
		               "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}})
		for event in events:
			self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
		self.wfile.write(b"data: [DONE]\n\n")
		self.wfile.flush()


class Stub:
	def __enter__(self):
		Model.requests = []
		Model.tokenizer_requests = []
		self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Model)
		threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
		return self

	def __exit__(self, *exc):
		self.httpd.shutdown()
		self.httpd.server_close()

	@property
	def url(self):
		return f"http://127.0.0.1:{self.httpd.server_port}/v1"


def run_cli(args, url, env=None, timeout=60):
	full = {k: v for k, v in os.environ.items() if not k.startswith(("MODEL", "QWEN_", "FALLBACK", "MAX_OUTPUT"))}
	full.update({"PROVIDER": "qwen", "QWEN_BASE_URL": url, "FALLBACK": "none", "AGENT_MAX_RETRIES": "0",
	             "PYTHONPATH": str(ROOT)}, **(env or {}))
	return subprocess.run([sys.executable, "-m", "agent_loop", *args], capture_output=True, text=True,
	                      env=full, cwd=tempfile.gettempdir(), timeout=timeout)


def events(stdout):
	return [json.loads(line) for line in stdout.splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# The registry and the loop
# ---------------------------------------------------------------------------

def mcp_tool(name="mcp__fake__echo"):
	return Tool(name, "echo", {"type": "object", "properties": {"text": {"type": "string"}}},
	            lambda text="": ToolResult(True, f"echo: {text}"))


class RegistryTests(unittest.TestCase):
	def test_mcp_only_registry_has_no_builtins_and_no_runtime(self):
		registry = build_registry(None, extra=[mcp_tool()], builtins=False)
		self.assertEqual([t["name"] for t in registry.schema()], ["done", "mcp__fake__echo"])
		self.assertTrue(set(BUILTIN_TOOLS).isdisjoint(t["name"] for t in registry.schema()))

	def test_builtins_need_a_runtime(self):
		with self.assertRaises(ValueError):
			build_registry(None)

	def test_allow_narrows_extra_tools_too(self):
		registry = build_registry(None, allow=["mcp__fake__b"], extra=[mcp_tool("mcp__fake__a"), mcp_tool("mcp__fake__b")],
		                          builtins=False)
		self.assertEqual([t["name"] for t in registry.schema()], ["done", "mcp__fake__b"])

	def test_builtin_names_are_the_ones_the_container_registry_builds(self):
		class Rt:  # build_registry only binds the runtime; nothing is called
			credentials = None
			_control_socket = "/private/control.sock"
			mount_volume = staticmethod(lambda **kwargs: None)
		names = {t["name"] for t in build_registry(Rt()).schema()} - {"done"}
		self.assertEqual(names, set(BUILTIN_TOOLS))
		runtime = Rt()
		runtime._control_socket = None
		self.assertNotIn("mount_volume", {t["name"] for t in build_registry(runtime).schema()})


class UsageEventTests(unittest.TestCase):
	"""`usage` events in process, where every run has a tracker of its own."""

	def run_with(self, provider, prompt="hi", **kw):
		got = []
		with patch.object(loop, "make_provider", return_value=provider), redirect_stderr(io.StringIO()):
			embed.run_headless(prompt, on_event=got.append, max_steps=2, **kw)
		return got, [e for e in got if e["type"] == "usage"]

	def turn(self, usage=None):
		return ModelTurn(None, [ToolCall("c1", "done", '{"answer": "ok"}')], usage, "completed")

	def test_a_started_agent_sees_only_its_instructions_and_counts_towards_the_run(self):
		seen, start = [], embed.Helpers.name

		class Provider:
			def generate(self, messages, model, tools, **kw):
				seen.append((deepcopy(messages), [t["name"] for t in tools]))
				name, arguments = [(start, {"instructions": "Rate /workspace/draft.md"}), ("done", {"answer": "3 of 5: the ending is weak"}),
				                   ("done", {"answer": "saved", "completed": True})][len(seen) - 1]
				return ModelTurn(None, [ToolCall(f"c{len(seen)}", name, json.dumps(arguments))], Usage(input_tokens=10, output_tokens=1), "completed")

		got, usage = self.run_with(Provider(), prompt="write a script", allowed_tools=["mcp__lemon__*", start])
		(_, parent), (helper, offered), (after, _) = seen
		self.assertIn(start, parent)
		self.assertNotIn(start, offered)
		self.assertEqual([m["content"] for m in helper if m["role"] == "user"], ["Rate /workspace/draft.md"])
		self.assertIn("3 of 5: the ending is weak", json.dumps(after))
		self.assertEqual([e["name"] for e in got if e["type"] == "tool_use"], [start])
		self.assertEqual((usage[-1]["calls"], usage[-1]["usage"]["input_tokens"], got[-1]["answer"]), (3, 30, "saved"))

	def test_starting_agents_must_be_allowed_by_name(self):
		for allowed in (None, ["mcp__*"]):
			got, _ = self.run_with(Mock(generate=Mock(return_value=self.turn())), allowed_tools=allowed)
			self.assertNotIn(embed.Helpers.name, got[0]["tools"])

	def test_the_web_tools_need_their_names_and_a_read_page_counts_towards_the_run(self):
		page = Mock(is_redirect=False, headers={"content-type": "text/plain"}, charset_encoding="utf-8", iter_bytes=lambda: [b"The lid pops at 85 C."])
		turns = [ModelTurn(None, [ToolCall("c1", "web_fetch", '{"url": "https://example.com/lids", "prompt": "at what heat?"}')], Usage(input_tokens=10), "completed"),
		         ModelTurn("At 85 C.", [], Usage(input_tokens=5), "completed"),
		         ModelTurn(None, [ToolCall("c2", "done", '{"answer": "85 C", "completed": true}')], Usage(input_tokens=20), "completed")]
		provider = Mock(generate=Mock(side_effect=turns))
		with patch.object(web.httpx.Client, "stream") as stream, patch.object(web, "_addresses", return_value=["93.184.216.34"]), \
		     patch("agent_loop.providers.make_provider", return_value=provider):
			stream.return_value.__enter__.return_value = page
			got, usage = self.run_with(provider, allowed_tools=["web_search", "web_fetch"])
		self.assertEqual(got[0]["tools"], ["done", "web_search", "web_fetch"])
		self.assertIn("At 85 C.", next(e for e in got if e["type"] == "tool_result")["content"])
		self.assertEqual((usage[-1]["calls"], usage[-1]["usage"]["input_tokens"]), (3, 35))
		for allowed in (None, ["mcp__*"]):
			got, _ = self.run_with(Mock(generate=Mock(return_value=self.turn())), allowed_tools=allowed)
			self.assertTrue({"web_search", "web_fetch"}.isdisjoint(got[0]["tools"]))

	def test_a_call_without_usage_is_still_counted(self):
		_, usage = self.run_with(Mock(generate=Mock(return_value=self.turn())))
		self.assertEqual([(e["calls"], e["usage"]["cost_usd"], e["usage"]["output_tokens"]) for e in usage], [(1, 0, 0)])

	def test_a_request_refused_before_it_is_sent_is_no_failed_attempt(self):
		refusals = ({"MODEL": "kimi-k3", "REASONING_EFFORT": "xhigh"}, {}), ({"MODEL": "kimi-k3"}, {"max_output_tokens": 70_000})
		for env, options in refusals:
			client = FakeClient()
			with self.subTest(env), patch.dict(os.environ, {"PROVIDER": "fireworks", **env}):
				got, usage = self.run_with(ChatProvider("fireworks", client=client), **options)
				self.assertEqual((got[-1]["error"][:11], got[-1]["failed_attempts"], usage, client.seen), ("ValueError:", 0, [], {}))

	def test_a_request_the_caller_broke_off_is_counted(self):
		def generate(*_, on_text=None, **__):
			raise ValueError("raised by the caller while the answer streamed")
		end, seen = self.attempts(Mock(generate=generate))
		self.assertEqual((end["ok"], end["failed_attempts"], seen), (False, 1, [(0, 1)]))

	def attempts(self, provider, retries="3"):
		with patch.dict(os.environ, {"AGENT_MAX_RETRIES": retries}), patch("agent_loop.providers.time.sleep"):
			got, usage = self.run_with(provider)
		return got[-1], [(e["calls"], e["failed_attempts"]) for e in usage]

	def test_failed_and_retried_requests_are_counted_as_they_happen(self):
		down, ok = status_error(503), self.turn(Usage(10, 0, 5, 0, 0.25))
		end, seen = self.attempts(Mock(generate=Mock(side_effect=[down, down, down, ok])))
		self.assertEqual((end["ok"], end["calls"], end["failed_attempts"]), (True, 1, 3))
		self.assertEqual(seen, [(0, 1), (0, 2), (0, 3), (1, 3)])
		end, seen = self.attempts(Mock(generate=Mock(side_effect=down)), retries="1")
		self.assertEqual((end["ok"], end["calls"], end["failed_attempts"], seen), (False, 0, 2, [(0, 1), (0, 2)]))

	def test_a_request_the_first_provider_failed_is_counted_when_another_covers(self):
		def model(*results):
			return Mock(spec=["generate"], generate=Mock(side_effect=results))
		down = status_error(503)
		end, seen = self.attempts(ModelFallbackProvider(model(down), model(self.turn()), "qwen", "together", "m"))
		self.assertEqual((end["calls"], end["failed_attempts"], end["usage"]["fallback_calls"], seen), (1, 1, 1, [(1, 1)]))
		end, seen = self.attempts(ModelFallbackProvider(model(down, down), model(down, self.turn()), "qwen", "together", "m"))
		self.assertEqual((end["calls"], end["failed_attempts"], seen), (1, 3, [(0, 2), (1, 3)]))
		pair = FallbackProvider(ChatProvider("fireworks", client=FailingClient(down)), ChatProvider("together", client=FailingClient(down)))
		with patch.dict(os.environ, {"PROVIDER": "fireworks", "MODEL": "kimi-k3"}):
			end, seen = self.attempts(pair, retries="0")
		self.assertEqual((end["ok"], end["failed_attempts"], seen), (False, 2, [(0, 2)]))

	def wire(self, backend, *replies):
		"""The provider on the real SDK, over a transport that gives each request the next reply:
		an HTTP status, (status, headers), an exception, or a stream that ends well or breaks off."""
		replies = list(replies)
		def event(delta, finish=None):
			return f"data: {json.dumps({'id': 'x', 'object': 'chat.completion.chunk', 'created': 0, 'model': 'm', 'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]})}\n\n".encode()
		def body(whole):
			call = {"index": 0, "id": "c1", "type": "function", "function": {"name": "done", "arguments": '{"answer": "ok"}'}}
			yield event({"role": "assistant", "tool_calls": [call]})
			if not whole:
				raise httpx.RemoteProtocolError("peer closed connection")
			yield event({}, "tool_calls") + b"data: [DONE]\n\n"
		def answer(_request):
			reply = replies.pop(0)
			if isinstance(reply, Exception):
				raise reply
			if reply in ("ok", "broken"):
				return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body(reply == "ok"))
			status, headers = reply if isinstance(reply, tuple) else (reply, {})
			return httpx.Response(status, headers=headers, json={"error": {"message": "no"}})
		client = OpenAI(base_url="http://provider.invalid/v1", api_key="k", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(answer)))
		return ChatProvider(backend, client=client)

	def counts(self, provider, retries="0", name="together"):
		with patch.dict(os.environ, {"PROVIDER": name, "MODEL": "kimi-k3"}):
			end, seen = self.attempts(provider, retries)
		self.assertEqual(seen[-1], (end["calls"], end["failed_attempts"]))
		return end["calls"], end["failed_attempts"], end["refused_attempts"]

	def test_only_a_request_the_provider_turned_away_is_a_refused_attempt(self):
		slow, dropped = httpx.ReadTimeout("slow"), httpx.ConnectError("reset")
		for reply, refused in ((429, 1), (400, 1), (401, 1), (404, 1), (413, 1), (408, 0), (500, 0), (503, 0), (529, 0), (slow, 0), (dropped, 0), ("broken", 0)):
			with self.subTest(reply=reply):
				self.assertEqual(self.counts(self.wire("together", reply)), (0, 1, refused))
		self.assertEqual(self.counts(self.wire("together", 429, 503, "broken", "ok"), "3"), (1, 3, 1))

	def test_refused_attempts_are_counted_through_a_fallback(self):
		for first, second, expected in ((429, "ok", (1, 1, 1)), (503, "ok", (1, 1, 0)), (429, 429, (0, 2, 2)), (429, 503, (0, 2, 1)), (503, 429, (0, 2, 1)),
		                                (httpx.ReadTimeout("slow"), 429, (0, 2, 1))):
			for pair in (FallbackProvider, lambda a, b: ModelFallbackProvider(a, b, "fireworks", "together", "moonshotai/Kimi-K3")):
				with self.subTest(first=first, second=second):
					provider = pair(self.wire("fireworks", first), self.wire("together", second))
					self.assertEqual(self.counts(provider, name="fireworks"), expected)

	def waits(self, *replies, retries="3"):
		with patch.dict(os.environ, {"PROVIDER": "together", "MODEL": "kimi-k3", "AGENT_MAX_RETRIES": retries}), \
		     patch("agent_loop.providers.time.sleep") as sleep, patch("agent_loop.providers.random.uniform", return_value=0):
			got, _ = self.run_with(self.wire("together", *replies))
		return got[-1]["ok"], [call.args[0] for call in sleep.call_args_list]

	def test_a_stopped_turn_sends_no_more_requests(self):
		stopped, ask = [], Mock(side_effect=lambda: stopped.append(True) or self.turn())
		token = RETRY_WAIT.set(RetryWait(lambda: bool(stopped)))
		self.addCleanup(RETRY_WAIT.reset, token)
		with_retries(ask)
		with self.assertRaises(Stopped):
			with_retries(ask)
		self.assertEqual(ask.call_count, 1)

	def test_an_interrupt_from_the_caller_ends_the_wait_for_a_rate_limit(self):
		control, seen = TurnControl(), []

		def limited(_):
			seen.append(time.monotonic())
			threading.Timer(0.2, control.send, (control.task_id, "interrupt")).start()
			return httpx.Response(429, headers={"Retry-After": "60"}, json={})
		client = OpenAI(base_url="http://provider.invalid/v1", api_key="k", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(limited)))
		with patch("agent_loop.loop.make_provider", lambda *_, **__: ChatProvider("together", client=client)), redirect_stderr(io.StringIO()), \
		     patch.dict(os.environ, {"PROVIDER": "together", "MODEL": "kimi-k3"}):
			result = embed.run_headless("hi", control=control)
		self.assertEqual((result["stop_reason"], len(seen)), ("interrupted", 1))
		self.assertLess(time.monotonic() - seen[0], 5)

	def test_a_turn_stopped_during_a_failing_request_asks_no_second_provider(self):
		for pair in (FallbackProvider, lambda a, b: ModelFallbackProvider(a, b, "fireworks", "together", "moonshotai/Kimi-K3")):
			for reply, refused in ((503, 0), (429, 1)):
				stopped, second, err = [], FakeClient(), io.StringIO()
				failing = httpx.MockTransport(lambda _: stopped.append(True) or httpx.Response(reply, json={}))
				first = ChatProvider("fireworks", client=OpenAI(base_url="http://provider.invalid/v1", api_key="k", max_retries=0, http_client=httpx.Client(transport=failing)))
				token = RETRY_WAIT.set(RetryWait(lambda: bool(stopped)))
				with self.subTest(reply), redirect_stderr(err):
					got = self.counts(pair(first, ChatProvider("together", client=second)), name="fireworks")
				RETRY_WAIT.reset(token)
				self.assertEqual((got, second.seen, err.getvalue().count("[fallback]")), ((0, 1, refused), {}, 0))

	def test_a_number_that_means_nothing_is_rejected(self):
		for name, bad in (("AGENT_MAX_RETRY_WAIT_S", ("nan", "inf", "-inf", "-1")), ("AGENT_TIMEOUT_S", ("nan", "inf", "-1")), ("AGENT_MAX_RETRIES", ("-1",)),
		                  ("QWEN_TEMPERATURE", ("nan", "inf", "-1", "warm")), ("QWEN_SEED", ("x",)), ("MAX_OUTPUT_TOKENS", ("0", "-5", "x")), ("QWEN_MAX_OUTPUT_TOKENS", ("0", "x")),
		                  ("CONTEXT_WINDOW_TOKENS", ("-5", "x", "nan"))):
			for value in bad:
				with self.subTest(name, value=value), Stub() as stub, patch.dict(os.environ, {
						"PROVIDER": "qwen", "MODEL": "qwen3.5-9b", "QWEN_BASE_URL": stub.url, "FALLBACK": "none", name: value}), redirect_stderr(io.StringIO()):
					try:
						said = loop.agent_loop("q", None, builtins=False, extra_tools=[], verbose=False).error
					except ValueError as error:
						said = str(error)
					self.assertRegex(said, f"{name} must be ")
					self.assertEqual(Model.requests, [])

	def test_the_waits_of_one_call_have_a_limit(self):
		minute = (429, {"Retry-After": "60"})
		self.assertEqual(self.waits(minute, minute, minute, "ok"), (False, [60, 60]))  # a third would pass two minutes
		self.assertEqual(self.waits((429, {"Retry-After": "121"}), "ok"), (False, []))
		with patch.dict(os.environ, {"AGENT_MAX_RETRY_WAIT_S": "10"}):
			self.assertEqual(self.waits(429, 429, "ok"), (False, [5]))

	def test_a_rate_limit_is_waited_out(self):
		ok, waited = self.waits(429, 429, 429, "ok")
		self.assertTrue(ok and sum(waited) >= 60, waited)  # providers count requests and tokens by the minute
		self.assertEqual(self.waits(503, 503, "ok"), (True, [1, 2]))
		self.assertEqual(self.waits((429, {"Retry-After": "42"}), "ok"), (True, [42]))
		self.assertEqual(self.waits((503, {"Retry-After": "7"}), "ok"), (True, [7]))
		self.assertEqual(self.waits((429, {"Retry-After-Ms": "2500", "Retry-After": "9"}), "ok"), (True, [2.5]))
		self.assertEqual(self.waits((429, {"Retry-After": "0"}), (429, {"Retry-After": "0"}), "ok"), (True, [1, 2]))
		self.assertEqual(self.waits((429, {"Retry-After": "soon"}), "ok"), (True, [5]))
		at = formatdate(time.time() + 30, usegmt=True)
		ok, waited = self.waits((429, {"Retry-After": at}), "ok")
		self.assertTrue(ok and 28 <= waited[0] <= 31, waited)

	def test_a_limit_that_waiting_will_not_lift_ends_the_run_at_once(self):
		for headers in ({"Retry-After": "3600"}, {"x-should-retry": "false"}):
			self.assertEqual(self.waits((429, headers), "ok"), (False, []))

	def test_overlapping_runs_keep_their_own_totals_and_events(self):
		both, got, before = threading.Barrier(2, timeout=10), {}, (TRACKER.calls, asdict(TRACKER.total))

		def generate(messages, model, tools, **_):
			both.wait()  # neither run finishes a call before the other has started one
			cost = 1.0 if "first" in str(messages) else 0.25
			return self.turn(Usage(int(cost * 100), 0, 1, 0, cost))

		def run(prompt):
			events = got[prompt] = []
			got[prompt + " end"] = embed.run_headless(prompt, on_event=events.append, max_steps=2)
		with patch.object(loop, "make_provider", return_value=Mock(generate=generate, spec=["generate"])), redirect_stderr(io.StringIO()):
			threads = [threading.Thread(target=run, args=(prompt,)) for prompt in ("first", "second")]
			for thread in threads:
				thread.start()
			for thread in threads:
				thread.join()
		for prompt, cost in (("first", 1.0), ("second", 0.25)):
			usage = [e for e in got[prompt] if e["type"] == "usage"]
			self.assertEqual([(e["calls"], e["usage"]["cost_usd"]) for e in usage], [(1, cost)])
			self.assertEqual((got[prompt + " end"]["calls"], got[prompt + " end"]["usage"]["cost_usd"]), (1, cost))
		self.assertEqual((TRACKER.calls, asdict(TRACKER.total)), before)  # a run's cost is in its own result only

	def test_summaries_and_image_batches_are_reported_as_they_finish(self):
		order = []

		def generate(messages, model, tools, **_):
			order.append("call")
			if not tools:
				return ModelTurn("notes", None, Usage(1, 0, 1, 0, 0.5), "completed")
			pictured = any(m.get("type") == "function_call_output" for m in messages)
			name, args = ("done", '{"answer": "ok"}') if pictured else ("mcp__fake__pages", "{}")
			return ModelTurn(None, [ToolCall(f"c{len(order)}", name, args)], Usage(1, 0, 1, 0, 0.5), "completed")

		pages = [part for n in range(20) for part in (
			{"type": "input_text", "text": f"page {n}"}, {"type": "input_image", "image_url": "data:image/png;base64," + png()})]
		tool = Tool("mcp__fake__pages", "pages", {"type": "object", "properties": {}}, lambda: ToolResult(True, "pages", {"attachments": pages}))
		history = [{"role": role, "content": f"{n} " + "word " * 1500} for n in range(12) for role in ("user", "assistant")]
		got = []
		with patch.dict(os.environ, {"PROVIDER": "together", "MODEL": "deepseek-v4.1-flash", "CONTEXT_WINDOW_TOKENS": "32768"}), \
		     patch.object(loop, "make_provider", return_value=Mock(generate=generate, spec=["generate"])), \
		     patch.object(embed.mcp, "connect", return_value=nullcontext((None, [tool]))), redirect_stderr(io.StringIO()) as err:
			end = embed.run_headless("read the pages", history=history, max_steps=4,
			                         on_event=lambda e: (got.append(e), order.append(e["type"])))
		self.assertTrue(end["ok"], err.getvalue())
		usage = [e for e in got if e["type"] == "usage"]
		self.assertGreaterEqual(len(usage), 5)  # a summary, two steps and at least two image batches
		self.assertEqual([(e["calls"], e["usage"]["cost_usd"]) for e in usage], [(n, n / 2) for n in range(1, len(usage) + 1)])
		self.assertEqual(len(usage), order.count("call"))
		self.assertTrue(all(order[i + 1] == "usage" for i, what in enumerate(order) if what == "call"), order)

	def test_calls_recorded_from_threads_keep_every_token_and_report_in_order(self):
		tracker, seen = CostTracker(), []
		tracker.on_record = lambda: seen.append((tracker.calls, tracker.total.input_tokens))
		switch = sys.getswitchinterval()
		sys.setswitchinterval(1e-6)
		try:
			threads = [threading.Thread(target=lambda: [tracker.record(self.turn(Usage(1, 0, 0, 0, 0))) for _ in range(500)]) for _ in range(8)]
			for thread in threads:
				thread.start()
			for thread in threads:
				thread.join()
		finally:
			sys.setswitchinterval(switch)
		self.assertTrue(seen == [(n, n) for n in range(1, 4001)], f"last totals: {seen[-3:]}")


class LoopEventTests(unittest.TestCase):
	def run_loop(self, turns, **kw):
		turns, seen = iter(turns), []

		def generate(**kwargs):
			seen.append(kwargs)
			return ModelTurn(None, [ToolCall(f"c{len(seen)}", n, a) for n, a in next(turns)], None, "completed")

		got = []
		with patch.object(loop, "generate", side_effect=generate), redirect_stderr(io.StringIO()) as err:
			run = loop.agent_loop("say hi", None, verbose=False, extra_tools=[mcp_tool()], builtins=False,
			                      on_event=got.append, **kw)
		return run, got, seen, err.getvalue()

	def test_giving_up_early_is_refused_once_with_the_steps_left(self):
		quit_ = [("done", '{"answer": "out of turns", "completed": false}')]
		saved = [("done", '{"answer": "saved", "completed": true}')]
		run, _, seen, _ = self.run_loop([quit_, saved], max_steps=10, report_outcome=True)
		self.assertEqual((run.ok, run.answer, run.steps), (True, "saved", 2))
		self.assertIn("9 of 10 steps are left", seen[1]["messages"][-1]["output"])
		self.assertIn("completed", seen[0]["tools"][0]["parameters"]["required"])
		self.assertEqual(self.run_loop([quit_, quit_], max_steps=10, report_outcome=True)[0].steps, 2)
		self.assertEqual(self.run_loop([quit_], max_steps=2, report_outcome=True)[0].steps, 1)
		self.assertEqual(self.run_loop([quit_], max_steps=10)[0].steps, 1)

	def test_a_refused_done_is_not_kept_as_an_answer(self):
		history = [{"role": "user", "content": "go"},
		           {"type": "function_call", "call_id": "a", "name": "done", "arguments": "{}"},
		           {"type": "function_call_output", "call_id": "a", "output": "error: not finished"},
		           {"role": "assistant", "content": "Trying again."},
		           {"type": "function_call", "call_id": "b", "name": "done", "arguments": "{}"},
		           {"type": "function_call_output", "call_id": "b", "output": "saved"},
		           {"role": "assistant", "content": "saved"}]
		self.assertEqual([m["content"] for m in embed.prompts_and_answers(history)], ["go", "saved"])

	def test_events_for_tool_use_result_and_the_end(self):
		run, got, seen, _ = self.run_loop([[("mcp__fake__echo", '{"text": "hi"}')], [("done", '{"answer": "said hi"}')]])
		self.assertTrue(run.ok)
		self.assertEqual([e["type"] for e in got], ["tool_use", "tool_result", "result"])
		self.assertEqual(got[0], {"type": "tool_use", "id": "c1", "name": "mcp__fake__echo", "input": {"text": "hi"}})
		self.assertEqual(got[1]["content"], "echo: hi")
		self.assertTrue(got[1]["ok"])
		self.assertEqual(got[1]["images"], 0)
		self.assertIsInstance(got[1]["ms"], int)
		self.assertEqual(got[2], {"type": "result", "ok": True, "answer": "said hi", "stop_reason": "done", "steps": 2})
		self.assertEqual(seen[0]["tool_choice"], "required")
		self.assertEqual([t["name"] for t in seen[0]["tools"]], ["done", "mcp__fake__echo"])

	def test_failed_run_reports_its_error(self):
		run, got, _, _ = self.run_loop([[("mcp__fake__echo", "{}")]] * 2, max_steps=2)
		self.assertEqual(got[-1]["stop_reason"], "max_steps")
		self.assertFalse(got[-1]["ok"])

	def test_tool_result_content_is_capped(self):
		long = Tool("mcp__fake__long", "", {"type": "object"}, lambda: ToolResult(True, "x" * 5000))
		got = []
		turns = iter([[("mcp__fake__long", "{}")], [("done", '{"answer": "ok"}')]])
		with patch.object(loop, "generate", side_effect=lambda **_: ModelTurn(
				None, [ToolCall("c", n, a) for n, a in next(turns)], None, "completed")), redirect_stderr(io.StringIO()):
			loop.agent_loop("x", None, verbose=False, extra_tools=[long], builtins=False, on_event=got.append)
		self.assertEqual(len(got[1]["content"]), 2000)

	def test_streamed_done_arguments_decode_to_the_answer(self):
		pieces = ['{"ans', 'wer": "Thr', 'ash says \\"bar', 'bering\\" is \\u00e9', 'lite\\n', 'ok"}']
		deltas = []
		feed = loop.AnswerStream(deltas.append)
		feed("done", "function_call")
		for p in pieces:
			feed(p, "function_args")
		self.assertEqual("".join(d["delta"] for d in deltas), 'Thrash says "barbering" is élite\nok')
		other = []
		feed = loop.AnswerStream(other.append)
		feed("mcp__fake__echo", "function_call")
		feed('{"answer": "not this"}', "function_args")
		self.assertEqual(other, [])


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------

class CliTests(unittest.TestCase):
	def setUp(self):
		self.tmp = tempfile.TemporaryDirectory()
		self.addCleanup(self.tmp.cleanup)
		self.config = os.path.join(self.tmp.name, "mcp.json")
		with open(self.config, "w") as f:
			json.dump({"mcpServers": {"fake": {"command": sys.executable, "args": [FAKE],
			                                   "env": {"FAKE_MCP_PNG": png()}}}}, f)

	def path(self, name):
		return os.path.join(self.tmp.name, name)

	def test_stream_json_events_end_to_end(self):
		with Stub() as stub:
			proc = run_cli(["-p", "use echo barbering", "--output-format", "stream-json",
			                "--mcp-config", self.config], stub.url)
		self.assertEqual(proc.returncode, 0, proc.stderr)
		got = events(proc.stdout)
		types = [e["type"] for e in got]
		self.assertEqual(types[0], "init")
		self.assertEqual(types[-1], "result")
		self.assertEqual(got[0]["provider"], "qwen")
		self.assertEqual(got[0]["model"], "qwen3.5-9b")
		self.assertIn("mcp__fake__echo", got[0]["tools"])
		self.assertTrue(got[0]["session"])
		self.assertTrue(set(BUILTIN_TOOLS).isdisjoint(got[0]["tools"]))
		use = next(e for e in got if e["type"] == "tool_use")
		self.assertEqual((use["name"], use["input"]), ("mcp__fake__echo", {"text": "barbering"}))
		result = next(e for e in got if e["type"] == "tool_result")
		self.assertEqual((result["id"], result["ok"], result["content"]), (use["id"], True, "echo: barbering"))
		end = got[-1]
		self.assertEqual(end["answer"], 'The tool said "echo: barbering".')
		self.assertEqual("".join(e["delta"] for e in got if e["type"] == "text"), end["answer"])
		self.assertEqual((end["ok"], end["stop_reason"], end["steps"]), (True, "done", 2))
		self.assertEqual(end["usage"]["input_tokens"], 200)
		self.assertIsInstance(end["ms"], int)
		self.assertEqual(len(Model.tokenizer_requests), len(Model.requests))
		for counted, sent in zip(Model.tokenizer_requests, Model.requests, strict=True):
			# The Qwen 3.5 tokenizer accepts the parsed arguments that its chat route renders.
			prompt = {key: deepcopy(sent[key]) for key in ("model", "messages", "tools", "tool_choice", "chat_template_kwargs")}
			for message in prompt["messages"]:
				for call in message.get("tool_calls", []):
					call["function"]["arguments"] = json.loads(call["function"]["arguments"])
			self.assertEqual(counted, prompt)
		# Every request: tool_choice required, and nothing but MCP tools and done.
		for request in Model.requests:
			self.assertEqual(request["tool_choice"], "required")
			names = {t["function"]["name"] for t in request["tools"]}
			self.assertTrue(set(BUILTIN_TOOLS).isdisjoint(names))
		# stdout is only events; the server's chatter went to stderr.
		self.assertIn("fake mcp starting", proc.stderr)

	def test_usage_follows_every_model_call_and_totals_the_run(self):
		with Stub() as stub:
			proc = run_cli(["-p", "use echo hi", "--mcp-config", self.config, "--output-format", "stream-json"], stub.url)
			sent = len(Model.requests)
		got = events(proc.stdout)
		usage = [e for e in got if e["type"] == "usage"]
		self.assertEqual([(e["calls"], e["usage"]["input_tokens"]) for e in usage], [(1, 100), (2, 200)])
		self.assertEqual(sent, 2)
		self.assertEqual((usage[-1]["usage"], usage[-1]["calls"]), (got[-1]["usage"], got[-1]["calls"]))
		self.assertLess(got.index(usage[0]), [e["type"] for e in got].index("tool_use"))
		self.assertEqual(got[-2], usage[-1])

	def test_a_fallback_is_charged_at_its_own_price(self):
		with Stub() as stub:
			proc = run_cli(["-p", "use echo hi", "--mcp-config", self.config, "--output-format", "stream-json",
			                "--fallback-provider", "together", "--fallback-model", "kimi-k3"], "http://127.0.0.1:1/v1",
			               env={"TOGETHER_API_KEY": "test", "TOGETHER_BASE_URL": stub.url})
		self.assertEqual(proc.returncode, 0, proc.stderr)
		one = compute_cost(CATALOG["together"]["kimi-k3"].id, 100, 0, 10, "together")
		self.assertGreater(one, 0)
		usage = [e["usage"] for e in events(proc.stdout) if e["type"] == "usage"]
		self.assertEqual([(u["fallback_calls"], u["cost_usd"]) for u in usage], [(1, one), (2, 2 * one)])

	def test_json_output_is_one_object(self):
		with Stub() as stub:
			proc = run_cli(["-p", "use echo hi", "--mcp-config", self.config], stub.url)
		self.assertEqual(proc.returncode, 0, proc.stderr)
		result = json.loads(proc.stdout)
		self.assertEqual(result["answer"], 'The tool said "echo: hi".')
		for key in ("ok", "stop_reason", "steps", "usage", "calls", "ms"):
			self.assertIn(key, result)

	def test_history_round_trip(self):
		first, second = self.path("h1.json"), self.path("h2.json")
		with Stub() as stub:
			proc = run_cli(["-p", "use echo one", "--mcp-config", self.config, "--history-out", first], stub.url)
			self.assertEqual(proc.returncode, 0, proc.stderr)
			proc = run_cli(["-p", "use echo two", "--mcp-config", self.config,
			                "--history-in", first, "--history-out", second], stub.url)
			self.assertEqual(proc.returncode, 0, proc.stderr)
			last = Model.requests[-1]["messages"]
		self.assertTrue(any("use echo one" in str(m["content"]) for m in last if m["role"] == "user"))
		self.assertTrue(any(m["role"] == "assistant" and m.get("content") == 'The tool said "echo: one".' for m in last))
		with open(second) as f:
			history = json.load(f)
		prompts = [m["content"] for m in history if m.get("role") == "user"]
		self.assertEqual(prompts, ["use echo one", "use echo two"])
		self.assertEqual(history[-1]["content"], 'The tool said "echo: two".')

	def test_tool_history_keep_drop_and_auto(self):
		first = self.path("h1.json")
		with Stub() as stub:
			run_cli(["-p", "use echo one", "--mcp-config", self.config, "--history-out", first], stub.url)
			# Auto keeps this small transcript in either window.
			for policy, window, tool_messages in (("drop", None, 0), ("keep", None, 2), ("auto", None, 2),
			                                      ("auto", "2048", 2)):
				Model.requests = []
				proc = run_cli(["-p", "use echo two", "--mcp-config", self.config, "--history-in", first,
				                "--tool-history", policy], stub.url,
				               env={"CONTEXT_WINDOW_TOKENS": window} if window else None)
				self.assertEqual(proc.returncode, 0, proc.stderr)
				sent = Model.requests[0]["messages"]
				self.assertEqual(sum(m["role"] == "tool" for m in sent), tool_messages, (policy, window))  # echo and done
				self.assertEqual([m["role"] for m in sent if m["role"] != "tool" and not m.get("tool_calls")],
				                 ["system", "user", "assistant", "user"])

	def test_allowed_tools_filter_with_globs(self):
		with Stub() as stub:
			proc = run_cli(["-p", "use echo hi", "--mcp-config", self.config, "--output-format", "stream-json",
			                "--allowed-tools", "mcp__fake__fail, mcp__fake__pic*"], stub.url)
			sent = {t["function"]["name"] for t in Model.requests[0]["tools"]}
		self.assertEqual(proc.returncode, 0, proc.stderr)
		self.assertEqual(sent, {"done", "mcp__fake__fail", "mcp__fake__picture"})
		self.assertEqual(set(events(proc.stdout)[0]["tools"]), sent)
		# echo was not offered, so the stub could not call it.
		self.assertFalse(any(e["type"] == "tool_use" for e in events(proc.stdout)))

	def test_builtin_tools_are_refused(self):
		for allowed in ["fs_read", "mcp__fake__echo,shell_run", "web_*", "image_view"]:
			with Stub() as stub:
				proc = run_cli(["-p", "use echo hi", "--mcp-config", self.config, "--allowed-tools", allowed], stub.url)
				self.assertEqual(Model.requests, [])
			self.assertEqual(proc.returncode, 2, allowed)
			self.assertIn("MCP", proc.stderr)
			self.assertEqual(proc.stdout, "")

	def test_image_results_reach_the_model(self):
		with Stub() as stub:
			proc = run_cli(["-p", "use picture", "--mcp-config", self.config, "--output-format", "stream-json"], stub.url)
			second = Model.requests[1]["messages"]
		self.assertEqual(proc.returncode, 0, proc.stderr)
		result = next(e for e in events(proc.stdout) if e["type"] == "tool_result")
		self.assertEqual(result["images"], 1)
		parts = [p for m in second if m["role"] == "user" and isinstance(m["content"], list) for p in m["content"]]
		self.assertEqual(sum(p["type"] == "image_url" for p in parts), 1)

	def test_system_prompt_file_and_append(self):
		prompt = self.path("system.txt")
		with open(prompt, "w") as f:
			f.write("You are Ivon, an editing assistant.")
		with Stub() as stub:
			proc = run_cli(["-p", "hello", "--system-prompt-file", prompt, "--append-system-prompt", "Be brief.",
			                "--max-steps", "3", "--max-output-tokens", "500", "--thinking", "off"], stub.url)
			request = Model.requests[0]
		self.assertEqual(proc.returncode, 0, proc.stderr)
		system = request["messages"][0]["content"]
		self.assertTrue(system.startswith("You are Ivon, an editing assistant."))
		self.assertIn("Be brief.", system)
		self.assertNotIn("Mimo", system)
		self.assertEqual(request["max_tokens"], 500)
		self.assertEqual(request["chat_template_kwargs"], {"enable_thinking": False})

	def test_a_server_that_will_not_start_fails_the_run(self):
		bad = self.path("bad.json")
		with open(bad, "w") as f:
			json.dump({"mcpServers": {"gone": {"command": "/no/such/server"}}}, f)
		with Stub() as stub:
			proc = run_cli(["-p", "use echo hi", "--mcp-config", bad, "--output-format", "stream-json"], stub.url)
		self.assertEqual(proc.returncode, 1)
		end = events(proc.stdout)[-1]
		self.assertEqual((end["type"], end["ok"], end["stop_reason"]), ("result", False, "error"))
		self.assertIn("gone", end["error"])

	def test_tool_output_is_capped_for_the_model(self):
		with Stub() as stub:
			proc = run_cli(["-p", "use echo " + "y" * 3000, "--mcp-config", self.config, "--max-tool-output", "500"], stub.url)
			tool_message = next(m for m in Model.requests[1]["messages"] if m["role"] == "tool")
		self.assertEqual(proc.returncode, 0, proc.stderr)
		self.assertIn("truncated", tool_message["content"])
		self.assertLess(len(tool_message["content"]), 700)

	def test_saved_result_survives_history_file_and_raw_text_stays_off_wire(self):
		first = self.path("saved.json")
		payload = "outer" * 600 + " audit_code=123456"
		with Stub() as stub:
			result = run_cli(["-p", "use echo " + payload, "--mcp-config", self.config,
			                  "--max-tool-output", "500", "--history-out", first], stub.url)
			self.assertEqual(result.returncode, 0, result.stderr)
			with open(first) as f:
				history = json.load(f)
			saved = embed.SavedResults(history[0]["_saved_results"])
			self.assertIn("audit_code=123456", saved.search(next(iter(saved.entries)), "audit_code"))
			for request in Model.requests:
				self.assertNotIn("_saved_results", json.dumps(request))
				for message in request["messages"]:
					if message["role"] == "tool":
						self.assertNotIn("audit_code", message["content"])
			result = run_cli(["-p", "use echo again", "--mcp-config", self.config,
			                  "--history-in", first], stub.url)
			self.assertEqual(result.returncode, 0, result.stderr)
			self.assertTrue(all("_saved_results" not in json.dumps(req) for req in Model.requests))

	def test_cli_nudge_range(self):
		for nudge in ("0", "-1", "3", "4"):
			with self.subTest(nudge=nudge), redirect_stderr(io.StringIO()) as err:
				self.assertEqual(embed.cli(["-p", "hello", "--max-steps", "3", "--nudge-steps", nudge]), 2)
				self.assertIn("less than --max-steps", err.getvalue())
		with Stub() as stub:
			result = run_cli(["-p", "use echo hi", "--mcp-config", self.config,
			                  "--max-steps", "4", "--nudge-steps", "1"], stub.url)
			self.assertEqual(result.returncode, 0, result.stderr)
			self.assertIn("Progress check", Model.requests[1]["messages"][-1]["content"])

	def test_usage_errors_exit_2(self):
		proc = run_cli(["-p", "x", "--output-format", "yaml"], "http://127.0.0.1:9/v1")
		self.assertEqual(proc.returncode, 2)


class MainTests(unittest.TestCase):
	def test_headless_step_limit_and_progress_checks(self):
		for options, limit, after in [({}, 100, [30, 60, 85]), ({"max_steps": 9}, 9, [2, 5, 7]),
		                             ({"max_steps": 4, "nudge_steps": 2}, 4, [2]),
		                             ({"max_steps": 2}, 2, [1]), ({"max_steps": 1}, 1, [])]:
			with self.subTest(options=options):
				calls, nudged, sent = 0, [], []
				def generate(messages, **kwargs):
					nonlocal calls
					calls += 1
					self.assertEqual(messages[:len(sent)], sent)  # only ever added to, so the server can reuse it
					sent[:] = messages
					if "Progress check" in str(messages[-1]):
						nudged.append(calls)
					call = ToolCall(str(calls), embed.SavedResults.name, json.dumps({"ref": str(calls), "query": "x"}))
					return ModelTurn(None, [call], None, "completed")
				with patch.object(loop, "generate", side_effect=generate), redirect_stderr(io.StringIO()):
					result = embed.run_headless("Look it up", **options)
				self.assertEqual((result["stop_reason"], result["steps"], calls), ("max_steps", limit, limit))
				self.assertEqual(nudged, [step + 1 for step in after])
				self.assertEqual(embed.prompts_and_answers(result["messages"])[1:], [{"role": "user", "content": "Look it up"}])

	def test_headless_never_builds_a_container_runtime(self):
		with Stub() as stub, patch.dict(os.environ, {"PROVIDER": "qwen", "QWEN_BASE_URL": stub.url, "FALLBACK": "none"}), \
		     patch.object(main_module, "DockerRuntime", side_effect=AssertionError("container runtime in -p mode")), \
		     redirect_stderr(io.StringIO()), patch("sys.stdout", new_callable=io.StringIO) as out:
			code = main_module.main(["-p", "hello"])
		self.assertEqual(code, 0)
		self.assertTrue(json.loads(out.getvalue())["ok"])

	def test_without_p_the_container_path_is_unchanged(self):
		runtime = unittest.mock.MagicMock()
		runtime.conversation = {}
		run = loop.AgentRun([], "done", 1)
		with patch.object(main_module, "DockerRuntime", return_value=runtime), \
		     patch.object(main_module, "agent_loop", return_value=run) as agent, \
		     patch("sys.stdout", new_callable=io.StringIO):
			main_module.main(["list", "the", "files"])
		runtime.setup.assert_called_once()
		runtime.teardown.assert_called_once()
		agent.assert_called_once_with(prompt="list the files", runtime=runtime, history=None, allow_text=True, verbose=True)
		self.assertFalse(runtime.in_turn)


# ---------------------------------------------------------------------------
# The boundary
# ---------------------------------------------------------------------------

class BoundaryTests(unittest.TestCase):
	"""./test.sh lint, with the one new exception named: mcp.py reaches the host, in -p mode only."""
	PATTERN = re.compile(r"^[ \t]*(import|from)[ \t]+(subprocess|shutil|os\.path)|(^|[^._a-zA-Z0-9])open\(|Path\("
	                     r"|os\.(walk|remove|mkdir|makedirs|system|popen)\(", re.M)
	ALLOWED = {"runtime.py": "the container's only way to the world",
	           "mcp.py": "headless mode on the host: spawns MCP servers, reads the caller's files"}

	def test_only_runtime_and_mcp_reach_the_world(self):
		for path in sorted((ROOT / "agent_loop").glob("*.py")):
			if path.name in self.ALLOWED:
				continue
			hits = self.PATTERN.findall(path.read_text())
			self.assertEqual(hits, [], f"{path.name} reaches the world directly")

	def test_the_container_path_cannot_reach_mcp(self):
		for name in ("loop.py", "tools.py", "runtime.py", "providers.py", "web.py", "images.py", "context.py"):
			source = (ROOT / "agent_loop" / name).read_text()
			self.assertNotRegex(source, r"from \.mcp import|from \. import .*\bmcp\b|import agent_loop\.mcp", name)


# ---------------------------------------------------------------------------
# Live: the real self-hosted Qwen, AGENT_LOOP_LIVE=1
# ---------------------------------------------------------------------------

@unittest.skipUnless(os.environ.get("AGENT_LOOP_LIVE") == "1", "set AGENT_LOOP_LIVE=1 to call the real Qwen")
class LiveQwenTests(unittest.TestCase):
	URL = os.environ.get("QWEN_BASE_URL", "http://lemontree:9000/v1")

	def test_qwen_calls_mcp_tools_end_to_end(self):
		with tempfile.TemporaryDirectory() as tmp:
			config = os.path.join(tmp, "mcp.json")
			with open(config, "w") as f:
				json.dump({"mcpServers": {"fake": {"command": sys.executable, "args": [FAKE]}}}, f)
			started = time.monotonic()
			proc = run_cli(["-p", "Use the echo tool to echo the word 'barbershop', then tell me exactly what it returned.",
			                "--output-format", "stream-json", "--mcp-config", config,
			                "--allowed-tools", "mcp__fake__echo,mcp__fake__fail", "--max-steps", "6", "--thinking", "off"],
			               self.URL, timeout=300)
		got = events(proc.stdout)
		print(f"\nlive qwen: {time.monotonic() - started:.1f}s", *[json.dumps(e)[:300] for e in got], sep="\n  ",
		      file=sys.stderr)
		self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
		uses = [e for e in got if e["type"] == "tool_use"]
		self.assertTrue(uses, "Qwen never called a tool")
		self.assertEqual(uses[0]["name"], "mcp__fake__echo")
		self.assertIn("barbershop", json.dumps(uses[0]["input"]).lower())
		self.assertIn("barbershop", got[-1]["answer"].lower())


if __name__ == "__main__":
	unittest.main()
