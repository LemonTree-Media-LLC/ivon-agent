# AI_OWNED
"""The MCP client against fake servers, offline: stdio (tests/fake_mcp.py) and Streamable HTTP.

	.venv/bin/python -m pytest tests/test_mcp.py
"""

import base64
import json
import os
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

from PIL import Image

from agent_loop import mcp
from agent_loop.tools import ToolCall, ToolRegistry

FAKE = str(Path(__file__).with_name("fake_mcp.py"))


def png() -> str:
	out = BytesIO()
	Image.new("RGB", (64, 48), "red").save(out, format="PNG")
	return base64.b64encode(out.getvalue()).decode()


def stdio_spec(**env):
	return {"command": sys.executable, "args": [FAKE], "env": {"FAKE_MCP_PNG": png(), **env}}


class StdioTests(unittest.TestCase):
	def setUp(self):
		self.server = mcp.server("fake", {**stdio_spec(), "timeout": 5})
		self.server.start()
		self.addCleanup(self.server.close)
		self.registry = ToolRegistry(mcp.tools_for(self.server))

	def test_lists_every_page_as_prefixed_tools(self):
		tools = mcp.tools_for(self.server)
		self.assertEqual([t.name for t in tools],
		                 ["mcp__fake__echo", "mcp__fake__fail", "mcp__fake__picture", "mcp__fake__slow", "mcp__fake__crash"])
		self.assertEqual(tools[0].input_schema["required"], ["text"])
		self.assertEqual(tools[0].description, "Echo text back.")

	def run_tool(self, name, **args):
		return self.registry.execute(ToolCall("c1", f"mcp__fake__{name}", json.dumps(args)))

	def test_call_skips_notifications_and_answers_server_ping(self):
		result = self.run_tool("echo", text="hi")
		self.assertTrue(result.ok, result.output)
		self.assertEqual(result.output, "echo: hi")

	def test_is_error_is_a_failed_result_with_the_message(self):
		result = self.run_tool("fail")
		self.assertFalse(result.ok)
		self.assertIn("the index is offline", result.output)

	def test_image_content_becomes_attachments_like_image_view(self):
		result = self.run_tool("picture")
		self.assertTrue(result.ok, result.output)
		self.assertIn("a red square", result.output)
		parts = result.metadata["attachments"]
		images = [p for p in parts if p["type"] == "input_image"]
		self.assertEqual(len(images), 1)
		self.assertTrue(images[0]["image_url"].startswith("data:image/jpeg;base64,"))
		self.assertEqual(result.metadata["images"], 1)

	def test_timeout_fails_the_call_and_the_server_stays_usable(self):
		self.server.timeout = 0.5
		started = time.monotonic()
		result = self.run_tool("slow", s=2)
		self.assertLess(time.monotonic() - started, 1.5)
		self.assertFalse(result.ok)
		self.assertIn("timed out", result.output)
		self.server.timeout = 10
		# The late reply to the abandoned call must not be mistaken for this one's.
		self.assertEqual(self.run_tool("echo", text="after").output, "echo: after")

	def test_crash_mid_call_reports_exit_and_later_calls_fail_fast(self):
		result = self.run_tool("crash")
		self.assertFalse(result.ok)
		self.assertIn("exited", result.output)
		self.assertIn("3", result.output)
		started = time.monotonic()
		again = self.run_tool("echo", text="x")
		self.assertFalse(again.ok)
		self.assertLess(time.monotonic() - started, 1)

	def test_close_reaps_the_process(self):
		proc = self.server.proc
		self.server.close()
		self.assertIsNotNone(proc.poll())


class StartupTests(unittest.TestCase):
	def test_missing_command_is_a_clear_error(self):
		server = mcp.server("nope", {"command": "/definitely/not/here"})
		with self.assertRaises(mcp.McpError) as ctx:
			server.start()
		self.assertIn("nope", str(ctx.exception))

	def test_exit_before_initialize_is_a_clear_error(self):
		server = mcp.server("dead", {**stdio_spec(FAKE_MCP_MODE="exit"), "startup_timeout": 5})
		started = time.monotonic()
		with self.assertRaises(mcp.McpError) as ctx:
			server.start()
		self.assertLess(time.monotonic() - started, 4)
		self.assertIn("7", str(ctx.exception))
		server.close()

	def test_bad_config_is_rejected(self):
		with self.assertRaises(ValueError):
			mcp.server("x", {"args": []})
		with self.assertRaises(ValueError):
			mcp.servers({"servers": {}})

	def test_connect_starts_all_and_closes_all(self):
		config = {"mcpServers": {"a": stdio_spec(), "b": stdio_spec()}}
		with mcp.connect(config) as (servers, tools):
			self.assertEqual(len(tools), 10)
			procs = [s.proc for s in servers]
		self.assertTrue(all(p.poll() is not None for p in procs))

	def test_long_text_is_capped_with_a_note(self):
		result = mcp.to_result({"content": [{"type": "text", "text": "x" * 500}]}, "mcp__a__b", max_chars=100)
		self.assertTrue(result.ok)
		self.assertTrue(result.output.startswith("x" * 100))
		self.assertIn("truncated 400 chars", result.output)
		self.assertLess(len(result.output), 250)

	def test_names_are_sanitized_for_function_calling(self):
		self.assertEqual(mcp.tool_name("my server", "find.clips"), "mcp__my_server__find_clips")


class HttpFake(BaseHTTPRequestHandler):
	sessions: list = []

	def log_message(self, *_):
		pass

	def do_POST(self):
		message = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
		HttpFake.sessions.append(self.headers.get("Mcp-Session-Id"))
		if "id" not in message:
			self.send_response(202)
			self.end_headers()
			return
		method = message["method"]
		if method == "initialize":
			body = {"jsonrpc": "2.0", "id": message["id"], "result": {
				"protocolVersion": message["params"]["protocolVersion"], "capabilities": {"tools": {}},
				"serverInfo": {"name": "http-fake", "version": "0"}}}
			self.json(body, {"Mcp-Session-Id": "sess-1"})
		elif method == "tools/list":
			self.json({"jsonrpc": "2.0", "id": message["id"], "result": {"tools": [
				{"name": "find", "description": "Find clips.", "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}}}]}})
		elif method == "tools/call":
			# Answer as an event stream, with a notification ahead of the response.
			self.send_response(200)
			self.send_header("Content-Type", "text/event-stream")
			self.end_headers()
			events = [{"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progress": 1}},
			          {"jsonrpc": "2.0", "id": message["id"], "result": {"content": [
				          {"type": "text", "text": f"found {message['params']['arguments']['q']}"}]}}]
			for event in events:
				self.wfile.write(f"event: message\ndata: {json.dumps(event)}\n\n".encode())
				self.wfile.flush()

	def do_DELETE(self):
		HttpFake.sessions.append(("DELETE", self.headers.get("Mcp-Session-Id")))
		self.send_response(200)
		self.end_headers()

	def json(self, body, headers=None):
		data = json.dumps(body).encode()
		self.send_response(200)
		self.send_header("Content-Type", "application/json")
		for k, v in (headers or {}).items():
			self.send_header(k, v)
		self.send_header("Content-Length", str(len(data)))
		self.end_headers()
		self.wfile.write(data)


class HttpTests(unittest.TestCase):
	def test_streamable_http_json_and_sse(self):
		HttpFake.sessions = []
		httpd = ThreadingHTTPServer(("127.0.0.1", 0), HttpFake)
		threading.Thread(target=httpd.serve_forever, daemon=True).start()
		self.addCleanup(httpd.shutdown)
		url = f"http://127.0.0.1:{httpd.server_port}/mcp"
		with mcp.connect({"mcpServers": {"web": {"type": "http", "url": url, "headers": {"X-Key": "k"}}}}) as (_, tools):
			self.assertEqual([t.name for t in tools], ["mcp__web__find"])
			result = ToolRegistry(tools).execute(ToolCall("c", "mcp__web__find", '{"q": "barber"}'))
			self.assertTrue(result.ok, result.output)
			self.assertEqual(result.output, "found barber")
		# Everything after initialize carries the session; close ends it.
		self.assertIsNone(HttpFake.sessions[0])
		self.assertTrue(all(s == "sess-1" for s in HttpFake.sessions[1:-1]))
		self.assertEqual(HttpFake.sessions[-1], ("DELETE", "sess-1"))


if __name__ == "__main__":
	unittest.main()
