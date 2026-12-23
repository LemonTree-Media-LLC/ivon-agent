"""A small MCP client: the tools of stdio and Streamable HTTP servers, as agent-loop Tools.

	with connect({"mcpServers": {"rgba": {"command": "editing-core", "args": ["mcp"]}}}) as (_, tools):
		agent_loop(prompt, None, extra_tools=tools, builtins=False)

Headless mode (docs/EMBED.md) connects to the servers named in --mcp-config.
The coding tools reuse only the stdio JSON-RPC transport with a process launched
by runtime.py under the same sandbox and identity as shell commands.

Hand-rolled rather than the `mcp` SDK: the client half of the protocol is a page of
JSON-RPC, and the SDK would bring a server stack (starlette, uvicorn, pydantic) into an
image that runs none of it.
"""

import base64
import itertools
import json
import os
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

try:
	import httpx2 as httpx
except ModuleNotFoundError:  # older openai SDKs ship plain httpx
	import httpx

from .images import convert
from .tools import Tool, ToolResult

MAX_REPLY_BYTES = 16 * 1024 * 1024  # serialized JSON-RPC, including embedded images
PROTOCOL_VERSION = "2025-06-18"
TIMEOUT_S = 120.0  # one tool call; a config's "timeout" overrides it per server
STARTUP_TIMEOUT_S = 60.0  # spawn, initialize and tools/list; a footage index loads slowly
CLOSE_GRACE_S = 2.0
CLIENT_INFO = {"name": "agent-loop", "version": "0.1"}


class McpError(RuntimeError):
	"""A server that would not start, went away, timed out, or answered with an error."""


def log(*args) -> None:
	print(*args, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Transports
# ---------------------------------------------------------------------------

class Server:
	"""The handshake, paging and calls both transports share; they differ in `_exchange`."""

	def __init__(self, name: str, timeout: float | None = None, startup_timeout: float | None = None):
		self.name = name
		self.timeout = float(timeout or TIMEOUT_S)
		self.startup_timeout = float(startup_timeout or STARTUP_TIMEOUT_S)
		self.ids = itertools.count(1)
		self.info: dict = {}

	def start(self) -> "Server":
		self._open()
		self.info = self.request("initialize", {
			"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": CLIENT_INFO,
		}, self.startup_timeout)
		self.notify("notifications/initialized")
		return self

	def request(self, method: str, params: dict | None = None, timeout: float | None = None) -> dict:
		message = {"jsonrpc": "2.0", "id": next(self.ids), "method": method, "params": params or {}}
		reply = self._exchange(message, timeout or self.timeout)
		if "error" in reply:
			error = reply["error"] if isinstance(reply["error"], dict) else {"message": str(reply["error"])}
			raise McpError(f"mcp server {self.name!r}: {method} failed: {error.get('message', error)}")
		return reply.get("result") or {}

	def notify(self, method: str, params: dict | None = None) -> None:
		self._exchange({"jsonrpc": "2.0", "method": method, **({"params": params} if params else {})}, self.timeout)

	def list_tools(self) -> list[dict]:
		tools, cursor = [], None
		while True:
			page = self.request("tools/list", {"cursor": cursor} if cursor else {}, self.startup_timeout)
			tools.extend(page.get("tools") or [])
			cursor = page.get("nextCursor")
			if not cursor:
				return tools

	def call_tool(self, name: str, arguments: dict) -> dict:
		return self.request("tools/call", {"name": name, "arguments": arguments})

	def _open(self) -> None:
		raise NotImplementedError

	def _exchange(self, message: dict, timeout: float) -> dict:
		raise NotImplementedError

	def close(self) -> None:
		raise NotImplementedError


class StdioServer(Server):
	"""A child process speaking newline-delimited JSON-RPC on stdin/stdout.

	A reader thread owns stdout, so a call can time out without wedging the pipe: its
	late reply is matched by id and dropped. Its stderr is ours, which is the log.
	"""

	def __init__(self, name: str, command: str, args=(), env: dict | None = None, cwd: str | None = None, **kw):
		super().__init__(name, **kw)
		self.command = [command, *map(str, args)]
		self.env = {**os.environ, **{k: str(v) for k, v in (env or {}).items()}}
		self.cwd = cwd
		self.proc: subprocess.Popen | None = None
		self.pending: dict = {}  # id -> (Event, [reply])
		self.lock = threading.Lock()  # guards pending, exited and stdin
		self.exited = ""

	def _open(self) -> None:
		try:
			process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
			                           env=self.env, cwd=self.cwd)
		except OSError as exc:
			raise McpError(f"mcp server {self.name!r} could not start: {exc}") from exc
		self.attach(process)

	def attach(self, process):
		"""Reuse the line-delimited JSON-RPC transport with a runtime-owned child."""
		self.proc = process
		threading.Thread(target=self._read, name=f"mcp-{self.name}", daemon=True).start()

	def _read(self) -> None:
		why = ""
		for raw in iter(lambda: self.proc.stdout.readline(MAX_REPLY_BYTES + 1), b""):
			if len(raw) > MAX_REPLY_BYTES:
				why = f"reply exceeded {MAX_REPLY_BYTES} bytes; request fewer results"
				self.proc.kill()
				break
			try:
				message = json.loads(raw)
			except (ValueError, RecursionError):
				log(f"[mcp {self.name}] not JSON on stdout: {raw[:200]!r}")
				continue
			if not isinstance(message, dict):
				continue
			if "method" in message:
				if "id" in message:
					self._answer(message)
				elif message["method"] == "notifications/message":
					log(f"[mcp {self.name}] {(message.get('params') or {}).get('data')}")
				continue
			with self.lock:
				slot = self.pending.pop(message.get("id"), None)
			if slot:
				slot[1].append(message)
				slot[0].set()
		self.proc.stdout.close()
		try:
			code = self.proc.wait(CLOSE_GRACE_S)
			why = why or f"exited with code {code}"
		except subprocess.TimeoutExpired:
			why = "closed its stdout"
		with self.lock:
			self.exited = f"mcp server {self.name!r} {why}"
			slots, self.pending = list(self.pending.values()), {}
		for event, _ in slots:
			event.set()

	def _answer(self, message: dict) -> None:
		"""A request from the server. We offer no client capabilities, so only ping."""
		if message["method"] == "ping":
			reply = {"jsonrpc": "2.0", "id": message["id"], "result": {}}
		else:
			reply = {"jsonrpc": "2.0", "id": message["id"],
			         "error": {"code": -32601, "message": f"client does not support {message['method']}"}}
		try:
			self._write(reply)
		except McpError:
			pass

	def _write(self, message: dict) -> None:
		with self.lock:
			if self.exited:
				raise McpError(self.exited)
			try:
				self.proc.stdin.write(json.dumps(message).encode() + b"\n")
				self.proc.stdin.flush()
			except (OSError, ValueError) as exc:
				raise McpError(f"mcp server {self.name!r} is not reading its input: {exc}") from exc

	def _exchange(self, message: dict, timeout: float) -> dict:
		if self.proc is None:
			raise McpError(f"mcp server {self.name!r} is not started")
		if "id" not in message:
			self._write(message)
			return {}
		event, reply = threading.Event(), []
		with self.lock:
			if self.exited:
				raise McpError(self.exited)
			self.pending[message["id"]] = (event, reply)
		self._write(message)
		if not event.wait(timeout):
			with self.lock:
				self.pending.pop(message["id"], None)
			try:
				self._write({"jsonrpc": "2.0", "method": "notifications/cancelled",
				             "params": {"requestId": message["id"], "reason": "timed out"}})
			except McpError:
				pass
			raise McpError(f"mcp server {self.name!r}: {message['method']} timed out after {timeout:g}s")
		if not reply:
			raise McpError(f"{self.exited} during {message['method']}")
		return reply[0]

	def close(self) -> None:
		"""Close stdin, then SIGTERM, then SIGKILL, a grace period apart (the MCP stdio rule)."""
		proc = self.proc
		if proc is None:
			return
		with self.lock:
			try:
				proc.stdin.close()
			except OSError:
				pass
		for stop in (None, proc.terminate, proc.kill):
			if proc.poll() is not None:
				break
			if stop:
				stop()
			try:
				proc.wait(CLOSE_GRACE_S)
				break
			except subprocess.TimeoutExpired:
				continue


class HttpServer(Server):
	"""Streamable HTTP: one POST per message; the reply is JSON or an event stream."""

	def __init__(self, name: str, url: str, headers: dict | None = None, **kw):
		super().__init__(name, **kw)
		self.url = url
		self.headers = {k: str(v) for k, v in (headers or {}).items()}
		self.session: str | None = None
		self.client = None

	def _open(self) -> None:
		self.client = httpx.Client(timeout=self.startup_timeout, follow_redirects=False)

	def _headers(self) -> dict:
		headers = {**self.headers, "Content-Type": "application/json",
		           "Accept-Encoding": "identity", "Accept": "application/json, text/event-stream"}
		if self.session:
			headers["Mcp-Session-Id"] = self.session
		if self.info.get("protocolVersion"):
			headers["MCP-Protocol-Version"] = self.info["protocolVersion"]
		return headers

	def _exchange(self, message: dict, timeout: float) -> dict:
		if self.client is None:
			raise McpError(f"mcp server {self.name!r} is not started")
		method = message["method"]
		try:
			with self.client.stream("POST", self.url, content=json.dumps(message).encode(),
			                        headers=self._headers(), timeout=timeout) as resp:
				if resp.status_code >= 400:
					raise McpError(f"mcp server {self.name!r}: {method} got HTTP {resp.status_code}")
				self.session = resp.headers.get("mcp-session-id") or self.session
				if "id" not in message:
					return {}
				if resp.headers.get("content-encoding", "identity").lower() != "identity":
					raise McpError("MCP response must use identity encoding")
				if resp.headers.get("content-type", "").startswith("text/event-stream"):
					return self._from_stream(resp, message)
				return json.loads(b"".join(self._bounded_chunks(resp)))
		except httpx.TimeoutException as exc:
			raise McpError(f"mcp server {self.name!r}: {method} timed out after {timeout:g}s") from exc
		except (httpx.HTTPError, ValueError) as exc:
			raise McpError(f"mcp server {self.name!r}: {method} failed: {type(exc).__name__}: {exc}") from exc

	@staticmethod
	def _bounded_chunks(resp):
		total = 0
		for chunk in resp.iter_raw():
			total += len(chunk)
			if total > MAX_REPLY_BYTES:
				raise McpError(f"MCP reply exceeded {MAX_REPLY_BYTES} bytes; request fewer results")
			yield chunk

	def _from_stream(self, resp, message: dict) -> dict:
		pending = bytearray()
		data = []
		event_bytes = 0
		for chunk in itertools.chain(resp.iter_raw(), [b"\n\n"]):
			lines = chunk.split(b"\n")
			pending.extend(lines[0])
			if event_bytes + len(pending) > MAX_REPLY_BYTES:
				raise McpError(f"MCP event exceeded {MAX_REPLY_BYTES} bytes; request fewer results")
			for next_line in lines[1:]:
				line = bytes(pending).rstrip(b"\r")
				event_bytes = event_bytes + len(pending) + 1 if line else 0
				if event_bytes + len(next_line) > MAX_REPLY_BYTES:
					raise McpError(f"MCP event exceeded {MAX_REPLY_BYTES} bytes; request fewer results")
				pending = bytearray(next_line)
				if line.startswith(b"data:"):
					data.append(line[5:].lstrip(b" "))
				elif not line and data:
					event, data = json.loads(b"\n".join(data)), []
					if isinstance(event, dict) and event.get("id") == message["id"] and "method" not in event:
						return event
		raise McpError(f"mcp server {self.name!r}: {message['method']} stream ended without a reply")

	def close(self) -> None:
		if self.client is None:
			return
		if self.session:
			try:
				with self.client.stream("DELETE", self.url, headers=self._headers(), timeout=CLOSE_GRACE_S):
					pass
			except httpx.HTTPError:
				pass
		self.client.close()
		self.client = None


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def server(name: str, spec: dict) -> Server:
	"""One `mcpServers` entry: {"command", "args", "env", "cwd"} or {"type": "http", "url", "headers"}.
	Either may add "timeout" (one call) and "startup_timeout", in seconds."""
	if not isinstance(spec, dict):
		raise ValueError(f"mcp server {name!r}: expected an object")
	kind = spec.get("type") or ("http" if "url" in spec else "stdio")
	limits = {"timeout": spec.get("timeout"), "startup_timeout": spec.get("startup_timeout")}
	if kind == "stdio":
		if not spec.get("command"):
			raise ValueError(f"mcp server {name!r}: stdio needs a command")
		return StdioServer(name, spec["command"], spec.get("args") or [], spec.get("env"), spec.get("cwd"), **limits)
	if kind in ("http", "streamable-http", "streamable_http"):
		if not spec.get("url"):
			raise ValueError(f"mcp server {name!r}: http needs a url")
		return HttpServer(name, spec["url"], spec.get("headers"), **limits)
	raise ValueError(f"mcp server {name!r}: unsupported type {kind!r} (stdio or http)")


def servers_config(config: dict) -> dict:
	"""The `mcpServers` map, or ValueError naming the shape it should have had."""
	if not isinstance(config, dict) or not isinstance(config.get("mcpServers"), dict):
		raise ValueError('MCP config must be {"mcpServers": {"<name>": {...}}}')
	return config["mcpServers"]


def servers(config: dict) -> list[Server]:
	return [server(name, spec) for name, spec in servers_config(config).items()]


def load_config(source: str) -> dict:
	"""--mcp-config: a path to a JSON file, or the JSON itself."""
	return json.loads(source if source.lstrip().startswith("{") else read_text(source))


def read_text(path: str) -> str:
	with open(path, encoding="utf-8") as f:
		return f.read()


def write_text(path: str, text: str) -> None:
	"""Whole or not at all: the next turn must never read half a history."""
	tmp = f"{path}.tmp{os.getpid()}"
	with open(tmp, "w", encoding="utf-8") as f:
		f.write(text)
	os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def tool_name(server_name: str, tool: str) -> str:
	"""Claude Code's spelling, made safe for function names ([A-Za-z0-9_-])."""
	safe = lambda s: re.sub(r"[^A-Za-z0-9_-]", "_", s)  # noqa: E731
	return f"mcp__{safe(server_name)}__{safe(tool)}"


def to_result(result: dict, name: str, max_chars: int | None = None) -> ToolResult:
	"""Text joined; images attached the way image_view attaches them, so the loop batches
	them under the model's image limit; isError a failed result carrying the message.
	`max_chars` caps the text: one transcript should not fill a small model's window."""
	texts: list[str] = []
	parts: list[dict] = []
	for item in result.get("content") or []:
		kind = item.get("type")
		if kind == "text":
			texts.append(item.get("text", ""))
		elif kind == "image":
			# A short caption just before the image is its label, as image_view labels pages.
			caption = texts[-1] if texts and len(texts[-1]) <= 200 else ""
			try:
				images = convert(base64.b64decode(item.get("data", ""), validate=True))
			except Exception as exc:  # noqa: BLE001 - untrusted bytes; the model hears why
				texts.append(f"[image could not be read: {exc}]")
				continue
			n = sum(p["type"] == "input_image" for p in parts) + 1
			parts += [{"type": "input_text", "text": caption or f"{name} image {n}"}, *images]
		elif kind == "resource":
			resource = item.get("resource") or {}
			texts.append(resource.get("text") or f"[resource {resource.get('uri', '')}]")
		elif kind == "resource_link":
			texts.append(f"[{item.get('name') or 'resource'}: {item.get('uri', '')}]")
		else:
			texts.append(f"[{kind} content omitted]")
	if not texts and not parts and result.get("structuredContent") is not None:
		texts.append(json.dumps(result["structuredContent"]))
	output = "\n".join(texts)
	if max_chars is not None and len(output) > max_chars:
		output = (output[:max_chars] + f"\n... [truncated {len(output) - max_chars} chars; "
		          "ask for less: a narrower range, fewer results]")
	if result.get("isError"):
		return ToolResult(False, output or "the tool reported an error")
	if not parts:
		return ToolResult(True, output)
	count = sum(p["type"] == "input_image" for p in parts)
	return ToolResult(True, output or f"Attached {count} image(s).", {"attachments": parts, "images": count})


def call(srv: Server, tool: str, name: str, arguments: dict, max_chars: int | None = None) -> ToolResult:
	try:
		return to_result(srv.call_tool(tool, arguments), name, max_chars)
	except McpError as exc:
		return ToolResult(False, str(exc))


def tools_for(srv: Server, max_chars: int | None = None) -> list[Tool]:
	tools = []
	for spec in srv.list_tools():
		name = tool_name(srv.name, spec["name"])
		schema = spec.get("inputSchema") if isinstance(spec.get("inputSchema"), dict) else {}
		tools.append(Tool(
			name=name,
			description=spec.get("description") or spec.get("title") or "",
			input_schema={"type": "object", "properties": {}, **schema},
			# A closure, not partial(**kw): a tool may well take an argument called `name`.
			execute=lambda _tool=spec["name"], _name=name, **arguments: call(srv, _tool, _name, arguments, max_chars),
		))
	return tools


@contextmanager
def connect(config: dict, max_chars: int | None = None):
	"""Start every server in parallel and yield (servers, tools); close them all on the way out.
	One that will not start fails the whole run: an assistant missing its tools guesses."""
	started = servers(config)
	try:
		with ThreadPoolExecutor(max(1, len(started))) as pool:
			lists = list(pool.map(lambda s: tools_for(s.start(), max_chars), started))
		yield started, [tool for tools in lists for tool in tools]
	finally:
		for srv in started:
			srv.close()
