"""Tool definitions and the registry the agent loop dispatches through.

Tool names use underscores (fs_list, shell_run, ...) because the Responses API only
allows [a-zA-Z0-9_-] in function names.

Tools reach the outside world ONLY through the Runtime they are handed by
build_registry(). Nothing in this module may spawn a process or reach a file on its
own, so that "the agent runs inside the sandbox" is a property of the code rather than
something we remember to arrange. The check that proves it, from the repo root:

	./test.sh lint
"""

import base64
import fnmatch
import json
import posixpath
import re
import time
from datetime import date
from dataclasses import dataclass, field
from functools import partial
from hashlib import sha256
from typing import Any, Callable, Iterable

from .runtime import MAX_CAPTURE_BYTES, DockerRuntime
from .web import Redirected, WebClient


# ---------------------------------------------------------------------------
# Core types
# ---------------------------------------------------------------------------

@dataclass
class ToolCall:
	id: str  # call id; echoed back to the model alongside the tool's result
	name: str  # tool name, looked up in the ToolRegistry
	arguments: str  # JSON-encoded arguments; json.loads() before calling the tool


@dataclass
class ToolResult:
	"""Structured outcome of one tool execution.

	ok        - False if the tool failed (bad args, exception, non-zero exit, ...).
	output    - Text for the model. On failure this is the error description.
	metadata  - Always has exit_code, duration_ms, truncated; tools may add more.
	"""
	ok: bool
	output: str
	metadata: dict[str, Any] = field(default_factory=dict)

	def to_model_output(self) -> str:
		"""String to put in FunctionCallOutputItem.output."""
		return self.output if self.ok else f"error: {self.output}"


MAX_OUTPUT_CHARS = 20_000


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> tuple[str, bool]:
	if len(text) <= limit:
		return text, False
	return text[:limit] + f"\n... [truncated {len(text) - limit} chars]", True


def preview_result(text: str, limit: int, save: Callable[[str], str]) -> str:
	"""Cap before encoding, copying or saving an already materialized tool string."""
	if len(text) <= limit:
		return text
	captured = text[:MAX_CAPTURE_BYTES]
	note = f"Only the first {len(captured)} characters were captured. " if len(captured) < len(text) else ""
	try:
		location = save(captured)
	except Exception:  # A failed archive still has to leave a bounded result.
		location = "Could not save the result. Request a narrower range."
	header = f"[truncated {len(text)}-character tool result. {note}{location}]"
	return (header + "\n" + captured[:2000])[:limit]


def _serialize(value: Any) -> str:
	if isinstance(value, str):
		return value
	# JSON encoding can itself allocate gigabytes for a tool returning a list of repeated strings.
	remaining = MAX_CAPTURE_BYTES
	def fits(item):
		nonlocal remaining
		remaining -= len(item) + 1 if isinstance(item, (str, list, tuple, dict)) else 1
		if remaining < 0:
			return False
		if isinstance(item, dict):
			return all(fits(key) and fits(v) for key, v in item.items())
		return not isinstance(item, (list, tuple)) or all(fits(v) for v in item)
	try:
		if fits(value):
			return json.dumps(value)
	except (TypeError, ValueError, RecursionError) as exc:
		raise ValueError("Tool returned a value that could not be serialized") from exc
	raise ValueError("Structured result exceeded the capture limit; request a narrower range")


@dataclass
class Tool:
	"""One callable the model may invoke, plus the metadata the model needs to pick it."""
	name: str
	description: str
	input_schema: dict  # JSON Schema for the arguments object
	execute: Callable[..., Any]  # called with the model's arguments as kwargs; may return a ToolResult or any value

	def schema(self) -> dict:
		"""Responses API function-tool format."""
		return {
			"type": "function",
			"name": self.name,
			"description": self.description,
			"parameters": self.input_schema,
		}


class ToolRegistry:
	"""Name -> Tool map. Produces the schema list for the model and dispatches its tool calls."""

	def __init__(self, tools: list[Tool] | None = None, *, save_result=None, file_versions=None):
		self.file_versions = file_versions
		self.save_result = save_result
		self.output_limit = MAX_OUTPUT_CHARS
		self._tools: dict[str, Tool] = {}
		for tool in tools or []:
			self.register(tool)

	def register(self, tool: Tool) -> Tool:
		if tool.name in self._tools:
			raise ValueError(f"tool {tool.name!r} is already registered")
		self._tools[tool.name] = tool
		return tool

	def get(self, name: str) -> Tool | None:
		return self._tools.get(name)

	def schema(self) -> list[dict]:
		"""What to pass as `tools` to the provider."""
		return [tool.schema() for tool in self._tools.values()]

	def execute(self, call: ToolCall) -> ToolResult:
		"""Run the tool named in `call`. Never raises: failures come back as ok=False.

		A tool may return a ToolResult directly (to attach its own metadata) or any
		plain value, which is serialized to a string. Either way the result gets
		exit_code / duration_ms / truncated filled in and its output capped.
		"""
		started = time.perf_counter()

		def finish(ok: bool, output: str, meta: dict[str, Any] | None = None) -> ToolResult:
			limit = MAX_OUTPUT_CHARS if call.name == DONE_TOOL else self.output_limit
			if self.save_result and len(output) > limit and call.name != DONE_TOOL:
				output, truncated = preview_result(output, limit, self.save_result), True
			else:
				output, truncated = _truncate(output, limit)
			metadata: dict[str, Any] = {"exit_code": 0 if ok else 1}
			metadata.update(meta or {})
			metadata["duration_ms"] = round((time.perf_counter() - started) * 1000)
			metadata["truncated"] = truncated or bool(metadata.get("truncated"))
			return ToolResult(ok=ok, output=output, metadata=metadata)

		tool = self._tools.get(call.name)
		if tool is None:
			return finish(False, f"unknown tool {call.name!r}; available tools: {sorted(self._tools)}")

		try:
			args = json.loads(call.arguments) if call.arguments else {}
		except json.JSONDecodeError as exc:
			return finish(False, f"arguments for {call.name!r} are not valid JSON: {exc}")
		if not isinstance(args, dict):
			return finish(False, f"arguments for {call.name!r} must be a JSON object, got {type(args).__name__}")

		try:
			track = self.file_versions and call.name in ("shell_run", "exec_command", "write_stdin")
			before = self.file_versions() if track else None
			result = tool.execute(**args)
			if not isinstance(result, ToolResult):
				result = ToolResult(True, _serialize(result))
		except Exception as exc:  # noqa: BLE001 - surface any tool failure to the model
			return finish(False, f"{call.name} raised {type(exc).__name__}: {exc}", {"exception": type(exc).__name__})

		if before is not None and (after := self.file_versions()) is not None:
			changed = [p for p in before.keys() | after.keys() if before.get(p) != after.get(p)]
			if changed:
				result.metadata["changed_files"] = sorted(changed)[:30]
		return finish(result.ok, result.output, result.metadata)

	def __contains__(self, name: str) -> bool:
		return name in self._tools

	def __len__(self) -> int:
		return len(self._tools)


# ---------------------------------------------------------------------------
# Filesystem policy
# ---------------------------------------------------------------------------

SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".mypy_cache", ".pytest_cache"}
MAX_READ_BYTES = 100_000
MAX_SEARCH_FILES = 5_000  # cap on files fetched for one fs_search; keeps the batch bounded


def _looks_binary(data: bytes) -> bool:
	return b"\x00" in data[:2048]


# ---------------------------------------------------------------------------
# Tool implementations
#
# Every fs_/shell_ tool takes the Runtime as its first argument; build_registry
# binds it. Nothing here reads or writes a file on its own.
# ---------------------------------------------------------------------------

def image_view(runtime: DockerRuntime, web: WebClient, source: str | bytes) -> ToolResult:
	"""One input path for URLs, local files, and raw or base64-encoded bytes."""
	from .images import MAX_INPUT_BYTES, convert
	if isinstance(source, bytes):
		data, label = source, "image bytes"
	elif source.startswith(("https://", "http://")):
		data, label = web.image_bytes(source, MAX_INPUT_BYTES), source
	elif source.startswith("data:"):
		header, separator, encoded = source.partition(",")
		if not separator or not header.endswith(";base64") or len(encoded) > (MAX_INPUT_BYTES + 2) // 3 * 4:
			raise ValueError("expected a bounded base64 data URL")
		data, label = base64.b64decode(encoded, validate=True), "image bytes"
	else:
		data, label = runtime.read_bytes(source, max_bytes=MAX_INPUT_BYTES + 1), source
	parts = convert(data)
	count = sum(part["type"] == "input_image" for part in parts)
	return ToolResult(True, f"Attached {count} compressed image(s) from {label}.",
	                  {"attachments": [{"type": "input_text", "text": label}, *parts]})


def fs_list(runtime: DockerRuntime, path: str = ".", recursive: bool = False, max_entries: int = 200) -> ToolResult:
	st = runtime.stat(path)
	if st is None:
		raise FileNotFoundError(f"{path!r} does not exist")
	if not st.is_dir:
		entry = {"path": st.path, "type": "file", "size": st.size}
		return ToolResult(ok=True, output=json.dumps([entry]), metadata={"count": 1})

	# One extra entry so we can tell "exactly max_entries" from "there were more".
	found = runtime.list_dir(path, recursive=recursive, skip=SKIP_DIRS, max_entries=max_entries + 1)
	truncated = len(found) > max_entries
	found = found[:max_entries]

	entries = [
		{"path": f.path + "/", "type": "dir"} if f.is_dir
		else {"path": f.path, "type": "file", "size": f.size}
		for f in found
	]

	output = json.dumps(entries)
	if truncated:
		output += f"\n[stopped after {max_entries} entries; raise max_entries or narrow path]"
	return ToolResult(ok=True, output=output, metadata={"path": st.path, "count": len(entries), "truncated": truncated})


def fs_read(runtime: DockerRuntime, path: str, start_line: int | None = None, end_line: int | None = None) -> ToolResult:
	st = runtime.stat(path)
	if st is None or st.is_dir:
		raise FileNotFoundError(f"{path!r} is not a file")

	# One read, capped: +1 byte tells us whether the file continued past the cap.
	data = runtime.read_bytes(path, max_bytes=MAX_READ_BYTES + 1)
	if _looks_binary(data):
		raise ValueError(f"{path!r} looks binary; refusing to read")
	file_truncated = len(data) > MAX_READ_BYTES
	text = data[:MAX_READ_BYTES].decode("utf-8", errors="replace")
	lines = text.splitlines()

	start = max(start_line or 1, 1)
	end = min(end_line or len(lines), len(lines))
	body = "\n".join(f"{i:>5}\t{lines[i - 1]}" for i in range(start, end + 1))
	if file_truncated and end == len(lines):
		body += f"\n... [file truncated at {MAX_READ_BYTES} bytes]"
	return ToolResult(
		ok=True,
		output=body,
		metadata={
			"path": st.path,
			"total_lines": len(lines),
			"start_line": start,
			"end_line": end,
			"truncated": file_truncated,
		},
	)


def fs_search(
	runtime: DockerRuntime,
	pattern: str,
	path: str = ".",
	glob: str | None = None,
	regex: bool = True,
	case_sensitive: bool = False,
	max_results: int = 100,
) -> ToolResult:
	st = runtime.stat(path)
	if st is None:
		raise FileNotFoundError(f"{path!r} does not exist")

	flags = 0 if case_sensitive else re.IGNORECASE
	rx = re.compile(pattern if regex else re.escape(pattern), flags)

	if st.is_dir:
		found = runtime.list_dir(path, recursive=True, skip=SKIP_DIRS, max_entries=MAX_SEARCH_FILES)
		candidates = [f.path for f in found if not glob or fnmatch.fnmatch(posixpath.basename(f.path), glob)]
	else:
		candidates = [st.path] if not glob or fnmatch.fnmatch(posixpath.basename(st.path), glob) else []

	# One batched fetch rather than a read per file: on a remote runtime the
	# difference is one round trip versus len(candidates) of them.
	contents = runtime.get(candidates)

	matches: list[str] = []
	truncated = False
	files_scanned = 0
	for rel in candidates:
		if truncated:
			break
		data = contents.get(rel, b"")
		if _looks_binary(data):
			continue
		files_scanned += 1
		for lineno, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
			if rx.search(line):
				matches.append(f"{rel}:{lineno}: {line.rstrip(chr(10))[:300]}")
				if len(matches) >= max_results:
					truncated = True
					break

	output = "\n".join(matches) if matches else "no matches"
	if truncated:
		output += f"\n[stopped after {max_results} matches; raise max_results or narrow the search]"
	return ToolResult(
		ok=True,
		output=output,
		metadata={"matches": len(matches), "files_scanned": files_scanned, "truncated": truncated},
	)


def fs_write(runtime: DockerRuntime, path: str, content: str) -> ToolResult:
	"""Create `path`, or replace it wholesale. Parent directories are created.

	The counterpart to fs_patch, which can only edit text that is already there. Without
	this, writing a new file means smuggling it through `shell_run` in a heredoc, and the
	quoting is a coin flip for a small model - the failure then looks like a reasoning
	error when it was really an escaping one.
	"""
	st = runtime.stat(path)
	if st is not None and st.is_dir:
		raise IsADirectoryError(f"{path!r} is a directory")

	runtime.write(path, content)
	rel = runtime.relpath(path)
	lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
	verb = "overwrote" if st is not None else "wrote"
	return ToolResult(
		ok=True,
		output=f"{verb} {rel} ({len(content.encode())} bytes, {lines} lines)",
		metadata={"path": rel, "created": st is None, "bytes": len(content.encode()), "lines": lines},
	)


def fs_patch(runtime: DockerRuntime, path: str, old_string: str, new_string: str, replace_all: bool = False) -> ToolResult:
	st = runtime.stat(path)

	if st is None:
		if old_string != "":
			raise FileNotFoundError(f"{path!r} does not exist; pass old_string='' to create it")
		runtime.write(path, new_string)
		rel = runtime.relpath(path)
		return ToolResult(
			ok=True,
			output=f"created {rel}",
			metadata={"path": rel, "created": True, "bytes": len(new_string.encode())},
		)

	if st.is_dir:
		raise IsADirectoryError(f"{path!r} is not a file")
	if old_string == "":
		raise ValueError("old_string is empty but the file exists; give the exact text to replace")

	text = runtime.read_text(path)
	count = text.count(old_string)
	if count == 0:
		raise ValueError(f"old_string not found in {path!r}; it must match the file exactly (including whitespace)")
	if count > 1 and not replace_all:
		raise ValueError(f"old_string matches {count} places in {path!r}; add more context or set replace_all=true")

	replacements = count if replace_all else 1
	runtime.write(path, text.replace(old_string, new_string, replacements))
	return ToolResult(
		ok=True,
		output=f"patched {st.path} ({replacements} replacement{'s' if replacements != 1 else ''})",
		metadata={"path": st.path, "replacements": replacements},
	)


def shell_run(runtime: DockerRuntime, command: str, cwd: str | None = None, timeout_s: float = 30.0) -> ToolResult:
	result = runtime.run(command, cwd=cwd, timeout_s=timeout_s)

	if result.timed_out:
		return ToolResult(
			ok=False,
			output=f"command timed out after {timeout_s}s\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
			metadata={"exit_code": None, "timed_out": True, "timeout_s": timeout_s},
		)

	parts = [f"exit_code: {result.exit_code}"]
	if result.output_limited:
		parts.append(f"Command stopped after {MAX_CAPTURE_BYTES} bytes of output. Later output was discarded.")
	if result.stdout:
		parts.append(f"stdout:\n{result.stdout.rstrip()}")
	if result.stderr:
		parts.append(f"stderr:\n{result.stderr.rstrip()}")
	return ToolResult(
		ok=result.ok,
		output="\n".join(parts),
		metadata={"exit_code": result.exit_code, "timed_out": False},
	)


# ---------------------------------------------------------------------------
# Web
#
# Both take the WebClient as their first argument; build_registry binds it. The key it
# holds is the agent's, not the model's (docs/WEB.md).
# ---------------------------------------------------------------------------

def web_search(web: WebClient, query: str, limit: int = 8, allowed_domains: list[str] | None = None) -> ToolResult:
	hits = web.search(query, limit=limit, allowed_domains=allowed_domains)
	if not hits:
		return ToolResult(ok=True, output="no results", metadata={"hits": 0})
	lines = []
	for i, h in enumerate(hits, 1):
		lines.append(f"{i}. {h.title}\n   {h.url}" + (f"  ({h.age})" if h.age else "")
		             + (f"\n   {h.snippet}" if h.snippet else ""))
	return ToolResult(ok=True, output="\n".join(lines), metadata={"hits": len(hits)})


def web_fetch(web: WebClient, url: str, prompt: str | None = None) -> ToolResult:
	page = web.fetch(url)
	if isinstance(page, Redirected):
		return ToolResult(
			ok=True,
			output=f"redirect: {page.location}\n{page.url} redirects to another host. "
			       "Call web_fetch with that URL if it is where you meant to go.",
			metadata={"url": page.url, "redirect": page.location},
		)
	meta = {"url": page.url, "chars": len(page.markdown)}
	note = f"[{page.note}]\n\n" if page.note else ""
	if not prompt:
		return ToolResult(ok=True, output=note + page.markdown, metadata=meta)
	answer = web.extract(page.markdown, prompt)
	return ToolResult(
		ok=True,
		output=f"{note}{answer}\n\nsource: {page.url} ({len(page.markdown)} chars; fetch without `prompt` to read it all)",
		metadata={**meta, "extracted": True},
	)


# ---------------------------------------------------------------------------
# Task completion
# ---------------------------------------------------------------------------

DONE_TOOL = "done"


def done(answer: str, completed: bool = True) -> ToolResult:
	"""Terminal tool: the model calls it to submit its final answer, success or failure.

	agent_loop ends the run on the first ok=True result from this tool. A bad call (no
	`answer`, or a blank one) comes back ok=False like any other tool error, so the model
	gets the error and another turn instead of ending the task with nothing to say.
	"""
	if not answer.strip():
		raise ValueError("answer must be a non-empty string holding the full final reply")
	return ToolResult(ok=True, output=answer, metadata={"final": True, "completed": completed is not False})


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

# What builtins=False leaves out. Headless mode refuses any of these by name (docs/EMBED.md).
WEB_TOOLS = ("web_search", "web_fetch")  # The exception: a caller may name these two.
BUILTIN_TOOLS = ("image_view", "fs_list", "fs_read", "fs_search", "fs_write", "fs_patch",
                 "shell_run", "web_search", "web_fetch", "mount_volume")


def build_registry(runtime: DockerRuntime | None, allow: Iterable[str] | None = None,
                   web: WebClient | None = None, *, extra: Iterable[Tool] = (),
                   builtins: bool = True, report_outcome: bool = False) -> ToolRegistry:
	"""Every tool that touches the world is bound to `runtime` here.

	This is the enforcement point. There is no module-level registry, so no caller can
	obtain a filesystem tool without first deciding which runtime it acts on.

	`web` is the WebClient behind web_search / web_fetch; the default one reads its key from
	the environment. Tests pass one whose transport replays fixtures.

	`allow` narrows the set: with it, the model is handed only those tools plus `done`,
	which is never removable because it is the loop's only exit. A caller that wants the
	agent to have no shell says so here, and the tool is then absent from the schema the
	model ever sees - not refused at call time, which would still leave it discoverable.

	`extra` adds tools built elsewhere (MCP's). `builtins=False` leaves out every tool in
	BUILTIN_TOOLS, so the registry holds `done` and `extra` only and needs no runtime.
	`report_outcome=True` makes `done` say whether the task was completed.
	"""
	done_tool = Tool(
		name=DONE_TOOL,
		description=(
			"End the task and submit the final answer. This tool "
			"covers BOTH outcomes: if the task succeeded, `answer` is the complete reply for "
			"the user; if it cannot be completed, call this anyway and use `answer` to say what "
			"was tried and why it failed. `answer` must stand on its own - state the actual "
			"values, file names, and command output you found rather than referring back to "
			"earlier steps. Answer concisely in a few short sentences. "
			"Call it exactly once, by itself."
		),
		input_schema={
			"type": "object",
			"properties": {
				"answer": {"type": "string", "description": "The final answer, or the reason the task failed, in a few concise sentences."},
			},
			"required": ["answer"],
		},
		execute=done,
	)
	if report_outcome:
		done_tool.input_schema["properties"]["completed"] = {
			"type": "boolean", "description": "true if the task was carried out, false if it was not."}
		done_tool.input_schema["required"].append("completed")
	tools = [done_tool, *extra]
	if builtins:
		if runtime is None:
			raise ValueError("the built-in tools need a runtime; pass builtins=False for MCP-only")
		# image_view, done, then the rest: the order the schema has always had.
		image, *rest = _builtin_tools(runtime, web or WebClient(
			credential=runtime.credentials.credential if runtime.credentials else None))
		tools = [image, done_tool, *rest, *extra]
		if runtime._control_socket:
			tools.append(Tool(
				name="mount_volume",
				description="Mount a host folder into this session. Read-only by default; request writable access only when the user asks for it. The session restarts after this tool turn and returns at the mounted path.",
				input_schema={"type": "object", "properties": {
					"host_path": {"type": "string"}, "read_only": {"type": "boolean", "default": True}}, "required": ["host_path"]},
				execute=runtime.mount_volume,
			))
	if allow is not None:
		keep = set(allow) | {DONE_TOOL}
		unknown = keep - {t.name for t in tools}
		if unknown:
			raise ValueError(f"unknown tool(s) in allow: {sorted(unknown)}")
		tools = [t for t in tools if t.name in keep]
	saved_paths = {}
	def save_result(text):
		digest = sha256(text.encode("utf-8")).digest()
		if digest not in saved_paths or runtime.stat(saved_paths[digest]) is None:
			saved_paths[digest] = runtime.save_tool_result(text)
		return "Saved to " + saved_paths[digest]
	can_save = any(t.name in ("fs_search", "fs_read", "shell_run", "exec_command") for t in tools)
	return ToolRegistry(tools, file_versions=getattr(runtime, "file_versions", None) if builtins else None,
	                    save_result=save_result if runtime and can_save else None)


def _builtin_tools(runtime: DockerRuntime, web: WebClient) -> list[Tool]:
	bind = lambda fn: partial(fn, runtime)  # noqa: E731
	return [
		Tool(
			name="image_view",
			description="View a photo or PDF from a URL, local path, or base64 data URL. Images are aggressively compressed; PDFs split into pages automatically.",
			input_schema={"type": "object", "properties": {"source": {"type": "string"}}, "required": ["source"], "additionalProperties": False},
			execute=partial(image_view, runtime, web),
		),
		Tool(
			name="fs_list",
			description=(
				"List files and directories under a path (relative to the working directory). "
				"Skips .git, node_modules, __pycache__, and virtualenvs."
			),
			input_schema={
				"type": "object",
				"properties": {
					"path": {"type": "string", "description": "Directory to list. Defaults to '.'."},
					"recursive": {"type": "boolean", "description": "Walk subdirectories. Defaults to false."},
					"max_entries": {"type": "integer", "description": "Cap on returned entries. Defaults to 200."},
				},
			},
			execute=bind(fs_list),
		),
		Tool(
			name="fs_read",
			description=(
				"Read a text file and return its contents with line numbers. "
				"Use start_line/end_line to read a slice of a large file."
			),
			input_schema={
				"type": "object",
				"properties": {
					"path": {"type": "string", "description": "File path relative to the working directory."},
					"start_line": {"type": "integer", "description": "First line to return (1-based, inclusive)."},
					"end_line": {"type": "integer", "description": "Last line to return (1-based, inclusive)."},
				},
				"required": ["path"],
			},
			execute=bind(fs_read),
		),
		Tool(
			name="fs_search",
			description=(
				"Search file contents for a pattern (grep). Returns matching lines as file:line: text."
			),
			input_schema={
				"type": "object",
				"properties": {
					"pattern": {"type": "string", "description": "Regex (default) or literal text to find."},
					"path": {"type": "string", "description": "File or directory to search. Defaults to '.'."},
					"glob": {"type": "string", "description": "Only search files whose name matches, e.g. '*.py'."},
					"regex": {"type": "boolean", "description": "Treat pattern as a regex. Defaults to true."},
					"case_sensitive": {"type": "boolean", "description": "Defaults to false."},
					"max_results": {"type": "integer", "description": "Cap on returned matches. Defaults to 100."},
				},
				"required": ["pattern"],
			},
			execute=bind(fs_search),
		),
		Tool(
			name="fs_write",
			description=(
				"Create a file, or replace an existing one entirely, with `content`. Parent directories "
				"are created. This is the tool for writing a new file - do not build one with shell "
				"redirection or a heredoc. To change part of a file that already exists, use fs_patch."
			),
			input_schema={
				"type": "object",
				"properties": {
					"path": {"type": "string", "description": "File path relative to the working directory."},
					"content": {"type": "string", "description": "The complete contents of the file."},
				},
				"required": ["path", "content"],
			},
			execute=bind(fs_write),
		),
		Tool(
			name="fs_patch",
			description=(
				"Edit an existing file by replacing an exact string. old_string must appear exactly once "
				"unless replace_all is true. Read the file first so old_string matches exactly. "
				"To create a new file or rewrite one from scratch, use fs_write instead."
			),
			input_schema={
				"type": "object",
				"properties": {
					"path": {"type": "string", "description": "File path relative to the working directory."},
					"old_string": {"type": "string", "description": "Exact text to replace ('' to create a new file)."},
					"new_string": {"type": "string", "description": "Replacement text."},
					"replace_all": {"type": "boolean", "description": "Replace every occurrence. Defaults to false."},
				},
				"required": ["path", "old_string", "new_string"],
			},
			execute=bind(fs_patch),
		),
		Tool(
			name="shell_run",
			description=(
				"Run a shell command in the working directory and return exit code, stdout, and stderr. "
				"Output is truncated; use timeout_s for long-running commands."
			),
			input_schema={
				"type": "object",
				"properties": {
					"command": {"type": "string", "description": "The command line to run via the shell."},
					"cwd": {"type": "string", "description": "Subdirectory to run in. Defaults to the working directory."},
					"timeout_s": {"type": "number", "description": "Kill the command after this many seconds. Defaults to 30."},
				},
				"required": ["command"],
			},
			execute=bind(shell_run),
		),
		*web_tools(web),
	]


def web_tools(web: WebClient) -> list[Tool]:
	"""web_search and web_fetch. They need no runtime, so headless mode can offer them too."""
	today = f"{date.today():%B %Y}"
	return [
		Tool(
			name="web_search",
			description=(
				"Search the web and return ranked results: title, URL, age, and a snippet. Use it "
				"when you do not have a URL yet, then web_fetch the promising result. It is "
				f"{today}: put the year in queries about anything recent. Set allowed_domains "
				"to prefer official documentation when it exists."
			),
			input_schema={
				"type": "object",
				"properties": {
					"query": {"type": "string", "description": "The search query. Supports site:, \"exact phrase\", and -term."},
					"limit": {"type": "integer", "description": "Results to return, 1-20. Defaults to 8."},
					"allowed_domains": {"type": "array", "items": {"type": "string"}, "description": "Only return results from these domains, e.g. [\"docs.python.org\"]."},
				},
				"required": ["query"],
			},
			execute=partial(web_search, web),
		),
		Tool(
			name="web_fetch",
			description=(
				"Fetch a web page or PDF and return its text as markdown. Give `prompt` whenever you know what "
				"you are looking for: a second model reads the whole page and returns only the answer, "
				"which is far cheaper than reading the page yourself. Without `prompt` the page is "
				f"returned as-is, truncated at {MAX_OUTPUT_CHARS} chars. http is upgraded to https; a "
				"redirect to another host is returned rather than followed; private addresses, "
				"other file types, and pages over 10MB are refused. A page that is gone or blocked comes from the "
				"Internet Archive and says so. Cite the URLs you relied on in `done`."
			),
			input_schema={
				"type": "object",
				"properties": {
					"url": {"type": "string", "description": "The http(s) URL to fetch."},
					"prompt": {"type": "string", "description": "What to find in the page, e.g. 'how are graph breaks handled? quote the relevant section'."},
				},
				"required": ["url"],
			},
			execute=partial(web_fetch, web),
		),
	]
