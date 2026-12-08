"""Headless, MCP-only agent-loop: `python -m agent_loop -p`, and the same thing in-process.

	python -m agent_loop -p "what does Thrash say about barbering?" \\
		--output-format stream-json --mcp-config mcp.json --allowed-tools "mcp__rgba__*"

	from agent_loop.embed import run_headless
	result = run_headless(prompt, mcp_config=config, allowed_tools=["mcp__rgba__*"], on_event=print)

No container and no built-in tools. The model reaches only the MCP tools it is handed,
plus `done`; a request for anything else is refused before a server or a model is
touched. That is the whole safety argument for running on the host (docs/EMBED.md).

stdout is events (stream-json) or one result object (json); stderr is the log.
"""

import argparse
import fnmatch
import json
import os
import re
import sys
import time
import uuid
from dataclasses import asdict

from . import mcp
from .context import ContextBudget, model_limits
from .loop import REPETITION_NUDGE, STALL_NUDGE, TRUNCATION_NUDGE, AgentRun, agent_loop, log
from .providers import DEFAULT_PROVIDER, TRACKER, default_model
from .tools import DONE_TOOL

DEFAULT_MAX_STEPS = 20
TOOL_HISTORY = ("auto", "keep", "drop")
BYTES_PER_TOKEN = 3  # 3.3 measured on editing_core JSON through Qwen's tokenizer
MAX_TOOL_OUTPUT_CHARS = 20_000  # the registry's own cap; small windows get less (tool_output_cap)

SYSTEM_PROMPT = '''
	You are an assistant that works through the tools you are given.
	RULES:
	- Every turn must call at least one tool; there is no way to reply with plain text.
	- Look things up with the tools rather than guessing at what they could tell you.
	- If you announce that you are going to call a tool, call it in the same turn.
	- The task ends only when you call `done`, so call it as soon as you have what you need.
	- Call `done` for either outcome: `answer` is the complete reply for the user, or what
	  you tried and why it could not be done. Never keep calling tools hoping it changes.
'''


class Refused(ValueError):
	"""A request headless mode will not run, such as a built-in tool."""


def check_allowed(patterns) -> None:
	"""Only MCP names and `done`: fs_*, shell_run, web_* and image_view do not exist here."""
	for pattern in patterns:
		if pattern != DONE_TOOL and not pattern.startswith("mcp__"):
			raise Refused(f"headless mode exposes only MCP tools (mcp__<server>__<tool>) and done; "
			              f"refusing {pattern!r}")


def select(tools: list, patterns) -> list:
	if patterns is None:
		return tools
	for pattern in patterns:
		if pattern != DONE_TOOL and not any(fnmatch.fnmatchcase(t.name, pattern) for t in tools):
			log(f"[headless] --allowed-tools {pattern!r} matches no MCP tool")
	return [t for t in tools if any(fnmatch.fnmatchcase(t.name, p) for p in patterns)]


def tool_output_cap() -> int:
	"""A quarter of the window in characters, 8k on Qwen 9B's 32k: one verbose transcript
	must not crowd out the rest of the turn."""
	return min(MAX_TOOL_OUTPUT_CHARS, model_limits()[0] // 4)


# User messages the loop writes itself; an earlier turn's prompt is any other.
LOOP_NOTES = (STALL_NUDGE, REPETITION_NUDGE, TRUNCATION_NUDGE.split("{")[0], "Image observations:",
              "image_view could not attach images")


def prompts_and_answers(history: list) -> list:
	"""Earlier turns as each prompt and its `done` answer, without their tool traffic."""
	kept, done_calls, prev = [], set(), {}
	for item in history:
		role, content = item.get("role"), item.get("content")
		if item.get("type") == "function_call" and item.get("name") == DONE_TOOL:
			done_calls.add(item.get("call_id"))
		answer = role == "assistant" and prev.get("type") == "function_call_output" and prev.get("call_id") in done_calls
		prompt = role == "user" and isinstance(content, str) and not content.startswith(LOOP_NOTES)
		if role == "system" or answer or prompt:
			kept.append(item)
		prev = item
	return kept


def history_to_send(history: list, policy: str, max_output_tokens: int | None) -> list:
	"""What the model is sent of earlier turns. `auto` keeps their tool calls and results
	while they leave the output reserve and a quarter of the window for this turn, and
	sends only prompts and answers once they do not: on a 32k window one turn of
	transcripts can leave no room for the next. --history-out keeps everything either way.

	Not ContextBudget: it counts a token per byte, about 3x high for JSON, and refused or
	cleared Qwen 9B runs at under half its real window."""
	if policy == "keep" or not history:
		return history
	if policy == "auto":
		window, output = model_limits()
		need = ContextBudget.size(history, []) // BYTES_PER_TOKEN + (max_output_tokens or output) + window // 4
		if need <= window:
			return history
		log(f"[headless] earlier turns sent as prompts and answers only (~{need} tokens needed, window {window})")
	return prompts_and_answers(history)


def usage_since(before: dict) -> dict:
	now = asdict(TRACKER.total)
	return {k: round(now[k] - before.get(k, 0), 8) if isinstance(now[k], float) else now[k] - before.get(k, 0)
	        for k in now}


def run_headless(prompt: str, *, mcp_config: dict | None = None, allowed_tools=None,
                 system_prompt: str | None = None, append_system_prompt: str | None = None,
                 max_steps: int = DEFAULT_MAX_STEPS, max_output_tokens: int | None = None,
                 thinking: bool | None = None, history: list | None = None, on_event=None,
                 max_tool_output: int | None = None, tool_history: str = "auto") -> dict:
	"""One turn. Returns the result event plus `messages`, the next turn's `history`.

	Events, in order: init, then tool_use / tool_result / text as they happen, then result.
	Raises Refused, before starting anything, if `allowed_tools` names a non-MCP tool.
	"""
	if allowed_tools is not None:
		check_allowed(allowed_tools)
	emit = on_event or (lambda _: None)
	started, session = time.monotonic(), uuid.uuid4().hex
	before, calls = asdict(TRACKER.total), TRACKER.calls
	system = SYSTEM_PROMPT if system_prompt is None else system_prompt
	if append_system_prompt:
		system = f"{system.rstrip()}\n\n{append_system_prompt}"
	history = list(history or [])
	sent = history_to_send(history, tool_history, max_output_tokens)
	final: dict = {}

	def forward(event: dict) -> None:
		if event["type"] == "result":
			event = {**event, "ms": round((time.monotonic() - started) * 1000), "usage": usage_since(before),
			         "calls": TRACKER.calls - calls, "session": session}
			final.update(event)
		emit(event)

	run: AgentRun | None = None
	try:
		cap = max_tool_output or tool_output_cap()
		with mcp.connect(mcp_config or {"mcpServers": {}}, cap) as (_, tools):
			tools = select(tools, allowed_tools)
			forward({"type": "init", "provider": os.getenv("PROVIDER", DEFAULT_PROVIDER).lower(),
			         "model": default_model(), "tools": [DONE_TOOL, *(t.name for t in tools)], "session": session})
			# No ContextBudget (history_to_send says why). Past the real window, the
			# provider's refusal is the result's error.
			run = agent_loop(prompt, None, max_steps=max_steps, system_prompt=system, history=sent,
			                 verbose=False, max_output_tokens=max_output_tokens, thinking=thinking,
			                 extra_tools=tools, builtins=False, on_event=forward)
	except Exception as exc:  # noqa: BLE001 - a crash is still a result to report
		error = f"{type(exc).__name__}: {exc}"
		log(f"[ERROR] {error}")
		if not final:
			forward({"type": "result", "ok": False, "answer": error, "stop_reason": "error", "steps": 0, "error": error})
	if run is None:
		return {**final, "messages": history}
	# The record keeps every earlier turn whole, whatever the model was sent.
	return {**final, "messages": [*history, *run.messages[len(sent):]] if history else run.messages}


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------

def parser() -> argparse.ArgumentParser:
	p = argparse.ArgumentParser(prog="python -m agent_loop -p",
	                            description="Headless, MCP-only: no container, no built-in tools.")
	p.add_argument("-p", "--print", dest="prompt", nargs="?", const="", required=True,
	               help="the prompt; empty reads it from stdin")
	p.add_argument("--output-format", choices=("json", "stream-json"), default="json")
	p.add_argument("--mcp-config", action="append", default=[], help="JSON file or JSON text; repeatable")
	p.add_argument("--allowed-tools", "--allowedTools", action="append",
	               help="comma or space separated; globs allowed (mcp__rgba__*); default every MCP tool")
	p.add_argument("--system-prompt-file")
	p.add_argument("--system-prompt")
	p.add_argument("--append-system-prompt")
	p.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
	p.add_argument("--max-output-tokens", type=int)
	p.add_argument("--max-tool-output", type=int, help="chars of one MCP result the model sees; default from the window")
	p.add_argument("--thinking", choices=("on", "off"))
	p.add_argument("--history-in")
	p.add_argument("--history-out")
	p.add_argument("--tool-history", choices=TOOL_HISTORY, default="auto",
	               help="earlier turns' tool calls and results: keep, drop, or keep while they fit")
	return p


def cli(argv: list[str]) -> int:
	"""Exit 0 when the run ended with `done`, 1 when it did not, 2 when it was refused."""
	try:
		args = parser().parse_args(argv)
	except SystemExit as exc:
		return int(exc.code or 0)
	allowed = None
	if args.allowed_tools is not None:
		allowed = [p for chunk in args.allowed_tools for p in re.split(r"[,\s]+", chunk) if p]
	try:
		if allowed is not None:
			check_allowed(allowed)
		prompt = args.prompt or sys.stdin.read()
		config: dict = {"mcpServers": {}}
		for source in args.mcp_config:
			config["mcpServers"].update(mcp.servers_config(mcp.load_config(source)))
		mcp.servers(config)  # a bad entry is a usage error, not a failed run
		system = mcp.read_text(args.system_prompt_file) if args.system_prompt_file else args.system_prompt
		history = None
		if args.history_in:
			history = json.loads(mcp.read_text(args.history_in))
			history = history["messages"] if isinstance(history, dict) else history
			if not isinstance(history, list):
				raise ValueError("--history-in must hold a list of messages")
	except (Refused, ValueError, OSError) as exc:
		print(f"agent_loop -p: {exc}", file=sys.stderr)
		return 2
	if not prompt.strip():
		print("agent_loop -p: empty prompt", file=sys.stderr)
		return 2

	out, sys.stdout = sys.stdout, sys.stderr  # stray prints must not corrupt the event stream
	try:
		def write(event: dict) -> None:
			out.write(json.dumps(event) + "\n")
			out.flush()
		result = run_headless(
			prompt, mcp_config=config, allowed_tools=allowed, system_prompt=system,
			append_system_prompt=args.append_system_prompt, max_steps=args.max_steps,
			max_output_tokens=args.max_output_tokens, history=history, max_tool_output=args.max_tool_output,
			tool_history=args.tool_history,
			thinking=None if args.thinking is None else args.thinking == "on",
			on_event=write if args.output_format == "stream-json" else None,
		)
		messages = result.pop("messages")
		if args.output_format == "json":
			result.pop("type", None)
			json.dump(result, out, indent=2)
			out.write("\n")
			out.flush()
		if args.history_out:
			try:
				mcp.write_text(args.history_out, json.dumps(messages, ensure_ascii=False))
			except OSError as exc:
				log(f"[ERROR] --history-out: {exc}")
				return 1
	finally:
		sys.stdout = out
	return 0 if result.get("ok") else 1
