"""Headless, MCP-only agent-loop: `python -m agent_loop -p`, and the same thing in-process.

	python -m agent_loop -p "what does Thrash say about barbering?" \\
		--output-format stream-json --mcp-config mcp.json --allowed-tools "mcp__rgba__*"

	from agent_loop.embed import run_headless
	result = run_headless(prompt, mcp_config=config, allowed_tools=["mcp__rgba__*"], on_event=print)

By default the model reaches only the MCP tools it is handed, plus `done`. The caller can add
web_search and web_fetch by name, and with `--cwd FOLDER` every tool of a normal Ivon session,
whose commands and file access stay in the OS sandbox. A request for a tool that was not opened
this way is refused before a server or a model is touched (docs/EMBED.md).

stdout is events (stream-json) or one result object (json); stderr is the log.
"""

import argparse
import fnmatch
from hashlib import sha256
import json
import os
import re
import sys
import time
import uuid
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial

from . import ivon_account, mcp
from .context import ContextBudget, model_limits
from .loop import AgentRun, TurnControl, agent_loop, is_prompt, log
from .providers import DEFAULT_PROVIDER, DEFAULT_MODELS, RETRY_WAIT, CostTracker, RetryWait, default_model, model_spec, without_keys
from .tools import DONE_TOOL, WEB_TOOLS, Tool, ToolResult, web_tools
from .web import WebClient

DEFAULT_MAX_STEPS = 100
TOOL_HISTORY = ("auto", "keep", "drop")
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
	- You are told when your steps run low. Until then, a failed lookup is a reason to try
	  another source or work from what you have, not to stop.
'''


class Refused(ValueError):
	"""A request headless mode will not run, such as a built-in tool."""


def check_allowed(patterns, workspace=None) -> None:
	"""Without a workspace, only MCP names, `done` and the two web tools by their full names."""
	if workspace:
		return
	for pattern in patterns:
		if pattern not in (DONE_TOOL, *WEB_TOOLS) and not pattern.startswith("mcp__"):
			raise Refused(f"without --cwd, headless mode exposes only MCP tools (mcp__<server>__<tool>), {', '.join(WEB_TOOLS)} and done; "
			              f"refusing {pattern!r}")


def select(tools: list, patterns) -> list:
	if patterns is None:
		return tools
	for pattern in patterns:
		if pattern != DONE_TOOL and not any(fnmatch.fnmatchcase(t.name, pattern) for t in tools):
			log(f"[headless] --allowed-tools {pattern!r} matches no tool")
	return [t for t in tools if any(fnmatch.fnmatchcase(t.name, p) for p in patterns)]


def tool_output_cap() -> int:
	"""A quarter of the window in characters, 8k on Qwen 9B's 32k: one verbose transcript
	must not crowd out the rest of the turn."""
	return min(MAX_TOOL_OUTPUT_CHARS, model_limits()[0] // 4)


def prompts_and_answers(history: list) -> list:
	"""Earlier turns as each prompt and its `done` answer, without their tool traffic."""
	kept, done_calls, prev = [], set(), {}
	for item in history:
		role, content = item.get("role"), item.get("content")
		if item.get("type") == "function_call" and item.get("name") == DONE_TOOL:
			done_calls.add(item.get("call_id"))
		answer = role == "assistant" and prev.get("type") == "function_call_output" and prev.get("call_id") in done_calls \
		         and prev.get("output") == content  # not a refused `done`
		if role == "system" or answer or is_prompt(item):
			kept.append(item)
		prev = item
	return kept


class SavedResults:
	"""MCP-only runs keep captured output in their caller-owned history file."""
	name = "mcp__agent_loop__search_result"

	def __init__(self, entries):
		self.entries = dict(entries)

	def save(self, text):
		ref = sha256(text.encode("utf-8")).hexdigest()[:24]
		self.entries[ref] = text
		return f"Saved result ref={ref}. Use {self.name}(ref, query) for omitted text."

	def search(self, ref, query):
		if ref not in self.entries or not query:
			return "Unknown result reference or empty query."
		text = self.entries[ref]
		at = text.find(query)
		if at < 0:
			return "No match."
		start = max(text.rfind("\n", 0, at) + 1, at - 256)
		end = text.find("\n", at)
		return text[start:min(end if end >= 0 else len(text), at + 1500)]

	def tool(self):
		return Tool(self.name, "Find an exact substring in saved tool output. Use the ref from its preview.",
		            {"type": "object", "properties": {"ref": {"type": "string"}, "query": {"type": "string"}},
		             "required": ["ref", "query"]}, self.search)


class Helpers:
	"""Agents that a run starts itself, each in a conversation of its own, such as a reviewer who did not write the work.

	They work one at a time with the run's own MCP tools and model, and their calls count towards its usage.
	Only a caller that allows the tool by its exact name offers it.
	"""
	name = "mcp__agent_loop__start_agent"
	most, steps = 8, 30

	def __init__(self, start):
		self.start, self.started = start, 0

	def run(self, instructions):
		if not instructions.strip():
			return ToolResult(ok=False, output="Give the agent its instructions.")
		if self.started == self.most:
			return ToolResult(ok=False, output=f"This run has already started {self.most} agents. Finish with what you have.")
		self.started += 1
		log(f"[headless] helper {self.started}")
		run = self.start(instructions, self.steps)
		if run.ok:
			return ToolResult(ok=True, output=run.answer)
		return ToolResult(ok=False, output=f"The agent stopped without an answer ({run.stop_reason}). Start another one, or go on without it.")

	def tool(self):
		return Tool(self.name, "Start a fresh agent and wait for its answer. It has your tools and workspace but has not seen this "
		            "conversation, so its instructions must hold everything it needs: the task, the paths of the files to read and the form "
		            "of the answer. Use it for a second opinion on work that you have written to a file. Do not tell it your own opinion.",
		            {"type": "object", "properties": {"instructions": {"type": "string"}}, "required": ["instructions"]}, self.run)


def totals(tracker: CostTracker) -> dict:
	"""What a run has used so far. `failed_attempts` are requests whose tokens and cost nobody reported;
	`refused_attempts` are those among them that a provider turned away."""
	usage = {k: round(v, 8) if isinstance(v, float) else v for k, v in asdict(tracker.total).items()}
	return {"usage": usage, "calls": tracker.calls, "failed_attempts": tracker.failed_attempts,
	        "refused_attempts": tracker.refused_attempts}


def helper(instructions, steps, *, tools, **common) -> AgentRun:
	return agent_loop(instructions, None, max_steps=steps, nudge_steps=[steps // 2, steps * 5 // 6], extra_tools=tools,
	                  context_budget=ContextBudget("compaction"), **common)


# Early enough to stop open-ended research while there is still room to produce, check and save the work.
NUDGE_SHARES = (30, 60, 85)


def run_headless(prompt: str, *, mcp_config: dict | None = None, allowed_tools=None,
                 system_prompt: str | None = None, append_system_prompt: str | None = None,
                 max_steps: int = DEFAULT_MAX_STEPS, nudge_steps: int | None = None, max_output_tokens: int | None = None,
                 thinking: bool | None = None, history: list | None = None, on_event=None,
                 max_tool_output: int | None = None, tool_history: str = "auto", control: TurnControl | None = None,
                 workspace=None) -> dict:
	"""One turn. Returns the result event plus `messages`, the next turn's `history`.

	Events, in order: init, then usage / tool_use / tool_result / text as they happen, then result.
	`usage` follows each model call and each failed attempt, and is the total of the run so far.
	`workspace` opens a normal session's tools: a context manager that takes the run's WebClient (ivon/native.py).
	Raises Refused, before starting anything, if `allowed_tools` names a built-in tool that needs a workspace and there is none.
	"""
	if type(max_steps) is not int or max_steps < 1:
		raise Refused("--max-steps must be a positive integer")
	if nudge_steps is not None and (type(nudge_steps) is not int or not 1 <= nudge_steps < max_steps):
		raise Refused("--nudge-steps must be a positive integer less than --max-steps")
	if nudge_steps is None and max_steps > 1:
		nudge_steps = sorted({max(1, max_steps * share // 100) for share in NUDGE_SHARES})
	if allowed_tools is not None:
		check_allowed(allowed_tools, workspace)
	emit = on_event or (lambda _: None)
	started, session = time.monotonic(), control.task_id if control else uuid.uuid4().hex
	# Told after every model call, a summary or an image batch included, so a caller can stop a run that costs too much.
	tracker = CostTracker(on_record=lambda: emit({"type": "usage", **totals(tracker)}))
	system = SYSTEM_PROMPT if system_prompt is None else system_prompt
	if append_system_prompt:
		system = f"{system.rstrip()}\n\n{append_system_prompt}"
	history = list(history or [])
	saved = SavedResults(history[0].get("_saved_results", {}) if history else {})
	if history:
		history[0] = {k: v for k, v in history[0].items() if k != "_saved_results"}
	sent = prompts_and_answers(history) if tool_history == "drop" else history
	final: dict = {}

	def forward(event: dict) -> None:
		if event["type"] == "result":
			event = {**event, "ms": round((time.monotonic() - started) * 1000), **totals(tracker),
			         "session": session}
			final.update(event)
		emit(event)

	run: AgentRun | None = None
	waits = RETRY_WAIT.set(RETRY_WAIT.get() or (RetryWait(lambda: control.interrupted) if control else None))
	try:
		cap = max_tool_output or tool_output_cap()
		can_search = allowed_tools is None or any(fnmatch.fnmatchcase(saved.name, p) for p in allowed_tools)
		named, web = allowed_tools or (), WebClient(tracker=tracker)
		opened = workspace(web) if workspace else nullcontext([t for t in web_tools(web) if t.name in named])
		with mcp.connect(mcp_config or {"mcpServers": {}}) as (_, tools), opened as own:
			tools = select([*tools, saved.tool(), *own], None if allowed_tools is None else [p for p in named if p != Helpers.name])
			common = dict(system_prompt=system, verbose=False, max_output_tokens=max_output_tokens, thinking=thinking, tracker=tracker,
			              builtins=False, control=None, save_tool_result=saved.save if can_search else None,
			              max_tool_output=min(cap, MAX_TOOL_OUTPUT_CHARS))
			if Helpers.name in named:
				tools.append(Helpers(partial(helper, tools=list(tools), **common)).tool())
			forward({"type": "init", "provider": os.getenv("PROVIDER", DEFAULT_PROVIDER).lower(),
			         "model": default_model(), "tools": [DONE_TOOL, *(t.name for t in tools)], "session": session})
			run = agent_loop(prompt, None, **common | {"control": control}, max_steps=max_steps, nudge_steps=nudge_steps, history=sent,
			                 extra_tools=tools, on_event=forward, report_outcome=True,
			                 context_budget=ContextBudget("compaction" if tool_history == "auto" else "keep"))
	except Exception as exc:  # noqa: BLE001 - a crash is still a result to report
		error = without_keys(f"{type(exc).__name__}: {exc}")
		log(f"[ERROR] {error}")
		if not final:
			forward({"type": "result", "ok": False, "answer": error, "stop_reason": "error", "steps": 0, "error": error})
	finally:
		RETRY_WAIT.reset(waits)
		if control:
			control.close()
	messages = list(run.messages) if run else history
	if run and history and tool_history == "drop":
		messages = [*history, *run.messages[len(sent):]]
	if saved.entries and messages:
		messages[0] = {**messages[0], "_saved_results": saved.entries}
	return {**final, "messages": messages}


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------

def parser() -> argparse.ArgumentParser:
	p = argparse.ArgumentParser(prog="ivon runner -p",
	                            description="Headless: the caller's MCP tools, web_search and web_fetch by name, and with --cwd every Ivon tool.")
	p.add_argument("--cwd", help="workspace folder: adds the shell, file, image, web and preview tools of a normal Ivon session, in its sandbox")
	p.add_argument("-p", "--print", dest="prompt", nargs="?", const="", required=True,
	               help="the prompt; empty reads it from stdin")
	p.add_argument("--output-format", choices=("json", "stream-json"), default="json")
	p.add_argument("--mcp-config", action="append", default=[], help="JSON file or JSON text; repeatable")
	p.add_argument("--allowed-tools", "--allowedTools", action="append",
	               help="comma or space separated; globs allowed (mcp__rgba__*); default every MCP tool, and with --cwd every Ivon tool. "
	                    "Without --cwd, web_search and web_fetch only by full name")
	p.add_argument("--system-prompt-file")
	p.add_argument("--system-prompt")
	p.add_argument("--append-system-prompt")
	p.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="model steps per prompt (default: %(default)s)")
	p.add_argument("--nudge-steps", type=int, help="send one progress reminder after N steps (default: after 30%%, 60%% and 85%% of --max-steps)")
	p.add_argument("--max-output-tokens", type=int)
	p.add_argument("--max-tool-output", type=int, help="chars of one MCP result the model sees; default from the window")
	p.add_argument("--thinking", choices=("on", "off"))
	p.add_argument("--provider", choices=tuple(DEFAULT_MODELS), help="override the provider for this run")
	p.add_argument("--model", help="catalog alias or model ID for this run")
	p.add_argument("--fallback-provider", choices=tuple(DEFAULT_MODELS), help="opt in to a second provider")
	p.add_argument("--fallback-model", help="explicit fallback model; requires --fallback-provider")
	p.add_argument("--effort", choices=("off", "on", "none", "low", "medium", "high", "xhigh", "max"))
	p.add_argument("--qwen-base-url", help="self-hosted Qwen OpenAI-compatible base URL")
	p.add_argument("--history-in")
	p.add_argument("--history-out")
	p.add_argument("--tool-history", choices=TOOL_HISTORY, default="auto",
	               help="earlier turns' tool calls and results: keep, drop, or summarize older exchanges near the context limit")
	return p


def cli(argv: list[str], *, default_provider: str | None = None, default_qwen: str | None = None, workspace=None) -> int:
	"""Exit 0 when the run ended with `done`, 1 when it did not, 2 when it was refused.

	`workspace` turns the --cwd folder into run_headless's `workspace`, or raises ValueError.
	"""
	try:
		args = parser().parse_args(argv)
	except SystemExit as exc:
		return int(exc.code or 0)
	provider = args.provider or os.getenv("PROVIDER") or default_provider or DEFAULT_PROVIDER
	overrides = {"PROVIDER": provider}
	if args.model:
		overrides["MODEL"] = args.model
	elif args.provider and args.provider != os.getenv("PROVIDER"):
		overrides["MODEL"] = default_qwen if provider == "qwen" and default_qwen else DEFAULT_MODELS[provider]
	elif provider == "qwen" and default_qwen and not (os.getenv("MODEL") or os.getenv("QWEN_MODEL")):
		overrides["MODEL"] = default_qwen
	if args.qwen_base_url is not None:
		url = ivon_account.server_parts(args.qwen_base_url)
		if url is None or url.username or url.password or url.query or url.fragment:
			print("ivon runner: --qwen-base-url needs an HTTP(S) URL without credentials, a query or a fragment", file=sys.stderr)
			return 2
		overrides.update(ivon_account.flagged_server(args.qwen_base_url))
	if args.effort:
		if provider == "qwen":
			spec = model_spec(overrides.get("MODEL") or default_model(), provider)
			levels = spec.template_efforts if spec else ()
			if args.effort not in ("off", "on", "none", "high", *levels):
				print(f"ivon runner: this Qwen model takes --effort {', '.join(('off', 'on', *levels))}", file=sys.stderr)
				return 2
			if args.effort in levels:
				overrides["REASONING_EFFORT"] = args.effort
			thinking = "off" if args.effort in ("off", "none") else "on"
			if args.thinking and args.thinking != thinking:
				print("ivon runner: --effort and --thinking disagree", file=sys.stderr)
				return 2
			args.thinking = thinking
		else:
			overrides["REASONING_EFFORT"] = {"off": "none", "on": "high"}.get(args.effort, args.effort)
	if bool(args.fallback_provider) != bool(args.fallback_model):
		print("ivon runner: use --fallback-provider and --fallback-model together", file=sys.stderr)
		return 2
	if args.fallback_provider:
		overrides.update(FALLBACK_PROVIDER=args.fallback_provider, FALLBACK_MODEL=args.fallback_model)
	before = {key: os.environ.get(key) for key in overrides}
	os.environ.update(overrides)
	try:
		asked = provider.lower(), os.getenv("FALLBACK_PROVIDER", "").strip().lower()
		try:
			ivon_account.check_server_flag(args.qwen_base_url, *asked)
			if "qwen" in asked and ivon_account.runner_needs_account() and not ivon_account.load():
				raise Refused("not signed in; run ivon login")
		except ValueError as refusal:
			print(f"ivon: {refusal}", file=sys.stderr)
			return 2
		args.open_workspace = workspace
		return _cli(args)
	finally:
		for key, value in before.items():
			if value is None:
				os.environ.pop(key, None)
			else:
				os.environ[key] = value


def _cli(args) -> int:
	allowed = opener = None
	if args.allowed_tools is not None:
		allowed = [p for chunk in args.allowed_tools for p in re.split(r"[,\s]+", chunk) if p]
	try:
		if args.cwd is not None:
			if args.open_workspace is None:
				raise Refused("--cwd needs the ivon command: ivon runner -p")
			opener = args.open_workspace(args.cwd)
		if allowed is not None:
			check_allowed(allowed, opener)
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
			append_system_prompt="\n\n".join(filter(None, [args.append_system_prompt, opener and f"Your file and command tools work in {args.cwd}."])),
			max_steps=args.max_steps, nudge_steps=args.nudge_steps,
			max_output_tokens=args.max_output_tokens, history=history, max_tool_output=args.max_tool_output,
			tool_history=args.tool_history, workspace=opener,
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
	except Refused as exc:
		print(f"agent_loop -p: {exc}", file=sys.stderr)
		return 2
	finally:
		sys.stdout = out
	return 0 if result.get("ok") else 1
