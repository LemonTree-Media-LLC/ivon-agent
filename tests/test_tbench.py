# AI_OWNED
"""The Terminal-Bench adapter, without Harbor and without a model.

	AGENT_TARGET=test AGENT_ENTRYPOINT=python ./run.sh -m tests.test_tbench

Two halves. The host-side helpers (evals/tbench/common.py) are pure functions: model
name to env, .env parsing, result JSON to Harbor's context. The container side
(evals/tbench/entry.py) is run for real against a scratch root, with `agent_loop`
replaced by a stub that writes a file the way a model would - so what is tested is the
plumbing around the loop: root selection, the .git cleanup, the result JSON, the exit
code. The loop itself is covered by ./test.sh agent.
"""

import io
import json
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from unittest import mock

from agent_loop.loop import AgentRun
from agent_loop import loop as loop_module
from agent_loop.providers import Message
from evals.tbench import common, entry


def check(label: str, passed: bool, detail: str = "") -> bool:
	print(f"[{'PASS' if passed else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
	return passed


# --- common.py ------------------------------------------------------------------

def test_split_model(results: list[bool]) -> None:
	results.append(check("split_model: provider/alias", common.split_model("fireworks/kimi-k3") ==
	                     {"PROVIDER": "fireworks", "MODEL": "kimi-k3"}))
	results.append(check("split_model: openai uses OPENAI_MODEL", common.split_model("openai/gpt-5.5") ==
	                     {"PROVIDER": "openai", "MODEL": "gpt-5.5", "OPENAI_MODEL": "gpt-5.5"}))
	results.append(check("split_model: qwen uses QWEN_MODEL", common.split_model("Qwen/Qwen3-8B") ==
	                     {"PROVIDER": "qwen", "MODEL": "Qwen3-8B", "QWEN_MODEL": "Qwen3-8B"}))
	results.append(check("split_model: no slash is MODEL only", common.split_model("glm-5.3") == {"MODEL": "glm-5.3"}))
	results.append(check("split_model: None is nothing", common.split_model(None) == {}))


def test_read_dotenv(results: list[bool]) -> None:
	with tempfile.NamedTemporaryFile("w", suffix=".env", delete=False) as f:
		f.write("# comment\n\nPROVIDER=fireworks\nMODEL = 'kimi-k3'\nOPENAI_MODEL=\"gpt\"\nbad line\n")
		path = f.name
	try:
		got = common.read_dotenv(path)
	finally:
		os.unlink(path)
	results.append(check("read_dotenv: keys, quotes, comments", got ==
	                     {"PROVIDER": "fireworks", "MODEL": "kimi-k3", "OPENAI_MODEL": "gpt"}, str(got)))
	results.append(check("read_dotenv: missing file is empty", common.read_dotenv("/nonexistent/.env") == {}))


def test_agent_env(results: list[bool]) -> None:
	extra = {"FIREWORKS_API_KEY": "from-ae", "PROVIDER": "together"}
	shell = {"FIREWORKS_API_KEY": "from-shell", "TOGETHER_API_KEY": "from-shell", "HOME": "/x", "AWS_SECRET": "no"}
	dotenv = {"TOGETHER_API_KEY": "from-file", "OPENAI_API_KEY": "from-file", "MODEL": "glm-5.3-flash"}
	env = common.agent_env("fireworks/kimi-k3", [extra, shell, dotenv])
	results.append(check("agent_env: --ae beats shell beats .env",
	                     env["FIREWORKS_API_KEY"] == "from-ae" and env["TOGETHER_API_KEY"] == "from-shell"
	                     and env["OPENAI_API_KEY"] == "from-file", str(env)))
	results.append(check("agent_env: --model beats every source for PROVIDER/MODEL",
	                     env["PROVIDER"] == "fireworks" and env["MODEL"] == "kimi-k3"))
	results.append(check("agent_env: only allowlisted keys cross", "HOME" not in env and "AWS_SECRET" not in env))
	results.append(check("agent_env: PYTHONPATH points at the install", env["PYTHONPATH"] == common.REMOTE_DIR))
	qwen = common.agent_env("qwen/qwen4", [{"QWEN_MODEL": "qwen3.5-9b", "MODEL": "old-model", "QWEN_THINKING": "1", "QWEN_SEED": "0"}])
	results.append(check("agent_env: explicit Qwen 4 overrides stale model settings", qwen["MODEL"] == "qwen4" and qwen["QWEN_MODEL"] == "qwen4"))
	results.append(check("agent_env: Qwen sampling settings survive", qwen["QWEN_THINKING"] == "1" and qwen["QWEN_SEED"] == "0"))
	claude = common.agent_env("anthropic/claude-haiku-5-5", [{"ANTHROPIC_API_KEY": "fixture"}])
	results.append(check("agent_env: managed shell credentials include Anthropic", claude["ANTHROPIC_API_KEY"] == "fixture"))
	search = common.agent_env("qwen/qwen4", [{"BRAVE_SEARCH_API_KEY": "search-fixture", "WEB_SEARCH_PROVIDER": "brave"}])
	results.append(check("agent_env: GAIA search credentials reach its tools", search["BRAVE_SEARCH_API_KEY"] == "search-fixture" and search["WEB_SEARCH_PROVIDER"] == "brave"))
	with mock.patch.dict(os.environ, {"AGENT_ENV_FILE": "/dev/null"}), mock.patch.object(common, "read_dotenv", return_value={}) as read:
		common.host_sources({}, "/repo/.env")
		results.append(check("host_sources: benchmark disables legacy dotenv", read.call_args.args == ("/dev/null",)))
	env = common.agent_env(None, [{}, {}, dotenv])
	results.append(check("agent_env: without --model the sources decide", env.get("MODEL") == "glm-5.3-flash"
	                     and "PROVIDER" not in env))


def test_context_from_result(results: list[bool]) -> None:
	result = {"ok": True, "answer": "did it", "stop_reason": "done", "steps": 7, "calls": 7,
	          "model": "glm-5.3-flash", "provider": "fireworks",
	          "usage": {"input_tokens": 1000, "cached_input_tokens": 400, "output_tokens": 50,
	                    "reasoning_tokens": 10, "cost_usd": 0.0012, "fallback_calls": 1}}
	ctx = common.context_from_result(result)
	results.append(check("context_from_result: tokens and cost",
	                     (ctx["n_input_tokens"], ctx["n_cache_tokens"], ctx["n_output_tokens"], ctx["cost_usd"])
	                     == (1000, 400, 50, 0.0012)))
	results.append(check("context_from_result: metadata carries the stop reason",
	                     ctx["metadata"]["stop_reason"] == "done" and ctx["metadata"]["fallback_calls"] == 1))
	ctx = common.context_from_result({"ok": False, "stop_reason": "error"})
	results.append(check("context_from_result: a crash with no usage is zeros, not a crash here",
	                     ctx["n_input_tokens"] == 0 and ctx["cost_usd"] == 0.0 and ctx["metadata"]["ok"] is False))


# --- entry.py -------------------------------------------------------------------

def fake_loop(*, prompt, runtime, max_steps, tools, system_prompt, **kwargs):
	"""What a model would do with `write hello.txt`: one tool call, then done. Records the
	arguments so the test can see what the entry script asked for."""
	fake_loop.seen = {"prompt": prompt, "root": str(runtime.root), "max_steps": max_steps,
	                  "tools": list(tools), "system_prompt": system_prompt, **kwargs}
	runtime.write("hello.txt", "Hello, world!\n")
	msgs = [Message(role="system", content=system_prompt), Message(role="user", content=prompt),
	        Message(role="assistant", content="wrote hello.txt")]
	return AgentRun(msgs, "done", 2)


def scratch_root() -> str:
	"""A task directory the runtime can initialise. In the test image commands drop to
	the `sandbox` user, so the root must be group-writable the way /work is: made under
	it (setgid gives the group) and opened up, since mkdtemp's 700 would refuse `git
	init`. A Harbor task image has no sandbox user and none of this matters there."""
	root = tempfile.mkdtemp(dir="/work" if os.path.isdir("/work") else None)
	os.chmod(root, 0o2775)
	return root


def run_entry(root: str, instruction: str, extra: list[str] | None = None) -> tuple[int, dict]:
	with tempfile.TemporaryDirectory() as tmp:
		ins = os.path.join(tmp, "instruction.md")
		with open(ins, "w") as f:
			f.write(instruction)
		out = io.StringIO()
		with mock.patch.object(entry, "agent_loop", fake_loop), redirect_stdout(out):
			code = entry.main(["--root", root, "--instruction", ins, "--max-steps", "9", *(extra or [])])
	return code, json.loads(out.getvalue())


def test_entry(results: list[bool]) -> None:
	root = scratch_root()
	try:
		with open(os.path.join(root, "existing.txt"), "w") as f:
			f.write("keep me\n")
		transcript = os.path.join(tempfile.gettempdir(), "tbench-transcript.json")
		code, result = run_entry(root, "Create hello.txt\n", ["--transcript", transcript])
		seen = fake_loop.seen
		results.append(check("entry: exit 0 with a result JSON", code == 0 and result["ok"] and result["stop_reason"] == "done"))
		results.append(check("entry: the runtime root is the task directory", seen["root"] == os.path.realpath(root), seen["root"]))
		results.append(check("entry: the instruction is the prompt", seen["prompt"] == "Create hello.txt"))
		results.append(check("entry: --max-steps reaches the loop", seen["max_steps"] == 9))
		results.append(check("entry: reserves the model's answer budget",
		                     seen["context_budget"].mode == "auto-clear" and
		                     seen["max_output_tokens"] == seen["context_budget"].output and
		                     result["context_budget"]["output_reserve"] == seen["max_output_tokens"]))
		results.append(check("entry: no web or toy tools", seen["tools"] == entry.TOOLS and "web_fetch" not in seen["tools"]
		                     and "multiply" not in seen["tools"]))
		results.append(check("entry: the prompt names the working directory", os.path.realpath(root) in seen["system_prompt"]))
		results.append(check("entry: the model's file is in place", open(os.path.join(root, "hello.txt")).read() == "Hello, world!\n"))
		results.append(check("entry: what was there is still there", open(os.path.join(root, "existing.txt")).read() == "keep me\n"))
		results.append(check("entry: the .git that setup() made is gone", not os.path.exists(os.path.join(root, ".git"))))
		results.append(check("entry: result carries usage and tools", "usage" in result and result["tools"][-1] == "done"))
		with open(transcript) as f:
			msgs = json.load(f)
		results.append(check("entry: transcript is the message list", len(msgs) == 3 and msgs[1]["content"] == "Create hello.txt"))
		os.unlink(transcript)
		code, custom = run_entry(root, "Find visual evidence", ["--tools", "image_view,web_search,web_fetch"])
		results.append(check("entry: explicit GAIA tools reach the loop and report", fake_loop.seen["tools"] == ["image_view", "web_search", "web_fetch"] and custom["tools"] == ["image_view", "web_search", "web_fetch", "done"]))
	finally:
		shutil.rmtree(root, ignore_errors=True)

	# A task directory that already is a repository keeps it.
	root = scratch_root()
	try:
		os.makedirs(os.path.join(root, ".git"))
		with open(os.path.join(root, ".git", "HEAD"), "w") as f:
			f.write("ref: refs/heads/main\n")
		code, _ = run_entry(root, "anything")
		results.append(check("entry: a pre-existing .git is left alone",
		                     open(os.path.join(root, ".git", "HEAD")).read() == "ref: refs/heads/main\n"))
	finally:
		shutil.rmtree(root, ignore_errors=True)

	# A loop that crashes is still a result, and still exit 0 - Harbor grades the tree
	# either way, and `ok: false` says what happened.
	def crashing(**_):
		raise RuntimeError("provider exploded")

	root = scratch_root()
	try:
		with mock.patch.object(entry, "agent_loop", crashing):
			with tempfile.TemporaryDirectory() as tmp:
				ins = os.path.join(tmp, "i.md")
				open(ins, "w").write("x")
				out = io.StringIO()
				with redirect_stdout(out):
					code = entry.main(["--root", root, "--instruction", ins])
		result = json.loads(out.getvalue())
		results.append(check("entry: a crash is exit 0 with ok=false and the error as the answer",
		                     code == 0 and not result["ok"] and result["stop_reason"] == "error"
		                     and "provider exploded" in result["answer"]))
		results.append(check("entry: .git is cleaned up after a crash too", not os.path.exists(os.path.join(root, ".git"))))
	finally:
		shutil.rmtree(root, ignore_errors=True)


def test_entry_context_limit(results: list[bool]) -> None:
	"""An oversized request must stop locally and still leave a gradeable result."""
	root = scratch_root()
	try:
		with tempfile.TemporaryDirectory() as tmp:
			ins = os.path.join(tmp, "instruction.md")
			with open(ins, "w") as f:
				f.write("x" * 32768)
			out = io.StringIO()
			with mock.patch.dict(os.environ, {"CONTEXT_WINDOW_TOKENS": "8192", "MAX_OUTPUT_TOKENS": "2048"}), \
			     mock.patch.object(loop_module, "generate") as provider, redirect_stdout(out):
				code = entry.main(["--root", root, "--instruction", ins])
			result = json.loads(out.getvalue())
			results.append(check("entry: oversized request never reaches provider",
			                     provider.call_count == 0 and "too large" in result["answer"]))
			results.append(check("entry: context stop preserves grading and exact budget",
			                     code == 0 and result["stop_reason"] == "error" and
			                     result["context_budget"] == {"mode": "auto-clear", "window": 8192, "output_reserve": 2048}))
	finally:
		shutil.rmtree(root, ignore_errors=True)


def main() -> int:
	results: list[bool] = []
	for t in (test_split_model, test_read_dotenv, test_agent_env, test_context_from_result, test_entry, test_entry_context_limit):
		t(results)
	print(f"\n{sum(results)}/{len(results)} passed")
	return 0 if all(results) else 1


if __name__ == "__main__":
	sys.exit(main())
