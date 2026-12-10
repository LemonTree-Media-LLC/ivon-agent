# AI_OWNED
"""Container side of the Terminal-Bench adapter: one task, in the task's own container.

Harbor uploads this file next to agent_loop/ under /installed-agent/agent-loop and runs it
from the task's working directory:

	python entry.py --root "$PWD" --instruction /logs/agent/instruction.md \
	    --max-steps 200 --transcript /logs/agent/transcript.json > /logs/agent/result.json

Same Unix contract as `python -m agent_loop`: stdout is one JSON object, stderr is the
trace. It differs from __main__.py in three ways, each a consequence of not owning the
container:

- The runtime root is the task's directory, not /work. Terminal-Bench grades the
  filesystem where the task left it, so the loop has to work there.
- The `.git` that DockerRuntime.setup() creates is removed afterwards if it was not
  there before. The verifier runs against this tree, and a stray repository is the one
  thing our runtime adds that a test could notice.
- The exit code is always 0. Harbor treats a non-zero agent exit as a broken trial and
  would not grade it - but a loop that ran out of steps may still have left the right
  files behind, and that is a score, not an error. `ok` in the JSON says what happened.

This file has no ./test.sh lint obligation (that rule covers agent_loop/), but it still
touches the workspace only through the runtime, so what the model can do and what the
harness can do are the same set of operations.
"""

import argparse
import json
import os
import sys
from dataclasses import asdict

from agent_loop.context import ContextBudget
from agent_loop.loop import AgentRun, agent_loop, log
from agent_loop.providers import TRACKER, default_model
from agent_loop.runtime import UNSAFE_HOST, DockerRuntime

# The five that touch the task tree, plus shell. The toy arithmetic tools would only
# distract, and the web pair is out because most tasks run with the network closed and
# every one of them is meant to be solved from what is in the container.
TOOLS = ["fs_list", "fs_read", "fs_search", "fs_write", "fs_patch", "shell_run"]

SYSTEM_PROMPT = """
	You are an autonomous agent completing a task inside a Linux container. The task is
	graded afterwards by tests that inspect the container's filesystem and the programs
	you leave behind, so the work has to be finished and in place before you stop.

	RULES:
	- Every turn must call at least one tool; there is no way to reply with plain text.
	- Your working directory is {root}. The fs_* tools only reach paths inside it; use
	  shell_run for anything elsewhere (/tmp, /usr, system config, services).
	- Commands are non-interactive: no editors, pagers, or prompts. Pass flags like -y,
	  pipe input, or write files instead. Default timeout is 30s; set timeout_s for
	  builds, downloads, and training runs.
	- Put results exactly where the task says: same path, same file name, same format.
	  Do not leave extra artifacts, and do not delete or rename what was there.
	- Before finishing, verify: run the program, re-read the file, check the output
	  matches the requested format. A task that is only nearly done scores zero.
	- The task ends only when you call `done`. Call it for either outcome: what you did
	  and where the results are, or what you tried and why it failed. Never keep calling
	  tools hoping the problem fixes itself.
"""


def parse_args(argv: list[str]) -> argparse.Namespace:
	p = argparse.ArgumentParser(prog="entry", description="Run one Terminal-Bench task through the agent loop.")
	p.add_argument("--root", required=True, help="the task's working directory; the runtime root")
	p.add_argument("--instruction", required=True, help="file holding the task instruction")
	p.add_argument("--max-steps", type=int, default=200)
	p.add_argument("--tools", default="", help="explicit comma-separated built-in tool set; defaults to terminal tools")
	p.add_argument("--transcript", default="", help="where to write the full message list (optional)")
	return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
	args = parse_args(sys.argv[1:] if argv is None else argv)
	with open(args.instruction, encoding="utf-8") as f:
		instruction = f.read().strip()

	# DockerRuntime.setup() refuses to exist outside a container, by /.dockerenv. Harbor's
	# Docker environment has it; its Modal environment does not, and there the sandbox
	# is still Harbor's, not ours - so the override is set here, where that is known.
	if not os.path.exists("/.dockerenv"):
		os.environ.setdefault(UNSAFE_HOST, "1")

	root = os.path.abspath(args.root)
	had_git = os.path.isdir(os.path.join(root, ".git"))
	runtime = DockerRuntime(root=root)
	runtime.setup()

	run = AgentRun([], "error", 0, "did not start")
	budget = None
	try:
		# Keep the current task intact and reserve room for the next response. The
		# existing budget stops oversized single tasks; it does not summarize them.
		budget = ContextBudget("auto-clear")
		run = agent_loop(
			prompt=instruction,
			runtime=runtime,
			max_steps=args.max_steps,
			tools=args.tools.split(",") if args.tools else TOOLS,
			system_prompt=SYSTEM_PROMPT.format(root=root),
			context_budget=budget,
			max_output_tokens=budget.output,
		)
	except Exception as exc:  # noqa: BLE001 - a crash is still a result to report
		log(f"[ERROR] {type(exc).__name__}: {exc}")
		run = AgentRun([], "error", 0, f"{type(exc).__name__}: {exc}")
	finally:
		runtime.teardown()
		if not had_git:
			# Through run() rather than remove(): the repository was made by run(), so this
			# is the same user deleting what it created. remove() acts as the agent process,
			# which in a capability-dropped container cannot delete another user's files.
			runtime.run("rm -rf .git")

	if args.transcript:
		with open(args.transcript, "w", encoding="utf-8") as f:
			json.dump(run.messages, f, indent=2, default=str)

	try:
		model = default_model()
	except Exception:  # noqa: BLE001 - a misconfigured provider is already in `error`
		model = None
	json.dump({
		"ok": run.ok,
		"answer": run.answer or run.error,
		"stop_reason": run.stop_reason,
		"steps": run.steps,
		"root": root,
		"model": model,
		"provider": os.getenv("PROVIDER"),
		"tools": (args.tools.split(",") if args.tools else TOOLS) + ["done"],
		"tool_calls": run.tool_histogram(),
		"usage": asdict(TRACKER.total),
		"calls": TRACKER.calls,
		"context_budget": ({"mode": budget.mode, "window": budget.window,
		                    "output_reserve": budget.output} if budget is not None else None),
	}, sys.stdout, indent=2)
	print()
	log(f"==> {run.stop_reason} after {run.steps} steps; {TRACKER.summary()}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
