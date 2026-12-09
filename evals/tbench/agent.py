# AI_OWNED
"""Host side of the Terminal-Bench adapter: our loop as a Harbor installed agent.

	PYTHONPATH=. harbor run -d terminal-bench/terminal-bench@2.0 \\
	    --agent evals.tbench.agent:AgentLoop --model fireworks/glm-5.3-flash -n 4

Harbor builds each task's own container; this class is what Harbor calls to put the
agent in it (`install`), run it (`run`), and read back what it did
(`populate_context_post_run`). Nothing here runs a model or touches the task: the
process that does both is evals/tbench/entry.py, inside the container.

Two things it takes from the rest of the repo, both read-only:

- `agent_loop/` and `requirements.txt` are uploaded as they stand in this checkout, so
  the agent under test is the code in the working tree.
- `.env` at the repo root supplies API keys the way run.sh does: the shell wins over the
  file, and Harbor's `--ae KEY=VALUE` wins over both.

Sandboxing is Harbor's job here. There is no `sandbox` user in a task image, so the
loop's second boundary (model-written commands dropped to another uid) is absent and
everything runs as the container's default user. Grading happens outside the container
regardless, so the score stays honest without it.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import tempfile
from pathlib import Path

from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from .common import (
	DEFAULT_MAX_STEPS,
	INSTRUCTION_FILE,
	PYTHON_VERSION,
	REMOTE_DIR,
	REMOTE_ENTRY,
	REMOTE_PYTHON,
	RESULT_FILE,
	TRACE_FILE,
	TRANSCRIPT_FILE,
	agent_env,
	context_from_result,
	host_sources,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def _checkout_version() -> str:
	"""The commit under test, so a Harbor result names the code that produced it."""
	try:
		sha = subprocess.run(
			["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
			capture_output=True, text=True, check=True, timeout=10,
		).stdout.strip()
		dirty = subprocess.run(
			["git", "-C", str(REPO), "status", "--porcelain", "--", "agent_loop"],
			capture_output=True, text=True, check=True, timeout=10,
		).stdout.strip()
		return sha + ("-dirty" if dirty else "")
	except Exception:  # noqa: BLE001 - not a git checkout, or no git: still runnable
		return "unknown"


class AgentLoop(BaseInstalledAgent):
	"""agent_loop, installed into a Harbor task container and run once per task.

	Agent kwargs (`--ak key=value`):
	  max_steps   turns before the loop gives up (default DEFAULT_MAX_STEPS)
	"""

	def __init__(self, logs_dir: Path, *args, max_steps: int | str = DEFAULT_MAX_STEPS,
	             version: str | None = None, tools: str = "", **kwargs):
		super().__init__(logs_dir, *args, version=version or _checkout_version(), **kwargs)
		self.max_steps = int(max_steps)
		self.tools = tools

	@staticmethod
	def name() -> str:
		return "agent-loop"

	# -- install ------------------------------------------------------------

	async def install(self, environment: BaseEnvironment) -> None:
		# git: DockerRuntime.setup() initialises the root with it. curl: to fetch uv.
		await self.ensure_system_dependencies(environment, ("bash", "curl", "git"))
		await self.exec_as_root(environment, f"mkdir -p {REMOTE_DIR}")
		await environment.upload_dir(REPO / "agent_loop", f"{REMOTE_DIR}/agent_loop")
		await environment.upload_file(REPO / "requirements.txt", f"{REMOTE_DIR}/requirements.txt")
		await environment.upload_file(HERE / "entry.py", REMOTE_ENTRY)
		# A venv with its own interpreter: the task image's Python, if it has one, stays
		# exactly what the task left it, and the loop gets the version it was written for.
		await self.exec_as_root(
			environment,
			command=(
				"set -euo pipefail; "
				'export PATH="$HOME/.local/bin:$PATH"; '
				"if ! command -v uv >/dev/null 2>&1; then curl -LsSf https://astral.sh/uv/install.sh | sh; fi; "
				f"uv venv -q --python {PYTHON_VERSION} {REMOTE_DIR}/venv && "
				f"uv pip install -q --python {REMOTE_PYTHON} -r {REMOTE_DIR}/requirements.txt && "
				f"chmod -R a+rX {REMOTE_DIR} && "
				f"printf '%s\\n' {shlex.quote(self._version or 'unknown')} > {REMOTE_DIR}/VERSION && "
				f"{REMOTE_PYTHON} -c 'import agent_loop.loop' "
			),
			env={"PYTHONPATH": REMOTE_DIR},
		)

	def get_version_command(self) -> str | None:
		return f"cat {REMOTE_DIR}/VERSION"

	# -- run ----------------------------------------------------------------

	@with_prompt_template
	async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
		logs = self.environment_logs_dir
		with tempfile.TemporaryDirectory(prefix="agent-loop-") as tmp:
			local = Path(tmp) / INSTRUCTION_FILE
			local.write_text(instruction, encoding="utf-8")
			await environment.upload_file(local, f"{logs}/{INSTRUCTION_FILE}")

		env = agent_env(self.model_name, host_sources(self.extra_env, str(REPO / ".env")))
		# No cwd is passed: Harbor's exec starts in the image's WORKDIR, which is where the
		# task lives, and "$PWD" carries that into the loop as its root.
		await self.exec_as_agent(
			environment,
			command=(
				f'{REMOTE_PYTHON} {REMOTE_ENTRY} --root "$PWD" '
				f"--instruction {logs}/{INSTRUCTION_FILE} --max-steps {self.max_steps} "
				+ (f"--tools {shlex.quote(self.tools)} " if self.tools else "") +
				f"--transcript {logs}/{TRANSCRIPT_FILE} "
				f"> {logs}/{RESULT_FILE} 2> {logs}/{TRACE_FILE}"
			),
			env=env,
		)

	def populate_context_post_run(self, context: AgentContext) -> None:
		path = self.logs_dir / RESULT_FILE
		if not path.exists():
			self.logger.debug(f"{path} does not exist; the entry script did not get to write it")
			return
		try:
			result = json.loads(path.read_text(encoding="utf-8"))
		except (OSError, ValueError) as exc:
			self.logger.debug(f"could not read {path}: {exc}")
			return
		for key, value in context_from_result(result).items():
			setattr(context, key, value)
