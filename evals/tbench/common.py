# AI_OWNED
"""What the host side and the container side of the Terminal-Bench adapter agree on.

Nothing here imports harbor or agent_loop, so it can be tested in the test image (which
has no harbor) and imported by the Harbor process on the host (which has no openai).
"""

import os
from collections.abc import Mapping
from typing import Iterable

# Where the agent lands inside a task container. Harbor reserves /installed-agent for
# whichever agent it installs; we take one directory under it.
REMOTE_DIR = "/installed-agent/agent-loop"
REMOTE_PYTHON = f"{REMOTE_DIR}/venv/bin/python"
REMOTE_ENTRY = f"{REMOTE_DIR}/entry.py"

# The Python the venv is built with. Task images ship anything from 3.11 to nothing at
# all, and the loop is written against 3.12, so the agent brings its own.
PYTHON_VERSION = "3.12"

# The loop's own budget is 120 steps, sized for a chat turn. A Terminal-Bench task is
# read files, build, run, read the failure, fix, repeat - so it gets more.
DEFAULT_MAX_STEPS = 200

# Provider and search settings needed by the selected tool set. Only these reach
# the task container; unrelated host credentials never cross this boundary.
AGENT_ENV_KEYS = (
	"PROVIDER", "FALLBACK", "MODEL", "REASONING_EFFORT", "MAX_OUTPUT_TOKENS", "CONTEXT_WINDOW_TOKENS",
	"OPENAI_API_KEY", "OPENAI_MODEL", "ANTHROPIC_API_KEY",
	"FIREWORKS_API_KEY", "TOGETHER_API_KEY",
	"QWEN_BASE_URL", "QWEN_MODEL", "QWEN_API_KEY", "QWEN_THINKING", "QWEN_TEMPERATURE", "QWEN_SEED",
	"OPENAI_BASE_URL", "ANTHROPIC_BASE_URL",
	"WEB_SEARCH_PROVIDER", "PARALLEL_SEARCH_MODE", "BRAVE_SEARCH_API_KEY", "PARALLEL_SEARCH_API_KEY",
)

# Providers whose model is read from a variable of their own (see providers.default_model).
MODEL_ENV_BY_PROVIDER = {"openai": "OPENAI_MODEL", "qwen": "QWEN_MODEL"}

# Files the container side writes under Harbor's /logs/agent, synced to the host after
# the run. result.json is the one the score-keeping reads.
RESULT_FILE = "result.json"
TRACE_FILE = "trace.log"
TRANSCRIPT_FILE = "transcript.json"
INSTRUCTION_FILE = "instruction.md"


def read_dotenv(path: str) -> dict[str, str]:
	"""The subset of .env parsing docker --env-file does: KEY=VALUE lines, # comments,
	blank lines. Quotes are stripped so a quoted value reads the same both ways."""
	out: dict[str, str] = {}
	try:
		with open(path, encoding="utf-8") as f:
			lines = f.read().splitlines()
	except OSError:
		return out
	for line in lines:
		line = line.strip()
		if not line or line.startswith("#") or "=" not in line:
			continue
		key, _, value = line.partition("=")
		value = value.strip()
		if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
			value = value[1:-1]
		out[key.strip()] = value
	return out


def split_model(model_name: str | None) -> dict[str, str]:
	"""Harbor's `--model provider/name` as the loop's env: PROVIDER plus the variable that
	provider reads its model from. No slash means the name is taken as-is and the provider
	is left to the environment, as run.sh does."""
	if not model_name:
		return {}
	provider, sep, model = model_name.partition("/")
	if not sep:
		return {"MODEL": model_name}
	provider = provider.lower()
	return {"PROVIDER": provider, "MODEL": model, MODEL_ENV_BY_PROVIDER.get(provider, "MODEL"): model}


def agent_env(model_name: str | None, sources: Iterable[Mapping[str, str]]) -> dict[str, str]:
	"""The environment the entry script runs with. `sources` are consulted in order for
	each allowed key, so the caller decides precedence (extra_env, shell, .env - the same
	order run.sh gives them). `--model` beats all of them for the model itself."""
	env: dict[str, str] = {}
	sources = list(sources)
	for key in AGENT_ENV_KEYS:
		for src in sources:
			if src.get(key):
				env[key] = src[key]
				break
	env.update(split_model(model_name))
	env["PYTHONPATH"] = REMOTE_DIR
	env["PYTHONUNBUFFERED"] = "1"
	return env


def context_from_result(result: Mapping) -> dict:
	"""Flatten the entry script's result JSON into what Harbor's AgentContext holds:
	token counts, cost, and a metadata dict with the stop reason and the answer."""
	usage = result.get("usage") or {}
	return {
		"n_input_tokens": int(usage.get("input_tokens") or 0),
		"n_cache_tokens": int(usage.get("cached_input_tokens") or 0),
		"n_output_tokens": int(usage.get("output_tokens") or 0),
		"cost_usd": float(usage.get("cost_usd") or 0.0),
		"metadata": {
			"ok": bool(result.get("ok")),
			"stop_reason": result.get("stop_reason"),
			"steps": result.get("steps"),
			"calls": result.get("calls"),
			"model": result.get("model"),
			"provider": result.get("provider"),
			"fallback_calls": usage.get("fallback_calls", 0),
			"answer": (result.get("answer") or "")[:4000],
		},
	}


def host_sources(extra_env: Mapping[str, str], dotenv_path: str) -> list[Mapping[str, str]]:
	"""Precedence for the host side: Harbor's --ae, then the shell, then the repo's .env."""
	return [dict(extra_env), os.environ, read_dotenv(os.getenv("AGENT_ENV_FILE", dotenv_path))]
