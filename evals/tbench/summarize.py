# AI_OWNED
"""Score a Harbor job the way ./evals.sh reports a run, and put jobs side by side.

	python3 -m evals.tbench.summarize jobs/tb2-qwen3.5-9b jobs/tb2-glm-5.3-flash
	python3 -m evals.tbench.summarize jobs/tb2-qwen3.5-9b --json > evals/results/tb2-qwen.json

Harbor's own result.json gives one mean per job. This adds what the loop's evals report
and a benchmark comparison needs: pass rate with a 95% interval, the split by the
dataset's `difficulty` and `category` (read from each task's task.toml in Harbor's
cache), where the lost points went (`stop_reason`), and what the run cost. Stdlib only,
so it runs on the host where the jobs are.
"""

import argparse
import collections
import json
import math
import os
import sys
import tomllib
from pathlib import Path

HARBOR_CACHE = Path(os.environ.get("HARBOR_CACHE_DIR", Path.home() / ".cache" / "harbor")) / "tasks" / "packages"


def wilson(passed: int, n: int, z: float = 1.96) -> tuple[float, float]:
	"""95% interval for a pass rate. The point estimate on 89 tasks moves ±10 points
	between runs (docs/EVALS.md), so a number without its interval misleads."""
	if n == 0:
		return 0.0, 0.0
	p = passed / n
	denom = 1 + z * z / n
	centre = (p + z * z / (2 * n)) / denom
	half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
	return max(0.0, centre - half), min(1.0, centre + half)


def task_meta(task_id: dict) -> dict:
	"""difficulty/category/timeout from the cached task.toml, or {} if not cached."""
	sha = (task_id.get("ref") or "").removeprefix("sha256:")
	path = HARBOR_CACHE / task_id.get("org", "") / task_id.get("name", "") / sha / "task.toml"
	try:
		with open(path, "rb") as f:
			t = tomllib.load(f)
	except (OSError, ValueError):
		return {}
	meta = t.get("metadata") or {}
	return {
		"difficulty": meta.get("difficulty", "?"),
		"category": meta.get("category", "?"),
		"agent_timeout_s": (t.get("agent") or {}).get("timeout_sec"),
	}


def load_job(job_dir: Path) -> dict:
	trials = []
	for result in sorted(job_dir.glob("*/result.json")):
		try:
			r = json.loads(result.read_text())
		except (OSError, ValueError):
			continue
		reward_file = result.parent / "verifier" / "reward.txt"
		reward = None
		if reward_file.exists():
			try:
				reward = float(reward_file.read_text().strip() or 0)
			except ValueError:
				reward = 0.0
		agent = r.get("agent_result") or {}
		meta = agent.get("metadata") or {}
		exc = r.get("exception_info") or {}
		trials.append({
			"task": (r.get("task_id") or {}).get("name") or r.get("task_name"),
			"passed": bool(reward and reward >= 1.0),
			"reward": reward,
			"graded": reward is not None,
			"stop_reason": meta.get("stop_reason") or ("exception" if exc else "no-result"),
			"steps": meta.get("steps"),
			"input_tokens": agent.get("n_input_tokens") or 0,
			"cache_tokens": agent.get("n_cache_tokens") or 0,
			"output_tokens": agent.get("n_output_tokens") or 0,
			"cost_usd": agent.get("cost_usd") or 0.0,
			"exception": exc.get("exception_type") if exc else None,
			**task_meta(r.get("task_id") or {}),
		})
	config = {}
	try:
		config = json.loads((job_dir / "config.json").read_text())
	except (OSError, ValueError):
		pass
	agents = config.get("agents") or []
	model = agents[0].get("model_name") if agents else None
	version = None
	for result in job_dir.glob("*/result.json"):
		try:
			version = (json.loads(result.read_text()).get("agent_info") or {}).get("version")
			break
		except (OSError, ValueError):
			continue
	return {"job": job_dir.name, "model": model, "agent_version": version, "trials": trials}


def summarize(job: dict) -> dict:
	trials = job["trials"]
	n = len(trials)
	passed = sum(t["passed"] for t in trials)
	lo, hi = wilson(passed, n)

	def split(key: str) -> dict:
		groups = collections.defaultdict(lambda: [0, 0])
		for t in trials:
			g = groups[t.get(key, "?")]
			g[0] += t["passed"]
			g[1] += 1
		return {k: {"passed": v[0], "n": v[1], "rate": round(v[0] / v[1], 3)}
		        for k, v in sorted(groups.items(), key=lambda kv: (-kv[1][1], kv[0]))}

	return {
		"job": job["job"],
		"model": job["model"],
		"agent_version": job["agent_version"],
		"n": n,
		"passed": passed,
		"pass@1": round(passed / n, 4) if n else 0.0,
		"ci95": [round(lo, 3), round(hi, 3)],
		"ungraded": sum(not t["graded"] for t in trials),
		"by_difficulty": split("difficulty"),
		"by_category": split("category"),
		"stop_reasons": dict(collections.Counter(t["stop_reason"] for t in trials).most_common()),
		"exceptions": dict(collections.Counter(t["exception"] for t in trials if t["exception"]).most_common()),
		"steps_mean": round(sum(t["steps"] or 0 for t in trials) / n, 1) if n else 0,
		"input_tokens": sum(t["input_tokens"] for t in trials),
		"cache_tokens": sum(t["cache_tokens"] for t in trials),
		"output_tokens": sum(t["output_tokens"] for t in trials),
		"cost_usd": round(sum(t["cost_usd"] for t in trials), 4),
		"passed_tasks": sorted(t["task"] for t in trials if t["passed"]),
		"trials": trials,
	}


def pct(x: float) -> str:
	return f"{100 * x:.1f}%"


def render(summaries: list[dict]) -> str:
	"""Markdown, one column per job, so two models read as one table."""
	out = []
	head = "| | " + " | ".join(s["job"] for s in summaries) + " |"
	out += [head, "|---|" + "---|" * len(summaries)]

	def row(label: str, cells: list[str]) -> None:
		out.append(f"| {label} | " + " | ".join(cells) + " |")

	row("model", [str(s["model"]) for s in summaries])
	row("agent", [str(s["agent_version"]) for s in summaries])
	row("tasks", [f"{s['n']}" + (f" ({s['ungraded']} ungraded)" if s["ungraded"] else "") for s in summaries])
	row("**pass@1**", [f"**{s['passed']}/{s['n']} = {pct(s['pass@1'])}**" for s in summaries])
	row("95% CI", [f"{pct(s['ci95'][0])} – {pct(s['ci95'][1])}" for s in summaries])
	for d in ("easy", "medium", "hard"):
		row(d, [f"{g['passed']}/{g['n']}" if (g := s["by_difficulty"].get(d)) else "-" for s in summaries])
	row("steps mean", [str(s["steps_mean"]) for s in summaries])
	row("stop reasons", ["; ".join(f"{k} {v}" for k, v in s["stop_reasons"].items()) for s in summaries])
	row("input tokens", [f"{s['input_tokens']:,} ({pct(s['cache_tokens'] / s['input_tokens']) if s['input_tokens'] else '-'} cached)" for s in summaries])
	row("output tokens", [f"{s['output_tokens']:,}" for s in summaries])
	row("cost", [f"${s['cost_usd']:.2f}" for s in summaries])

	cats = sorted({c for s in summaries for c in s["by_category"]},
	              key=lambda c: -max(s["by_category"].get(c, {}).get("n", 0) for s in summaries))
	if cats:
		out += ["", "| category | " + " | ".join(s["job"] for s in summaries) + " |", "|---|" + "---|" * len(summaries)]
		for c in cats:
			row(c, [f"{g['passed']}/{g['n']}" if (g := s["by_category"].get(c)) else "-" for s in summaries])

	if len(summaries) > 1:
		sets = [set(s["passed_tasks"]) for s in summaries]
		common = set.intersection(*sets)
		out += ["", f"passed by all: {len(common)}"]
		for s, mine in zip(summaries, sets):
			only = sorted(mine - set.union(*(o for o in sets if o is not mine)))
			out.append(f"only {s['job']}: {len(only)}" + (f" ({', '.join(only)})" if only else ""))
	else:
		out += ["", "passed: " + (", ".join(summaries[0]["passed_tasks"]) or "none")]
	return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(prog="summarize", description="Score Harbor jobs and compare them.")
	p.add_argument("jobs", nargs="+", help="Harbor job directories")
	p.add_argument("--json", action="store_true", help="emit the summaries as JSON instead of a table")
	args = p.parse_args(argv)
	summaries = [summarize(load_job(Path(j))) for j in args.jobs]
	if args.json:
		json.dump(summaries if len(summaries) > 1 else summaries[0], sys.stdout, indent=2)
		print()
	else:
		print(render(summaries))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
