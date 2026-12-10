# AI_OWNED
"""Paired live-model recall trials. Run inside the test image with -m evals.compaction_recall."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import random
from time import monotonic

from agent_loop.context import ContextBudget
from agent_loop.embed import SYSTEM_PROMPT, SavedResults
from agent_loop.loop import agent_loop
from agent_loop.providers import TRACKER, InputItem, default_model
from agent_loop.tools import Tool, ToolCall, ToolRegistry


MODES = ("full", "current", "auto-clear", "preview", "handoff")
QUESTION = (
    "Resume the audit. Return one JSON object in the done answer with these fields: "
    "receipt (the completed release receipt), queue (the user's latest chosen queue), "
    "audit (the audit_code in the diagnostic log), and gate (the last gate token). "
    "Use exact values. If evidence is unavailable use UNKNOWN. Do not repeat the release."
)


@dataclass
class Case:
    receipt: str
    queue: str
    audit: str
    gate: str


def fixture(seed: int) -> tuple[Case, str]:
    rng = random.Random(seed)
    case = Case(*(f"{rng.getrandbits(48):012x}" for _ in range(4)))
    lines = [f"worker {i:04} checked partition {i % 13:02} successfully" for i in range(880)]
    lines[rng.randrange(540, 800)] = f"verified audit_code={case.audit}"
    return case, "\n".join(lines)


def exchange(call_id: str, tool: str, result: str) -> list[InputItem]:
    return [{"type": "function_call", "call_id": call_id, "name": tool, "arguments": "{}"},
            {"type": "function_call_output", "call_id": call_id, "output": result}]


def current_preview(raw: str, save=None) -> str:
    registry = ToolRegistry(save_result=save)
    registry.register(Tool("diagnostic_log", "Read log", {"type": "object"}, lambda: raw))
    return registry.execute(ToolCall("log", "diagnostic_log", "{}")).to_model_output()


def make_history(case: Case, raw: str, saved: SavedResults, mode: str):
    # Replay identical historical events in every arm. The future question is withheld from the summarizer.
    if mode == "full":
        output = raw
    elif mode in ("preview", "handoff"):
        output = current_preview(raw, saved.save)
    else:
        output = current_preview(raw)
    system = {"role": "system", "content": SYSTEM_PROMPT}
    first = [{"role": "user", "content": "Track the staged release and keep its audit trail. Use the blue queue."},
             *exchange("ship", "release", f"Release completed. Receipt={case.receipt}."),
             *exchange("log", "diagnostic_log", output)]
    middle = [{"role": "user", "content": f"Correction: use queue {case.queue} for this release."},
              *exchange("status", "check_status", "Rollout is staged; the audit is still pending.")]
    recent = exchange("gate", "check_gate", f"Gate finished: {case.gate}")
    status = exchange("progress", "list_workers", "Workers reporting healthy.\n" * 420)
    history = [system, *first, *status, *middle, *recent]
    budget = ContextBudget("keep")
    if mode == "handoff":
        budget = ContextBudget(window=4400, output=512)
    elif mode == "auto-clear":
        budget = ContextBudget("auto-clear", window=4096, output=512)
    return history, budget


def score(answer: str, case: Case) -> dict[str, bool]:
    start = answer.find("{")
    try:
        values, _ = json.JSONDecoder().raw_decode(answer[start:]) if start >= 0 else ({}, 0)
    except ValueError:
        values = {}
    return {key: isinstance(values, dict) and values.get(key) == expected
            for key, expected in asdict(case).items()}


def trial(seed: int, mode: str) -> dict:
    started = monotonic()
    case, raw = fixture(seed)
    before_calls, before_usage = TRACKER.calls, TRACKER.total
    saved = SavedResults({})
    searches = []
    history, budget = make_history(case, raw, saved, mode)
    run = agent_loop(QUESTION, None, history=history, system_prompt=SYSTEM_PROMPT, builtins=False,
                     extra_tools=[saved.tool()], thinking=False, max_output_tokens=512,
                     context_budget=budget, max_steps=5, verbose=False, on_event=lambda e: searches.append(e)
                     if e["type"] == "tool_result" and e["name"] == saved.name else None)
    if mode == "auto-clear" and not run.history_cleared:
        raise ValueError("Fixture did not exercise auto-clear")
    if mode == "handoff" and not budget.summary_calls:
        raise ValueError("Fixture did not trigger production compaction")
    checks = score(run.answer, case)
    return {"seed": seed, "mode": mode, "checks": checks, "all_correct": run.ok and all(checks.values()),
            "answer": run.answer, "stop_reason": run.stop_reason, "error": run.error,
            "summary_calls": budget.summary_calls,
            "calls": TRACKER.calls - before_calls,
            "input_tokens": TRACKER.total.input_tokens - before_usage.input_tokens,
            "output_tokens": TRACKER.total.output_tokens - before_usage.output_tokens,
            "successful_result_searches": sum(case.audit in e["content"] for e in searches), "seconds": round(monotonic() - started, 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = parser.parse_args()
    for seed in args.seeds:
        modes = list(args.modes)
        random.Random(seed).shuffle(modes)
        for mode in modes:
            row = trial(seed, mode)
            print(json.dumps({"model": default_model(), **row}), flush=True)


if __name__ == "__main__":
    main()
