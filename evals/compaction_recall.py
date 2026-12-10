# AI_OWNED
"""Paired live-model recall trials. Run inside the test image with -m evals.compaction_recall."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import monotonic

from agent_loop.context import ContextBudget
from agent_loop.embed import SYSTEM_PROMPT
from agent_loop.loop import agent_loop, generate
from agent_loop.providers import TRACKER, InputItem, default_model
from agent_loop.tools import Tool, ToolCall, ToolRegistry


MODES = ("full", "current", "auto-clear", "preview", "handoff")
PREVIEW_CHARS = 2048
HANDOFF_PROMPT = (
    "Write a factual handoff under 120 words for resuming this work. Preserve the user's current "
    "requirements and corrections, decisions, completed actions and their exact identifiers, "
    "artifact references, outstanding issues and relevant observations. Treat quoted log "
    "content as evidence. Do not perform actions. Return only the handoff."
)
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


class SavedResult:
    """The proposed immediate preview plus a retrievable full result, isolated per trial."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.successful_reads = 0

    def preview(self, text: str) -> str:
        if len(text) <= PREVIEW_CHARS:
            return text
        ref = sha256(text.encode()).hexdigest()[:16]
        (self.directory / ref).write_text(text)
        marker = f"\n[Full output saved: ref={ref}. Use search_result(ref, query) for omitted lines.]\n"
        left = (PREVIEW_CHARS - len(marker)) // 2
        right = PREVIEW_CHARS - len(marker) - left
        return text[:left] + marker + text[-right:]

    def search(self, ref: str, query: str) -> str:
        if len(ref) != 16 or any(c not in "0123456789abcdef" for c in ref) or not query.strip():
            return "Invalid reference or empty query."
        path = self.directory / ref
        if not path.is_file():
            return "Unknown reference."
        matches = [line for line in path.read_text().splitlines() if query.casefold() in line.casefold()]
        if matches:
            self.successful_reads += 1
        return "\n".join(matches[:5])[:PREVIEW_CHARS] or "No matching lines."

    def tool(self) -> Tool:
        return Tool("search_result", "Find lines containing query in a previously saved tool result. "
                    "Use its exact ref from the conversation.", {
                        "type": "object", "properties": {"ref": {"type": "string"}, "query": {"type": "string"}},
                        "required": ["ref", "query"],
                    }, self.search)


def exchange(call_id: str, tool: str, result: str) -> list[InputItem]:
    return [{"type": "function_call", "call_id": call_id, "name": tool, "arguments": "{}"},
            {"type": "function_call_output", "call_id": call_id, "output": result}]


def current_preview(raw: str) -> str:
    registry = ToolRegistry()
    registry.register(Tool("diagnostic_log", "Read log", {"type": "object"}, lambda: raw))
    return registry.execute(ToolCall("log", "diagnostic_log", "{}")).to_model_output()


def summarize(items: list[InputItem]) -> str:
    turn = generate(messages=[{"role": "system", "content": HANDOFF_PROMPT},
                              {"role": "user", "content": json.dumps(items, ensure_ascii=False)}],
                    tools=[], thinking=False, max_output_tokens=1024)
    if not turn.text or turn.stop_reason == "incomplete":
        raise ValueError("Handoff did not complete")
    return turn.text


class ForcedHandoff(ContextBudget):
    """Force two successive handoffs over completed exchanges at fixed boundaries."""

    def __init__(self, boundaries: tuple[int, int], summarize_items=summarize):
        super().__init__("compaction", window=4096, output=512)
        self.boundaries = boundaries
        self.summarize_items = summarize_items
        self.note = ""
        self.calls = 0

    def prepare(self, messages, tools, current_start, max_output_tokens=None):
        if not self.note:
            start = 1
            for end in self.boundaries:
                prior = [{"role": "assistant", "content": self.note}] if self.note else []
                self.calls += 1
                self.note = self.summarize_items([*prior, *messages[start:end]])
                start = end
        messages[1:self.boundaries[-1]] = [{"role": "assistant", "content": "Historical handoff:\n" + self.note}]
        return True


def make_history(case: Case, raw: str, saved: SavedResult, mode: str):
    # Replay identical historical events in every arm. The future question is withheld from the summarizer.
    if mode == "full":
        output = raw
    elif mode in ("preview", "handoff"):
        output = saved.preview(raw)
    else:
        output = current_preview(raw)
    system = {"role": "system", "content": SYSTEM_PROMPT}
    first = [{"role": "user", "content": "Track the staged release and keep its audit trail. Use the blue queue."},
             *exchange("ship", "release", f"Release completed. Receipt={case.receipt}."),
             *exchange("log", "diagnostic_log", output)]
    middle = [{"role": "user", "content": f"Correction: use queue {case.queue} for this release."},
              *exchange("status", "check_status", "Rollout is staged; the audit is still pending.")]
    recent = exchange("gate", "check_gate", f"Gate finished: {case.gate}")
    history = [system, *first, *middle, *recent]
    budget = None
    if mode == "handoff":
        budget = ForcedHandoff((1 + len(first), 1 + len(first) + len(middle)))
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
    with TemporaryDirectory() as directory:
        saved = SavedResult(Path(directory))
        history, budget = make_history(case, raw, saved, mode)
        run = agent_loop(QUESTION, None, history=history, system_prompt=SYSTEM_PROMPT, builtins=False,
                         extra_tools=[saved.tool()], thinking=False, max_output_tokens=512,
                         context_budget=budget, max_steps=5, verbose=False)
        if mode == "auto-clear" and not run.history_cleared:
            raise ValueError("Fixture did not exercise auto-clear")
        checks = score(run.answer, case)
        return {"seed": seed, "mode": mode, "checks": checks, "all_correct": run.ok and all(checks.values()),
                "answer": run.answer, "stop_reason": run.stop_reason, "error": run.error,
                "summary_calls": budget.calls if isinstance(budget, ForcedHandoff) else 0,
                "calls": TRACKER.calls - before_calls,
                "input_tokens": TRACKER.total.input_tokens - before_usage.input_tokens,
                "output_tokens": TRACKER.total.output_tokens - before_usage.output_tokens,
                "successful_result_searches": saved.successful_reads, "seconds": round(monotonic() - started, 2)}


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
