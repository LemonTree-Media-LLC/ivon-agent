# AI_OWNED
"""Offline checks for the recall grader and the main-loop history boundary."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_loop.context import ContextBudget
from agent_loop.loop import agent_loop
from agent_loop.providers import ModelTurn, ToolCall, Usage
from evals.compaction_recall import (
    PREVIEW_CHARS, QUESTION, SYSTEM_PROMPT, ForcedHandoff, SavedResult, current_preview, fixture, make_history, score,
)


class CompactionRecallTests(unittest.TestCase):
    def test_failed_compaction_preserves_nested_history(self):
        class BrokenBudget(ContextBudget):
            def prepare(self, messages, *args):
                messages[1]["content"][0]["text"] = "overwritten"
                raise ValueError("summary unavailable")

        history = [{"role": "system", "content": "system"},
                   {"role": "user", "content": [{"type": "input_text", "text": "original"}]}]
        run = agent_loop("continue", None, history=history, context_budget=BrokenBudget(window=4096),
                         builtins=False, verbose=False)
        self.assertEqual(run.stop_reason, "error")
        self.assertEqual(run.messages[1]["content"][0]["text"], "original")

    def test_omitted_evidence_can_only_be_retrieved_with_a_valid_reference(self):
        case, raw = fixture(17)
        with TemporaryDirectory() as directory:
            saved = SavedResult(Path(directory))
            preview = saved.preview(raw)
            self.assertEqual(len(preview), PREVIEW_CHARS)
            self.assertNotIn(case.audit, preview)
            self.assertNotIn(case.audit, current_preview(raw))
            self.assertEqual(saved.preview("short"), "short")
            ref = preview.split("ref=")[1].split(".")[0]
            self.assertIn(case.audit, saved.search(ref, "audit_code"))
            self.assertNotIn(case.audit, saved.search("0" * 16, "audit_code"))

    def test_grader_rejects_wrong_field_and_truth_in_prose(self):
        case, _ = fixture(29)
        self.assertTrue(all(score(json.dumps(vars(case)), case).values()))
        self.assertFalse(any(score(str(vars(case)), case).values()))
        partial = score(json.dumps({"receipt": case.receipt, "queue": case.receipt}), case)
        self.assertEqual(partial, {"receipt": True, "queue": False, "audit": False, "gate": False})

    def test_real_loop_keeps_transcript_and_reuses_summary_after_a_tool_call(self):
        case, raw = fixture(43)
        with TemporaryDirectory() as directory:
            saved = SavedResult(Path(directory))
            history, budget = make_history(case, raw, saved, "handoff")
            summaries = []
            requests = []

            def summarize(items):
                summaries.append(json.dumps(items))
                return f"notes-{len(summaries)}"

            def model_generate(messages, *args, **kwargs):
                requests.append(list(messages))
                call = (ToolCall("lookup", "search_result", '{"ref":"bad","query":"unused"}')
                        if len(requests) == 1 else ToolCall("answer", "done", '{"answer":"ok"}'))
                return ModelTurn(None, [call], Usage(input_tokens=200), "tool_calls")

            self.assertIsInstance(budget, ForcedHandoff)
            budget.summarize_items = summarize
            with patch("agent_loop.loop.make_provider") as provider:
                provider.return_value.generate.side_effect = model_generate
                run = agent_loop(QUESTION, None, history=history, system_prompt=SYSTEM_PROMPT, context_budget=budget,
                                 builtins=False, extra_tools=[saved.tool()], max_steps=2, verbose=False)

        self.assertTrue(run.ok)
        self.assertFalse(run.history_cleared)
        self.assertEqual(run.messages[1:len(history)], history[1:])
        self.assertEqual(len(summaries), 2)
        self.assertIn("notes-1", summaries[1])
        self.assertNotIn(QUESTION, "".join(summaries))
        self.assertTrue(all("notes-2" in str(items) and case.receipt not in str(items) for items in requests))
        self.assertEqual([item.get("call_id") for item in requests[1][-2:]], ["lookup", "lookup"])
        self.assertEqual(budget.anchor[1], 200)
