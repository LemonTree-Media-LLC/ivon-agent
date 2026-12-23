# AI_OWNED
"""Offline regression tests for repeated tool calls and bounded recovery."""
import importlib
import io
import json
import unittest
from contextlib import redirect_stderr
from copy import deepcopy
from unittest.mock import patch

from agent_loop import embed
from agent_loop.providers import ModelTurn, ToolCall
from agent_loop.runtime import DockerRuntime
from agent_loop.tools import Tool, ToolRegistry, ToolResult, done

loop = importlib.import_module('agent_loop.loop')


class DirectAnswerTests(unittest.TestCase):
    def test_budget_followup_uses_previous_steps_without_more_work(self):
        runtime = DockerRuntime()
        events = []
        edit = ToolCall("1", "dim", "{}")
        turns = [ModelTurn("Checking", [edit], None, "completed"),
                 ModelTurn(None, [ToolCall("2", "done", '{"answer":"Dimmed"}')], None, "completed"),
                 ModelTurn("Steps remaining.", None, None, "completed")]
        with patch.object(loop, "generate", side_effect=turns) as generate, redirect_stderr(io.StringIO()):
            first = loop.agent_loop("Can you dim it?", runtime, allow_text=True, max_steps=3,
                                    builtins=False, extra_tools=[Tool("dim", "", {}, lambda: "saved")])
            run = loop.agent_loop("What do you mean remaining budget is tight?", runtime,
                                  history=first.messages, allow_text=True, on_event=events.append)
        self.assertEqual(first.answer, "Dimmed")
        request = generate.call_args.kwargs
        self.assertEqual(request["tool_choice"], "auto")
        self.assertIn("2 of 3 model steps used", request["messages"][0]["content"])
        self.assertEqual(run.answer, "Steps remaining.")
        self.assertEqual([e["type"] for e in events], ["text", "result"])
        self.assertEqual(run.tool_histogram(), first.tool_histogram())

    def test_truncated_text_is_never_an_answer(self):
        with patch.object(loop, "generate", return_value=ModelTurn("partial", None, None, "incomplete")):
            run = loop.agent_loop("why?", None, builtins=False, allow_text=True, max_steps=1)
        self.assertFalse(run.ok)
        self.assertEqual(run.answer, "")


class ReadHistoryTests(unittest.TestCase):
    def test_repeat_then_changed_and_reverted_lines(self):
        saved = {}
        def save(text):
            saved["copy"] = text
            return "Saved to copy"

        reads = loop.ReadHistory(save)
        for name in ("fs_read", "exec_command"):
            outputs = []
            for text in ("a", "a", "b", "a"):
                result = ToolResult(True, text * 4000)
                reads.shorten(name, "same range", result)
                outputs.append(result.output)
            self.assertIn("Unchanged output", outputs[1])
            self.assertEqual(saved["copy"], outputs[0])
            self.assertEqual(outputs[2:], ["b" * 4000, "a" * 4000])

    def test_repeat_leaves_tools_available_and_refreshes_changed_lines(self):
        contents = iter(["before" * 500, "before" * 500, "after" * 500])
        read = Tool("fs_read", "", {}, lambda: next(contents))
        turns = [ModelTurn(None, [ToolCall(str(i), "fs_read", "{}")], None, "completed") for i in range(3)]
        turns.append(ModelTurn(None, [ToolCall("end", "done", '{"answer":"ok"}')], None, "completed"))
        with patch.object(loop, "generate", side_effect=turns) as generate, redirect_stderr(io.StringIO()):
            run = loop.agent_loop("check", DockerRuntime(), builtins=False, extra_tools=[read],
                                  save_tool_result=lambda text: "Saved to file")
        outputs = [m["output"] for m in run.messages if "output" in m]
        self.assertIn("Unchanged output", outputs[1])
        self.assertEqual(outputs[2], "after" * 500)
        self.assertIn("fs_read", [t["name"] for t in generate.call_args_list[2].kwargs["tools"]])

    def test_rolling_limit_archives_older_outputs(self):
        reads = loop.ReadHistory(lambda text: "Saved to copy")
        items = [{"output": "x" * 20000} for _ in range(6)]
        for item in items:
            reads.remember(item)
        self.assertIn("Saved to copy", items[0]["output"])
        self.assertEqual(len(items[-1]["output"]), 20000)


class RepeatedCallTests(unittest.TestCase):
    def run_calls(self, turns, outputs=None, max_steps=20):
        requests, executed = [], []

        def execute(query, limit=15):
            executed.append(query)
            return ToolResult(ok=True, output=next(outputs) if outputs else 'same result')

        registry = ToolRegistry([
            Tool('web_search', 'search', {}, execute),
            Tool('done', 'finish', {}, done),
        ])
        turns = iter(turns)

        def generate(**kwargs):
            requests.append({name: deepcopy(kwargs[name]) for name in ('messages', 'tools')})
            calls = next(turns)
            return ModelTurn(None, [ToolCall(f'{len(requests)}-{i}', name, args)
                                    for i, (name, args) in enumerate(calls)], None, 'completed')

        with patch.object(loop, 'generate', side_effect=generate), \
             patch.object(loop, 'build_registry', return_value=registry), redirect_stderr(io.StringIO()):
            run = loop.agent_loop('find benchmarks', DockerRuntime(), verbose=False, max_steps=max_steps)
        # Even a provider ignoring the restricted schema must keep calls paired.
        calls = [m['call_id'] for m in run.messages if m.get('type') == 'function_call']
        results = [m['call_id'] for m in run.messages if m.get('type') == 'function_call_output']
        self.assertEqual(calls, results)
        return run, requests, executed

    def search(self, query='LOM'):
        return [('web_search', json.dumps({'query': query, 'limit': 15}))]

    def finish(self):
        return [('done', '{"answer":"Here are the benchmarks I found."}')]

    def test_identical_search_recovers_with_answer_and_normalizes_json(self):
        turns = [self.search(), [('web_search', '{"limit":15,"query":"LOM"}')],
                 self.search(), self.search(), self.finish()]
        run, requests, executed = self.run_calls(turns)
        self.assertTrue(run.ok)
        self.assertEqual(run.steps, 5)
        self.assertEqual(len(executed), 4)
        self.assertEqual([t['name'] for t in requests[-1]['tools']], ['done'])
        self.assertIn('identical results', requests[-1]['messages'][-1]['content'])
        self.assertIn('benchmarks', run.answer)

    def test_alternating_calls_are_also_detected(self):
        run, requests, executed = self.run_calls(
            [self.search(q) for q in ['A', 'B', 'A', 'B', 'A']] + [self.finish()])
        self.assertTrue(run.ok)
        self.assertEqual(len(executed), 5)
        self.assertEqual([t['name'] for t in requests[-1]['tools']], ['done'])

    def test_changed_results_allow_polling_to_continue(self):
        run, requests, _ = self.run_calls([self.search()] * 7 + [self.finish()],
                                         outputs=iter(str(i) for i in range(7)))
        self.assertTrue(run.ok)
        self.assertTrue(all(len(r['tools']) == 2 for r in requests))

    def test_new_work_resets_repeat_counter(self):
        run, requests, _ = self.run_calls(
            [self.search()] * 3 + [self.search('new')] + [self.search()] * 2 + [self.finish()])
        self.assertTrue(run.ok)
        self.assertTrue(all(len(r['tools']) == 2 for r in requests))

    def test_ignored_recovery_is_bounded_and_does_not_execute_searches(self):
        run, requests, executed = self.run_calls([self.search()] * 6)
        self.assertEqual(run.stop_reason, 'stalled')
        self.assertEqual(run.steps, 6)
        self.assertEqual(len(requests), 6)
        self.assertEqual(len(executed), 4)
        self.assertIn('Repeated tool calls', run.error)

    def test_malformed_done_can_be_repaired_during_recovery(self):
        run, _, executed = self.run_calls(
            [self.search()] * 4 + [[('done', '{"answer":')], self.finish()])
        self.assertTrue(run.ok)
        self.assertEqual(run.steps, 6)
        self.assertEqual(len(executed), 4)

    def test_recovery_exhaustion_at_step_limit_is_still_stalled(self):
        run, _, _ = self.run_calls([self.search()] * 6, max_steps=6)
        self.assertEqual(run.stop_reason, 'stalled')

    def test_recovery_cannot_exceed_overall_step_limit(self):
        run, requests, _ = self.run_calls([self.search()] * 4, max_steps=4)
        self.assertEqual(run.stop_reason, 'max_steps')
        self.assertEqual(len(requests), 4)

    def test_empty_recovery_turns_are_bounded(self):
        run, requests, _ = self.run_calls([self.search()] * 4 + [[], []])
        self.assertEqual(run.stop_reason, 'stalled')
        self.assertEqual(len(requests), 6)

    def test_multiple_calls_in_one_turn_do_not_exhaust_turn_threshold(self):
        run, requests, _ = self.run_calls([self.search() * 5, self.finish()])
        self.assertTrue(run.ok)
        self.assertEqual(len(requests[-1]['tools']), 2)


class SteeringTests(unittest.TestCase):
    def test_corrections_during_compaction_reach_the_same_step_once(self):
        control = loop.TurnControl()
        history = [{"role": "system", "content": "rules"}, {"role": "user", "content": "x" * 15000}]
        budget = loop.ContextBudget(window=4096, output=256)
        requests = []

        def generate(messages, tools, **kwargs):
            if not tools:
                if not control.pending:
                    for text in ("night", "glow"):
                        control.send(control.task_id, "steer", text)
                return ModelTurn("old work", [], None, "completed")
            requests.append(messages)
            return ModelTurn(None, [ToolCall("d", "done", '{"answer":"ok"}')], None, "completed")

        with patch.object(loop, "generate", side_effect=generate):
            run = loop.agent_loop("scene", None, history=history, builtins=False, control=control,
                                  context_budget=budget, max_steps=1, verbose=False)
        self.assertTrue(run.ok, run.error)
        self.assertGreater(budget.summary_calls, 0)
        self.assertEqual([m["content"] for m in requests[0] if m.get("role") == "user"],
                         ["scene", "night", "glow"])

    def test_new_input_supersedes_completion_and_stays_with_its_task(self):
        control = embed.TurnControl()
        events = []

        def generate(**kwargs):
            if events[-1]["type"] != "steer":
                control.send(events[0]["session"], "steer", "night")
                control.send(control.task_id, "queue", "docs")
                return ModelTurn(None, [ToolCall("d", "done", '{"answer":"day"}')], None, "completed")
            return ModelTurn(None, [ToolCall("d", "done", '{"answer":"night"}')], None, "completed")

        with patch.object(loop, "generate", side_effect=generate):
            result = embed.run_headless("scene", control=control, on_event=events.append, max_steps=2)
        self.assertEqual((result["steps"], result["answer"]), (2, "night"))
        self.assertEqual(control.queued, ["docs"])
        self.assertEqual([e["messages"] for e in events if e["type"] == "steer"], [["night"]])
        with self.assertRaises(ValueError):
            control.send(control.task_id, "steer", "too late")

    def test_interrupt_preserves_completed_work_and_skips_remaining_calls(self):
        control = loop.TurnControl()
        writes = []

        def edit():
            writes.append(1)
            control.send(control.task_id, "interrupt")
            return "saved"

        calls = [ToolCall(str(i), "edit", "{}") for i in range(2)]
        with patch.object(loop, "generate", return_value=ModelTurn(None, calls, None, "completed")):
            run = loop.agent_loop("scene", None, control=control, builtins=False, verbose=False,
                                  extra_tools=[Tool("edit", "edit", {}, edit)])
        self.assertEqual((run.stop_reason, writes), ("interrupted", [1]))
        self.assertEqual(run.messages[-2]["output"], "saved")
        self.assertIn("Skipped", run.messages[-1]["output"])


if __name__ == '__main__':
    unittest.main()
