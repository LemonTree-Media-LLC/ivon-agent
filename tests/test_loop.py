# AI_OWNED
"""Offline regression tests for repeated tool calls and bounded recovery."""
import importlib
import io
import json
import unittest
from contextlib import redirect_stderr
from copy import deepcopy
from unittest.mock import patch

from agent_loop.context import ContextBudget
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

    def test_a_result_that_a_summary_removed_is_shown_in_full_again(self):
        reads = loop.ReadHistory(lambda text: "Saved to copy")
        shown = []
        for position, summarized in ((2, 0), (4, 0), (6, 3), (8, 3)):  # the summary keeps the short second result
            result = ToolResult(True, "a" * 4000)
            reads.shorten("fs_read", "{}", result, position, summarized)
            shown.append(len(result.output) == 4000)
        self.assertEqual(shown, [True, False, True, False])

    def test_rolling_limit_archives_older_outputs(self):
        reads = loop.ReadHistory(lambda text: "Saved to copy")
        items = [{"output": "x" * 20000} for _ in range(6)]
        for item in items:
            reads.remember(item)
        self.assertIn("Saved to copy", items[0]["output"])
        self.assertEqual(len(items[-1]["output"]), 20000)

STOPPED_AFTER = 2 * loop.MAX_REPEATED_TURNS  # repeats: a warning first, then the tools go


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
                 *[self.search()] * 5, self.finish()]
        run, requests, executed = self.run_calls(turns)
        self.assertEqual((run.ok, run.stop_reason), (False, 'tools_withdrawn'))
        self.assertIn('may be unfinished', run.error)
        self.assertEqual(run.steps, 8)
        self.assertEqual(len(executed), 7)
        self.assertEqual([len(r['tools']) for r in requests], [2] * 7 + [1])
        self.assertEqual([t['name'] for t in requests[-1]['tools']], ['done'])
        self.assertIn('identical results', requests[-1]['messages'][-1]['content'])
        self.assertIn('benchmarks', run.answer)

    def test_a_warned_run_keeps_its_tools_and_can_finish(self):
        run, requests, executed = self.run_calls([self.search()] * 4 + [self.search('new'), self.finish()])
        self.assertEqual((run.ok, run.stop_reason, len(executed)), (True, 'done', 5))
        self.assertIn('Take a different step', requests[4]['messages'][-1]['content'])
        self.assertTrue(all(len(r['tools']) == 2 for r in requests))

    def test_alternating_calls_are_also_detected(self):
        run, requests, executed = self.run_calls(
            [self.search(q) for q in 'ABABABAB'] + [self.finish()])
        self.assertEqual(run.stop_reason, 'tools_withdrawn')
        self.assertEqual(len(executed), 8)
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
        run, requests, executed = self.run_calls([self.search()] * 9)
        self.assertEqual(run.stop_reason, 'stalled')
        self.assertEqual(run.steps, 9)
        self.assertEqual(len(requests), 9)
        self.assertEqual(len(executed), 7)
        self.assertIn('Repeated tool calls', run.error)

    def test_malformed_done_can_be_repaired_during_recovery(self):
        run, _, executed = self.run_calls(
            [self.search()] * 7 + [[('done', '{"answer":')], self.finish()])
        self.assertEqual(run.stop_reason, 'tools_withdrawn')
        self.assertEqual(run.steps, 9)
        self.assertEqual(len(executed), 7)

    def test_recovery_exhaustion_at_step_limit_is_still_stalled(self):
        run, _, _ = self.run_calls([self.search()] * 9, max_steps=9)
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


class RereadTests(unittest.TestCase):
    """Reading again what a summary took out of the conversation, with the real compaction and the real loop."""

    def run_model(self, act, files=6, max_steps=80):
        """`act(visible, seen)` names the next file to read, or None to finish, from the files the model can still see."""
        text = {str(n): f'file {n} ' + 'word ' * 1600 for n in range(files)}
        reads, events, summaries = [], [], []

        def generate(messages, tools, **_):
            if not tools:
                summaries.append(len(reads))
                return ModelTurn('Read some files; the task goes on.', [], None, 'completed')
            visible = {name for name, body in text.items() if any(body in str(m.get('output')) for m in messages)}
            path = act(visible, reads) if len(tools) > 1 else None
            call = ToolCall(str(len(events)), 'fs_read', json.dumps({'path': path})) if path else ToolCall(f'd{len(events)}', 'done', '{"answer":"finished"}')
            return ModelTurn(None, [call], None, 'completed')

        read = Tool('fs_read', '', {}, lambda path: reads.append(path) or text[path])
        with patch.object(loop, 'generate', side_effect=generate), patch.dict('os.environ', {'PROVIDER': 'together', 'MODEL': 'kimi-k3', 'FALLBACK': 'none'}), \
             redirect_stderr(io.StringIO()):
            run = loop.agent_loop('read the files', DockerRuntime(), builtins=False, extra_tools=[read], verbose=False,
                                  save_tool_result=lambda text: 'Saved to copy', max_steps=max_steps,
                                  on_event=events.append, context_budget=ContextBudget(window=16_000, output=512))
        return run, reads, summaries, events[-1]

    def test_files_a_summary_removed_may_be_read_again(self):
        twice = [*'012345', *'012345']
        run, reads, summaries, result = self.run_model(lambda visible, reads: twice[len(reads)] if len(reads) < len(twice) else None)
        self.assertGreater(len(summaries), 1)
        self.assertEqual((run.stop_reason, reads), ('done', twice))
        self.assertEqual((result['ok'], result['stop_reason']), (True, 'done'))

    def test_a_file_still_in_view_does_not_count_again(self):
        def act(visible, reads):
            return str(len(reads)) if len(reads) < 6 else sorted(visible)[-1]
        run, reads, summaries, result = self.run_model(act)
        self.assertTrue(summaries)
        self.assertEqual((run.stop_reason, len(reads)), ('tools_withdrawn', 6 + STOPPED_AFTER))
        self.assertEqual((result['ok'], result['stop_reason'], result['answer']), (False, 'tools_withdrawn', 'finished'))

    def test_reading_the_same_files_for_ever_is_stopped(self):
        run, reads, summaries, _ = self.run_model(lambda visible, reads: str(len(reads) % 6), max_steps=200)
        self.assertGreater(len(summaries), loop.MAX_REREADS)
        self.assertEqual(run.stop_reason, 'tools_withdrawn')
        self.assertEqual(len(reads), 6 * (1 + loop.MAX_REREADS) + STOPPED_AFTER)


class PollTests(unittest.TestCase):
    def poll(self, *turns, chatty=False):
        """Run turns of tool calls, where write_stdin polls a command that runs on. Returns the run and its tool calls."""
        calls = []

        def tool(name):
            def execute():
                calls.append(name)
                text = f"line {len(calls)}" if chatty else ""
                return ToolResult(True, f"Process running with session ID 5\nOutput:\n{text}", {"session_id": 5}) if name == "write_stdin" else "same"
            return Tool(name, "", {}, execute)
        replies = [ModelTurn(None, [ToolCall(f"{i}{name}", name, "{}") for name in turn], None, "completed") for i, turn in enumerate(turns)]
        replies.append(ModelTurn(None, [ToolCall("end", "done", '{"answer":"ok"}')], None, "completed"))
        with patch.object(loop, "generate", side_effect=replies), redirect_stderr(io.StringIO()):
            run = loop.agent_loop("build", None, builtins=False, extra_tools=[tool("write_stdin"), tool("look")], verbose=False)
        return run.stop_reason, len(calls)

    def test_waiting_for_a_silent_command_does_not_withdraw_the_tools(self):
        self.assertEqual(self.poll(*[["write_stdin"]] * 20), ("done", 20))

    def test_a_command_that_stays_silent_is_not_polled_for_ever(self):
        allowed = 1 + loop.MAX_SILENT_POLLS + STOPPED_AFTER
        self.assertEqual(self.poll(*[["write_stdin"]] * (allowed + 1)), ("tools_withdrawn", allowed))
        self.assertEqual(self.poll(*[["write_stdin"]] * 60, chatty=True), ("done", 60))

    def test_a_poll_does_not_excuse_other_repeated_calls(self):
        self.assertEqual(self.poll(*[["look", "write_stdin"]] * (2 + STOPPED_AFTER)), ("tools_withdrawn", 2 * (1 + STOPPED_AFTER)))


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
