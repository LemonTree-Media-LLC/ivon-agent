# AI_OWNED
"""Working-context boundaries, persisted evidence, and bounded producer reads."""
from itertools import cycle
import json
import os
import re
import sys
from types import SimpleNamespace
import unittest
from copy import deepcopy
from unittest.mock import patch

from agent_loop import mcp
from agent_loop.context import ContextBudget
from agent_loop.embed import SavedResults
from agent_loop.loop import agent_loop
from agent_loop.providers import ModelTurn, ToolCall, Usage
from agent_loop.runtime import DockerRuntime, MAX_CAPTURE_BYTES
from agent_loop.tools import MAX_OUTPUT_CHARS, Tool, ToolRegistry, build_registry
from evals.compaction_recall import QUESTION, current_preview, fixture, make_history, score


class CompactionRecallTests(unittest.TestCase):
    def test_two_handoffs_and_resume_keep_edits_and_a_failed_check(self):
        history = [{"role": "system", "content": "workspace only"}, {"role": "user", "content": "dim it"}]
        for i in range(10):
            args = json.dumps({"path": f"{i % 5}.js"})
            history.extend([{"type": "function_call", "call_id": str(i), "name": "fs_patch", "arguments": args},
                            {"type": "function_call_output", "call_id": str(i), "output": "patched"}])
        history.extend([{"type": "function_call", "call_id": "t", "name": "shell_run",
                         "arguments": '{"command":"npm test"}'},
                        {"type": "function_call_output", "call_id": "t", "output": "error: exit_code: 1"}])
        def summarize(**kwargs):
            return ModelTurn("Inaccurate recap: no edits.", None, None, "completed")
        for _ in range(2):
            budget = ContextBudget(window=6000, output=512)
            history.extend([{"role": "assistant", "content": "x" * 18000},
                            {"role": "user", "content": "What changed?"}])
            view, _ = budget.request(history, [], len(history) - 1, 512, summarize, None)
            self.assertGreater(budget.summary_calls, 0)
            self.assertIn("10 successful file edits across 5 paths", str(view))
            self.assertIn("npm test: error: exit_code: 1", str(view))
            self.assertEqual(view[-1]["content"], "What changed?")
            history = json.loads(json.dumps(history))

    def test_producer_can_attempt_four_gib_without_filling_a_pipe_or_archive(self):
        runtime = DockerRuntime()
        # Both descriptors belong to the same budget. The producer generates data lazily.
        command = "python -c 'import os; b=b\"x\"*65536; [(os.write(1,b),os.write(2,b)) for _ in range(32768)]'"
        result = runtime.run(command, timeout_s=10)
        self.assertTrue(result.output_limited)
        self.assertFalse(result.timed_out)
        self.assertFalse(result.ok)
        self.assertLessEqual(len(result.stdout) + len(result.stderr), MAX_CAPTURE_BYTES + 128)
        self.assertEqual(runtime.run("echo still-alive").stdout, "still-alive\n")

    def test_mcp_rejects_an_oversized_frame_before_json_parsing(self):
        server = mcp.StdioServer("large", sys.executable, ["-c", "print('x'*2048, flush=True)"])
        self.addCleanup(server.close)
        with patch.object(mcp, "MAX_REPLY_BYTES", 256):
            with self.assertRaisesRegex(mcp.McpError, "exceeded 256 bytes"):
                server.start()
            class Reply:
                def iter_raw(self):
                    yield b"x" * 256
                    yield b"x"
                    raise AssertionError("reader consumed more than the limit")
            with self.assertRaisesRegex(mcp.McpError, "exceeded"):
                list(mcp.HttpServer._bounded_chunks(Reply()))
            with self.assertRaisesRegex(mcp.McpError, "exceeded"):
                mcp.HttpServer("big", "")._from_stream(Reply(), {"id": 1})

    def test_docker_tool_result_saved_and_searchable_beyond_the_preview(self):
        runtime = DockerRuntime()
        case, raw = fixture(29)
        registry = build_registry(runtime, extra=[Tool("diagnostics", "", {}, lambda: raw)])
        preview = registry.execute(ToolCall("log", "diagnostics", "{}")).output
        path = preview.split("Saved to ")[1].split("]")[0]
        self.assertLess(len(preview), 2300)
        self.assertNotIn(case.audit, preview)
        self.assertEqual(runtime.read_text(path), raw)
        search = registry.execute(ToolCall("find", "fs_search", json.dumps({"path": path, "pattern": "audit_code"})))
        self.assertIn(case.audit, search.output)

    def test_archive_caps_before_copy_or_encoding_and_marks_partial_capture(self):
        saved = SavedResults({})
        result = current_preview("x" * (MAX_CAPTURE_BYTES + 1), saved.save)
        self.assertIn("Only the first", result)
        self.assertLess(len(result), MAX_OUTPUT_CHARS)
        self.assertEqual(len(next(iter(saved.entries.values()))), MAX_CAPTURE_BYTES)

    def test_real_loop_reuses_handoff_and_keeps_pending_evidence_out_of_summary(self):
        saved = SavedResults({})
        case, raw = fixture(43)
        history, budget = make_history(case, raw, saved, "handoff")
        requests = []
        def generate(messages, tools, **kw):
            if not tools:
                self.assertNotIn(QUESTION, messages[-1]["content"])
                return ModelTurn("Receipt recorded.", [], Usage(), "completed")
            requests.append(deepcopy(messages))
            return ModelTurn(None, [ToolCall("finish", "done", '{"answer":"ok"}')], Usage(input_tokens=400), "completed")
        with patch("agent_loop.loop.generate", side_effect=generate):
            run = agent_loop(QUESTION, None, history=history, builtins=False, extra_tools=[saved.tool()],
                             context_budget=budget, max_output_tokens=512, verbose=False)
            self.assertTrue(run.ok, run.error)
            self.assertEqual(run.messages[1:len(history)], history[1:])
            self.assertGreater(budget.summary_calls, 0)
            resumed = ContextBudget(window=4400, output=512)
            again = agent_loop("Follow up", None, history=json.loads(json.dumps(run.messages)),
                               builtins=False, extra_tools=[saved.tool()], context_budget=resumed, verbose=False)
        self.assertTrue(again.ok, again.error)
        self.assertEqual(resumed.summary_calls, 0)
        for view in requests:
            self.assertNotIn("_handoff", view[0])
            self.assertIn(next(iter(saved.entries)), str(view))
            self.assertIn(case.gate, str(view))
            calls = [i["call_id"] for i in view if i.get("type") == "function_call"]
            outputs = [i["call_id"] for i in view if i.get("type") == "function_call_output"]
            self.assertEqual(calls, outputs)

    def test_failed_summary_leaves_transcript_and_checkpoint_intact(self):
        case, raw = fixture(17)
        history, budget = make_history(case, raw, SavedResults({}), "handoff")
        before = deepcopy(history)
        with patch("agent_loop.loop.generate", return_value=ModelTurn("", [], Usage(), "incomplete")):
            run = agent_loop(QUESTION, None, history=history, context_budget=budget, builtins=False, verbose=False)
        self.assertEqual(run.stop_reason, "error")
        self.assertNotIn("_handoff", run.messages[0])
        self.assertEqual(history, before)
        self.assertEqual(run.messages[1:len(history)], history[1:])

    def test_a_summary_that_fails_once_does_not_end_the_run(self):
        good, empty, cut = ModelTurn("Receipt recorded.", [], Usage(), "completed"), ModelTurn("", [], Usage(), "completed"), ModelTurn("Receipt rec", [], Usage(), "incomplete")
        for replies, note in (([empty, good], "Receipt recorded."), ([cut, good], "Receipt recorded."), ([cut, cut], "Receipt rec"), ([cut, empty], "Receipt rec")):
            case, raw = fixture(17)
            history, budget = make_history(case, raw, SavedResults({}), "handoff")
            summaries = cycle(replies)  # each summary takes two

            def generate(messages, tools, **_):
                return next(summaries) if not tools else ModelTurn(None, [ToolCall("finish", "done", '{"answer":"ok"}')], Usage(input_tokens=400), "completed")
            with self.subTest([turn.text for turn in replies]), patch("agent_loop.loop.generate", side_effect=generate):
                run = agent_loop(QUESTION, None, history=history, context_budget=budget, builtins=False, max_output_tokens=512, verbose=False)
                self.assertTrue(run.ok, run.error)
                self.assertTrue(run.messages[0]["_handoff"][1].startswith(note))

    def test_a_handoff_has_room_beyond_the_length_it_asks_for(self):
        """Seen live 2026-12-24 in a 32,768-token window: notes were cut at 1,365 tokens, losing files, finished work and the next step."""
        asked = []

        def summarize(messages, max_output_tokens, **_):
            asked.append((int(re.search(r"under (\d+) words", messages[0]["content"])[1]), max_output_tokens))
            return ModelTurn("cut", [], Usage(), "incomplete")
        messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": "task"}]
        for step in range(30):
            messages += [{"type": "function_call", "call_id": str(step), "name": "x", "arguments": "{}"},
                         {"type": "function_call_output", "call_id": str(step), "output": "y" * 3000}]
        with patch.dict(os.environ, {"PROVIDER": "qwen", "MODEL": "qwen4"}):
            ContextBudget(window=32_768, output=4096).request(messages, [], 1, 4096, summarize, None)
        (words, room), (shorter, _) = asked[:2]
        self.assertGreaterEqual(room, words * 6)  # paths, IDs and URLs take several tokens a word
        self.assertGreaterEqual(words, 400)
        self.assertLess(shorter, words)  # asking for the same again gets cut again

    def test_parallel_outputs_share_the_batch_budget(self):
        saved = SavedResults({})
        calls = [ToolCall(str(i), "read_chunk", "{}") for i in range(10)]
        responses = iter([calls, [ToolCall("end", "done", '{"answer":"ok"}')]])
        tool = Tool("read_chunk", "", {}, lambda: "a" * 18_000)
        def generate(**kwargs):
            return ModelTurn(None, next(responses), Usage(input_tokens=500), "completed")
        with patch("agent_loop.loop.generate", side_effect=generate):
            run = agent_loop("read them", None, builtins=False, extra_tools=[tool], verbose=False,
                             context_budget=ContextBudget("keep"), save_tool_result=saved.save)
        self.assertTrue(run.ok, run.error)
        outputs = [m["output"] for m in run.messages if m.get("type") == "function_call_output"][:-1]
        self.assertEqual(len(outputs), 10)
        self.assertLess(sum(map(len, outputs)), 4 * MAX_OUTPUT_CHARS)
        self.assertTrue(all(next(iter(saved.entries)) in output for output in outputs))

    def test_large_structured_extra_result_is_rejected_before_serialization(self):
        repeated = ["a" * 65_536] * 65_536
        tool = Tool("structured", "", {}, lambda: repeated)
        result = ToolRegistry([tool]).execute(ToolCall("c", tool.name, "{}"))
        self.assertFalse(result.ok)
        self.assertIn("exceeded the capture limit", result.output)

    def test_in_turn_compaction_keeps_active_prompt_pairs_and_new_image(self):
        budget = ContextBudget(window=4000, output=400)
        image = {"type": "input_image", "image_url": "data:image/png;base64,QUJD"}
        old = [{"role": "system", "content": "rules"}, {"role": "user", "content": "Do not deploy."},
               {"role": "user", "content": [image]}]
        for i in range(20):
            old.extend([{"type": "function_call", "call_id": str(i), "name": "logs", "arguments": "{}"},
                        {"type": "function_call_output", "call_id": str(i), "output": "x" * 1200}])
        def summarize(**kwargs):
            self.assertNotIn("base64", str(kwargs["messages"]))
            return SimpleNamespace(text="Reviewed logs.", stop_reason="completed")
        reminder = {"role": "user", "content": "How is the task going?"}
        old.append(reminder)
        view, _ = budget.request(old, [], 1, 400, summarize, None)
        self.assertEqual(view[-1], reminder)
        self.assertIn(old[1], view)
        self.assertNotIn("base64", str(view))
        self.assertEqual([m.get("call_id") for m in view if m.get("type") == "function_call"],
                         [m.get("call_id") for m in view if m.get("type") == "function_call_output"])
        # A new attachment must still reach the model even after a prior handoff.
        old.append({"role": "user", "content": [image]})
        budget.window = 32000
        view, _ = budget.request(old, [], 1, 400, summarize, None)
        self.assertEqual(view[-1], old[-1])

    def test_grader_requires_exact_values_in_fields(self):
        case, _ = fixture(29)
        self.assertTrue(all(score(json.dumps(vars(case)), case).values()))
        self.assertFalse(any(score(str(vars(case)), case).values()))
