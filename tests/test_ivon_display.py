# AI_OWNED
"""Host-side tests of the Ivon terminal. Run with python -m unittest tests.test_ivon_display."""
import argparse
from contextlib import ExitStack
import io
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from openai import OpenAI

from agent_loop import ivon_account
from agent_loop import ivon_display as display
from agent_loop import ivon_terminal
from agent_loop.loop import AgentRun
from agent_loop.providers import ChatProvider, ModelTurn, ToolCall, _httpx as httpx
from agent_loop.tools import Tool


def plain(lines):
    return "\n".join("".join(text for _, text in line).rstrip() for line in lines)


class DisplayTests(unittest.TestCase):
    def test_command_popup_matches_prefixes_and_hides_aliases(self):
        self.assertEqual(display.matching_commands("/MO"), ["/model"])
        self.assertEqual(display.matching_commands("/s"), ["/status"])
        self.assertEqual(display.matching_commands("/settings"), ["/settings"])
        self.assertEqual(display.matching_commands("/status now"), [])
        self.assertEqual(display.matching_commands("plain"), [])
        self.assertTrue(set(display.IDLE_COMMANDS) <= set(display.COMMANDS))

    def test_only_qwen4_is_offered_without_a_provider_key(self):
        self.assertEqual([row["value"] for row in display.provider_choices({})], ["qwen"])
        self.assertEqual([row["value"] for row in display.model_choices("qwen")], ["qwen4"])
        for asked in (("qwen", "qwen4"), ("openai", "gpt-5"), ("qwen", "qwen3.5-9b"), (None, None), ("fireworks", "")):
            self.assertEqual(display.supported(*asked, {}), ("qwen", "qwen4"))

    def test_reasoning_levels_follow_the_model(self):
        self.assertEqual(display.effort_choices("qwen", "qwen4"), ["none", "high"])
        self.assertNotIn("none", display.effort_choices("fireworks", "kimi-k3"))
        self.assertNotIn("max", display.effort_choices("openai", "gpt-5.4-nano"))
        self.assertIn("max", display.effort_choices("openai", "gpt-6-luna"))
        self.assertEqual(display.effort_choices("openai", "unlisted-model"), ["none", "low", "medium", "high"])
        self.assertIs(display.thinking_argument("fireworks", "none"), False)
        self.assertIs(display.thinking_argument("qwen", "high"), True)
        self.assertIsNone(display.thinking_argument("fireworks", "low"))
        self.assertIsNone(display.thinking_argument("qwen", None))
        self.assertEqual(display.effort_label("qwen", "none"), "thinking off")
        self.assertEqual(display.effort_label("openai", "medium"), "medium")

    def test_provider_failures_name_the_next_step(self):
        missing = display.explain_error("RuntimeError: FIREWORKS_API_KEY is not set in the environment or .env", "fireworks")
        self.assertIn("FIREWORKS_API_KEY is not set", missing)
        self.assertIn("/model", missing)
        offline = display.explain_error("APIConnectionError: Connection error.", "qwen", {"QWEN_BASE_URL": "http://box:9000/v1"},
                                        interactive=False)
        self.assertEqual(offline, "Could not reach Qwen at http://box:9000/v1. Check the network and try again.")
        refused = "AuthenticationError: Error code: 401 - {'error': {'message': 'Sign in'}}"
        self.assertIn("run ivon login", display.explain_error(refused, "qwen", {}))
        self.assertIn("run ivon login", display.explain_error(refused, "qwen", {"QWEN_BASE_URL": display.QWEN_URL}))
        self.assertEqual(display.explain_error(refused, "qwen", {"QWEN_BASE_URL": "http://box:9000/v1"}), refused)
        self.assertEqual(display.explain_error("ValueError: other", "qwen"), "ValueError: other")

    def test_wrapping_keeps_the_hanging_indent_and_wide_characters(self):
        lines = display.wrap([("", "alpha beta gamma delta")], 12, first=[("", "• ")])
        self.assertEqual(plain(lines), "• alpha beta\n  gamma\n  delta")
        self.assertTrue(all(display.line_width(line) <= 12 for line in lines))
        self.assertEqual(display.text_width("日本"), 4)
        self.assertTrue(all(display.line_width(line) <= 10 for line in display.wrap([("", "日本語のテキストです")], 10)))
        self.assertEqual(plain(display.wrap([("", "x" * 25)], 10)), "xxxxxxxxxx\nxxxxxxxxxx\nxxxxx")
        self.assertEqual(display.clean("a\x1b[31mb\tc"), "a[31mb    c")

    def test_markdown_renders_a_line_at_a_time(self):
        text = "# Title\n\nSome **bold** and `code` with [docs](https://example.org).\n\n- one\n- [x] two\n1. first\n\n```py\nprint(1)\n```\n> quoted"
        lines = display.markdown(text, 60)
        self.assertEqual(plain(lines), "# Title\n\nSome bold and code with docs (https://example.org).\n\n• one\n☑ two\n1. first\n\n"
                                       "    print(1)\n> quoted")
        styles = {text: style for line in lines for style, text in line}
        self.assertIn("bold", styles["bold"])
        self.assertEqual(styles["code"], display.CYAN)
        self.assertIn("underline", styles["Title"])
        stream = display.Markdown()
        self.assertEqual(stream.line("```", 40), [])
        self.assertEqual(plain(stream.line("**not bold**", 40)), "    **not bold**")

    def test_tool_cells_follow_codex(self):
        cell = display.ToolCell({"id": "1", "name": "shell_run", "input": {"command": "seq 1 10"}})
        self.assertEqual(plain(cell.lines(60)), "• Running seq 1 10")
        cell.finish({"id": "1", "ok": True, "content": "exit_code: 0\nstdout:\n" + "\n".join(map(str, range(1, 11)))})
        self.assertEqual(plain(cell.lines(60)), "• Ran seq 1 10\n  └ 1\n    2\n    3\n    … +7 lines")
        cmd = display.ToolCell({"id": "c", "name": "exec_command", "input": {"cmd": "pwd"}})
        cmd.finish({"id": "c", "ok": True, "content": "Process exited with code 0\nOutput:\n/work"})
        self.assertEqual(plain(cmd.lines(60)), "• Ran pwd\n  └ /work")
        plan = display.ToolCell({"id": "p", "name": "update_plan", "input": {"plan": [{"step": "test", "status": "in_progress"}]}})
        plan.finish({"id": "p", "ok": True})
        self.assertIn("→ test", plain(plan.lines(60)))
        failed = display.ToolCell({"id": "2", "name": "shell_run", "input": {"command": "false"}})
        failed.finish({"id": "2", "ok": False, "content": "error: exit_code: 1"})
        self.assertEqual(plain(failed.lines(60)), "• Ran false\n  └ (no output)\n    exit code 1")
        self.assertIn(display.RED, failed.bullet()[0])

        explore = display.ToolCell({"id": "a", "name": "fs_read", "input": {"path": "a.py"}})
        for event in ({"id": "b", "name": "fs_read", "input": {"path": "b.py"}},
                      {"id": "c", "name": "fs_search", "input": {"pattern": "todo", "path": "src"}}):
            self.assertTrue(explore.accepts(event))
            explore.add(event)
        self.assertFalse(explore.accepts({"name": "shell_run"}))
        self.assertTrue(plain(explore.lines(60)).startswith("• Exploring"))
        for call in "abc":
            explore.finish({"id": call, "ok": True, "content": ""})
        self.assertEqual(plain(explore.lines(60)), "• Explored\n  └ Read a.py, b.py\n    Search todo in src")

        edit = display.ToolCell({"id": "e", "name": "fs_patch", "input": {"path": "calc.py", "old_string": "return a + b",
                                                                         "new_string": "total = a + b\nreturn total"}})
        edit.finish({"id": "e", "ok": True, "content": "ok"})
        self.assertEqual(plain(edit.lines(60)), "• Edited calc.py (+2 -1)\n    -return a + b\n    +total = a + b\n    +return total")
        other = display.ToolCell({"id": "m", "name": "search.find_docs", "input": {"q": "x"}})
        other.finish({"id": "m", "ok": True, "content": "Found it"})
        self.assertEqual(plain(other.lines(60)), '• Called search.find_docs({"q": "x"})\n  └ Found it')

    def test_user_cell_fills_its_band(self):
        lines = display.user_cell("hello\nthere", 20)
        self.assertEqual([display.line_width(line) for line in lines], [20, 20, 20, 20])
        self.assertEqual(plain(lines), "\n› hello\n  there\n")


class Runtime:
    """What the terminal needs from a session, without a sandbox or a model."""
    stop_requested = mount_pending = False
    credentials = None

    def __init__(self, folder):
        self.cwd = self.root = folder
        self.conversation = {"messages": []}
        self.project_tools = []
        self.saved = 0

    def checkpoint(self, messages, *, continuing=False, interactive=False):
        self.conversation["messages"] = messages
        self.saved += 1


class TerminalTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        env = {key: value for key, value in os.environ.items() if not key.endswith("_API_KEY")}
        env.update(XDG_CONFIG_HOME=str(self.base / "config"), PROVIDER="fireworks", MODEL="")
        env.pop("QWEN_BASE_URL", None)
        env.pop("REASONING_EFFORT", None)
        self.contexts = ExitStack()
        self.addCleanup(self.contexts.close)
        self.contexts.enter_context(patch.dict(os.environ, env, clear=True))
        self.contexts.enter_context(patch.dict(ivon_terminal.STATE, {"effort": None}))
        self.args = argparse.Namespace(version="9.9", max_steps=10, nudge_steps=None, provider=None, model=None,
                                       effort=None, prompt=None, output_format="text")

    def drive(self, runtime, steps, fake_run):
        """Run the terminal against a pipe. `steps` are keys to type, or callables to wait on."""
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output.plain_text import PlainTextOutput
        screen, stalled = io.StringIO(), []
        with create_pipe_input() as keyboard, patch.object(ivon_terminal, "run", fake_run):
            def typist():
                for index, step in enumerate(steps):
                    if callable(step):
                        deadline = time.monotonic() + 10
                        while not step(screen.getvalue()):
                            if time.monotonic() > deadline:
                                stalled.append(index)
                                keyboard.send_text("\x03\x03\x04")
                                return
                            time.sleep(0.02)
                    else:
                        time.sleep(0.15)
                        keyboard.send_text(step)
            thread = threading.Thread(target=typist, daemon=True)
            thread.start()
            ivon_terminal.terminal(runtime, self.args, keyboard=keyboard, screen=PlainTextOutput(screen))
            thread.join(timeout=10)
        self.assertEqual(stalled, [], screen.getvalue()[-1500:])
        return screen.getvalue()

    def test_a_turn_prints_cells_and_the_reasoning_level_can_be_changed(self):
        runtime = Runtime(self.base)
        calls = []

        def fake_run(session, prompt, args, emit=None, control=None):
            calls.append((prompt, os.environ.get("PROVIDER"), os.environ.get("MODEL"), ivon_terminal.STATE["effort"]))
            emit({"type": "tool_use", "id": "1", "name": "shell_run", "input": {"command": "echo hi"}})
            emit({"type": "tool_result", "id": "1", "name": "shell_run", "ok": True, "content": "exit_code: 0\nstdout:\nhi"})
            for delta in ("All **do", "ne**.\n\n- item", " one"):
                emit({"type": "text", "delta": delta})
            messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": "All done."}]
            session.checkpoint(messages)
            return AgentRun(messages, "done", 2)

        ivon_terminal.apply_settings(runtime.conversation.get("settings"))  # as the launcher does before the terminal
        screen = self.drive(runtime, [
            "first task\r", lambda text: len(calls) == 1 and "  • item one" in text,
            "/model off\r", lambda text: "Model changed" in text,
            "second task\r", lambda text: len(calls) == 2 and text.count("  • item one") >= 2,
            "/model openai gpt-5 low\r", lambda text: "OPENAI_API_KEY is not set" in text,
            "/model qwen qwen4 low\r", lambda text: "takes these reasoning levels: off, on" in text,
            "/model qwen4 on\r", lambda text: text.count("Model changed") == 2,
            "/status\r", lambda text: "Token usage" in text,
            "/nope\r", lambda text: "Unrecognized command" in text,
            "\x04"], fake_run)
        for expected in (">_ Ivon (v9.9)", "› first task", "• Ran echo hi", "  └ hi", "• All done.", "  • item one",
                         "• Model changed to qwen4 thinking off (qwen)", "• Model changed to qwen4 thinking on (qwen)",
                         "Provider:     Ivon's service at", "Unrecognized command '/nope'"):
            self.assertIn(expected, screen)
        self.assertEqual(calls, [("first task", "qwen", "qwen4", None), ("second task", "qwen", "qwen4", "none")])
        self.assertEqual(runtime.conversation["settings"], {"provider": "qwen", "model": "qwen4", "effort": "high", "server": ivon_account.SERVICE})
        self.assertEqual(os.environ["QWEN_BASE_URL"], display.QWEN_URL)
        config = self.base / "config" / "ivon"
        self.assertEqual(json.loads((config / "settings.json").read_text()), {"PROVIDER": "qwen", "MODEL": "qwen4"})
        self.assertEqual(json.loads((config / "terminal.json").read_text())["effort"], "high")

    def test_the_picker_goes_straight_to_the_reasoning_level(self):
        runtime = Runtime(self.base)
        ivon_terminal.apply_settings({})
        screen = self.drive(runtime, [
            # The picker is redrawn in place, so only what reaches the scrollback is awaited.
            "/model\r", "1", lambda text: "Model changed" in text,  # the only step: Off
            "/mo\r", "\x1b",  # open it again and leave with esc
            "\x04"], lambda *_: None)
        self.assertIn("• Model changed to qwen4 thinking off (qwen)", screen)
        self.assertEqual(screen.count("Model changed"), 1)
        self.assertEqual(runtime.conversation["settings"], {"provider": "qwen", "model": "qwen4", "effort": "none", "server": ivon_account.SERVICE})
        self.assertTrue(runtime.saved)

    def test_steer_queue_and_ask_separately_during_a_tool(self):
        runtime = Runtime(self.base)
        started, release = threading.Event(), threading.Event()
        requests, side = [], []

        def hold():
            started.set()
            release.wait(8)
            return "built"

        def generate(messages, tools, **kwargs):
            if not tools:
                side.append(messages)
                return ModelTurn("For 3D.", [], None, "completed")
            requests.append(messages)
            if len(requests) == 1:
                call = ToolCall("1", "build", "{}")
            else:
                answer = "night scene" if len(requests) == 2 else "README written"
                call = ToolCall(str(len(requests)), "done", json.dumps({"answer": answer}))
            return ModelTurn(None, [call], None, "completed")

        runtime.project_tools = [Tool("build", "build the scene", {}, hold)]
        with patch("agent_loop.loop.generate", side_effect=generate):
            self.drive(runtime, [
                "scene\r", lambda _: started.is_set(), "night\r", "glow\r", "docs\t",
                "/btw Why Three.js?\r", lambda text: "For 3D." in text,
                "/side Why Three.js?\r", lambda text: text.count("For 3D.") >= 2,
                lambda text: release.set() or "README written" in text, "\x04"], ivon_terminal.run)
        self.assertEqual(len(requests), 3)
        self.assertEqual(requests[1][-3]["output"], "built")
        self.assertEqual([m["content"] for m in requests[1][-2:]], ["night", "glow"])
        self.assertEqual([m["content"] for m in requests[2] if m.get("role") == "user"],
                         ["scene", "night", "glow", "docs"])
        self.assertEqual(requests[2][-2]["content"], "night scene")
        self.assertEqual([[m["content"] for m in req if m.get("role") == "user"] for req in side],
                         [["scene", "Why Three.js?"]] * 2)

    def test_failures_and_interrupts_are_reported_and_queued_messages_wait(self):
        runtime = Runtime(self.base)
        release = threading.Event()
        prompts = []

        def fake_run(session, prompt, args, emit=None, control=None):
            prompts.append(prompt)
            if prompt == "fail":
                return AgentRun([], "error", 0, "APIConnectionError: Connection error.")
            if prompt == "slow":
                release.wait(5)
                return AgentRun([], "interrupted" if session.stop_requested else "done", 1)
            return AgentRun([{"role": "assistant", "content": "queued ran"}], "max_steps", 10)

        ivon_terminal.apply_settings({})
        screen = self.drive(runtime, [
            "fail\r", lambda text: "Could not reach Qwen" in text,
            "slow\r", lambda text: "› slow" in text, "change\r", "later\t", "draft", "\x1b", lambda text: runtime.stop_requested,
            lambda text: release.set() or "Conversation interrupted" in text,
            lambda text: not runtime.stop_requested,
            "\x03", "\x04"], fake_run)
        self.assertIn("■ Could not reach Qwen at", screen)
        self.assertIn(display.QWEN_URL + ". Check the network", screen)
        self.assertIn("■ Conversation interrupted", screen)
        self.assertIn("Unsent messages returned for editing", screen)
        self.assertEqual(prompts, ["fail", "slow"])  # the queued message went back to the composer

    def unfinished(self, provider, model, **saved):
        runtime = Runtime(self.base)
        runtime.conversation = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "private question"}],
                                "continue": True, "settings": {"provider": provider, "model": model, "effort": None}, **saved}
        return runtime

    def test_an_unfinished_task_continues_by_itself_only_where_it_ran(self):
        kimi, own, cloud = ("together", "kimi-k3"), "qwen at http://box:9000/v1", f"Ivon's service at {ivon_account.gateway()} as a@b.c"
        together = "together at https://api.together.xyz/v1"
        key, box = {"TOGETHER_API_KEY": "k"}, {"QWEN_BASE_URL": "http://user:secret@box:9000/v1"}
        ivon_account.save("ivon_token", "a@b.c")
        for asked, ran_on, env, waits in (
                (kimi, together, {}, True),  # its key is gone, so this session is on Qwen 4
                (kimi, cloud, {}, True),  # and stays a switch, even after a turn there
                (("qwen", "qwen4"), own, {}, True),  # the server it ran on is no longer named
                (("qwen", "qwen4"), cloud, box, True),
                (kimi, together, {**key, "TOGETHER_BASE_URL": "https://proxy.example/v1"}, True),
                (("qwen", "qwen4"), None, {}, True),  # saved before the server was
                (kimi, together, key, False),
                (("qwen", "qwen4"), own, box, False),
                (("qwen", "qwen4"), cloud, {}, False)):
            with self.subTest(asked=asked, ran_on=ran_on, env=env), patch.dict(os.environ, env):
                runtime, calls = self.unfinished(*asked, **({"ran_on": ran_on} if ran_on else {})), []

                def fake_run(session, prompt, args, emit=None, control=None):
                    calls.append(prompt)
                    return AgentRun([{"role": "assistant", "content": "over"}], "max_steps", 1)

                ivon_terminal.apply_settings(runtime.conversation["settings"])
                go = [lambda text: "Nothing is sent until you send a message" in " ".join(text.split()), "go on\r"] if waits else []
                screen = self.drive(runtime, [*go, lambda text: "Stopped after" in text, "\x04"], fake_run)
                self.assertEqual(calls, ["go on"] if waits else [None])
                self.assertNotIn("secret", screen)

    def native(self, *replies):
        """A real session and agent loop over a provider that gives each request the next reply."""
        from ivon.native import Session
        session, requests, replies = Session(self.base, self.base), [], list(replies)
        session.scratch = self.base

        def answer(_request):
            requests.append(time.monotonic())
            status, headers = replies.pop(0)
            return httpx.Response(status, headers=headers, json={"error": {"message": "no"}})
        client = OpenAI(base_url="http://provider.invalid/v1", api_key="k", max_retries=0,
                        http_client=httpx.Client(transport=httpx.MockTransport(answer)))
        for module in ("loop", "providers"):
            self.contexts.enter_context(patch(f"agent_loop.{module}.make_provider", lambda *_, **__: ChatProvider("together", client=client)))
        self.contexts.enter_context(patch.dict(os.environ, {"TOGETHER_API_KEY": "k"}))
        ivon_terminal.apply_settings({"provider": "together", "model": "kimi-k3"})
        return session, requests

    def test_a_turn_records_where_it_ran_without_the_password_in_the_address(self):
        session, _ = self.native((400, {}))
        with patch.dict(os.environ, {"TOGETHER_BASE_URL": "https://user:secret@proxy.example/v1"}):
            ivon_terminal.run(session, "hello", self.args)
        saved = json.loads((self.base / "conversation.json").read_text())
        self.assertEqual(saved["ran_on"], "together at https://proxy.example/v1")
        self.assertEqual((saved["settings"]["server"], saved["settings"]["server_login"]), ("https://proxy.example/v1", True))

    def test_a_rate_limit_wait_is_shown_and_ends_at_once(self):
        for key in ("\x1b", "\x03", "\x04", "/quit\r"):
            with self.subTest(key=key):
                session, requests = self.native((429, {"Retry-After": "90"}), (400, {}))
                pressed = []
                leave = [] if key == "/quit\r" else [lambda text: "Conversation interrupted" in text, "\x04"]
                screen = self.drive(session, ["go\r", lambda text: "Rate limited, retrying in" in text,
                                              lambda _: pressed.append(time.monotonic()) or True, key, *leave], ivon_terminal.run)
                self.assertLess(time.monotonic() - pressed[0], 3)
                self.assertEqual(len(requests), 1)
                self.assertIn("Conversation interrupted", screen)
                self.assertIs(session.conversation["continue"], False)
                self.assertEqual(session.conversation["messages"][-1]["content"], "go")

    def test_a_side_question_stops_with_the_terminal_and_holds_the_model(self):
        for key in ("\x1b", "/quit\r"):
            with self.subTest(key=key):
                session, requests = self.native((429, {"Retry-After": "90"}), (400, {}))
                began = time.monotonic()
                leave = [] if key == "/quit\r" else [lambda text: "side question was stopped" in text, "\x04"]
                screen = self.drive(session, ["/btw why?\r", lambda _: requests, "/model qwen qwen4\r",
                                              lambda text: "'/model' is disabled" in text, key, *leave], ivon_terminal.run)
                self.assertEqual(len(requests), 1)
                self.assertLess(time.monotonic() - began, 8)
                self.assertNotIn("Model changed", screen)

    def test_a_stopped_side_question_shows_no_late_answer_and_holds_nobody(self):
        for key in ("\x1b", "\x03", "\x04", "/quit\r"):
            with self.subTest(key=key):
                asked, release = threading.Event(), threading.Event()
                self.addCleanup(release.set)

                def generate(**_):
                    asked.set()
                    release.wait(8)
                    return ModelTurn("Late answer", None, None, "completed")
                stopped = [lambda text: "side question was stopped" in text, lambda _: release.set() or True, lambda _: time.sleep(0.3) or True, "\x04"]
                began = time.monotonic()
                with patch("agent_loop.loop.generate", side_effect=generate):
                    screen = self.drive(Runtime(self.base), ["/btw why?\r", lambda _: asked.is_set(), key, *(stopped if key in "\x1b\x03" else [])], ivon_terminal.run)
                self.assertNotIn("Late answer", screen)
                self.assertLess(time.monotonic() - began, 5)

    def test_messages_an_interrupt_returned_are_not_sent_after_a_model_change(self):
        runtime, started, release, asked = Runtime(self.base), threading.Event(), threading.Event(), []

        def generate(messages, tools, **_):
            asked.append(messages[-1]["content"])
            return ModelTurn(None, [ToolCall("1", "build", "{}")], None, "completed")
        runtime.project_tools = [Tool("build", "", {}, lambda: started.set() or release.wait(8) and "built")]
        self.contexts.enter_context(patch.dict(os.environ, {"TOGETHER_API_KEY": "k"}))
        ivon_terminal.apply_settings({"provider": "together", "model": "kimi-k3"})
        with patch("agent_loop.loop.generate", side_effect=generate):
            screen = self.drive(runtime, ["scene\r", lambda _: started.is_set(), "steered\r", "queued\t", "\x1b",
                                          lambda _: runtime.stop_requested, lambda _: release.set() or True, lambda text: "Unsent messages returned" in text,
                                          "\x03", "/model low\r", lambda text: "Model changed" in text, "\x04"], ivon_terminal.run)
        self.assertEqual(asked, ["scene"])
        self.assertIn("Conversation interrupted", screen)

    def test_quitting_ends_the_turn_and_drops_what_was_queued(self):
        for command in ("/quit", "/logout"):
            with self.subTest(command):
                runtime, prompts, stopped = Runtime(self.base), [], []

                def fake_run(session, prompt, args, emit=None, control=None):
                    prompts.append(prompt)
                    deadline = time.monotonic() + 2
                    while not session.stop_requested and time.monotonic() < deadline:
                        time.sleep(0.01)
                    stopped.append(session.stop_requested)
                    return AgentRun([], "interrupted", 1)

                ivon_account.save("ivon_token", "a@b.c")
                ivon_terminal.apply_settings({})
                with patch.object(ivon_account, "revoke", return_value=""):  # which would ask the real service
                    self.drive(runtime, ["slow\r", lambda _: prompts, "later\t", "now\r", command + "\r"], fake_run)
                self.assertEqual((prompts, stopped), (["slow"], [True]))

    def test_a_turn_ends_when_the_terminal_goes_away(self):
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output.plain_text import PlainTextOutput
        runtime, prompts, stopped = Runtime(self.base), [], []

        def fake_run(session, prompt, args, emit=None, control=None):
            prompts.append(prompt)
            deadline = time.monotonic() + 3
            while not session.stop_requested and time.monotonic() < deadline:
                time.sleep(0.01)
            stopped.append(session.stop_requested)
            return AgentRun([], "interrupted", 1)
        ivon_terminal.apply_settings({})
        with create_pipe_input() as keyboard, patch.object(ivon_terminal, "run", fake_run):
            def hang_up():
                keyboard.send_text("slow\r")
                while not prompts:
                    time.sleep(0.01)
                keyboard.send_text("later\t")
                keyboard.send_text("now\r")
                time.sleep(0.2)
                keyboard.close()
            threading.Thread(target=hang_up, daemon=True).start()
            with self.assertRaises(EOFError):
                ivon_terminal.terminal(runtime, self.args, keyboard=keyboard, screen=PlainTextOutput(io.StringIO()))
        self.assertEqual((prompts, stopped), (["slow"], [True]))

    def test_a_diff_during_a_turn_does_not_send_the_queued_message_early(self):
        runtime, events, release = Runtime(self.base), [], threading.Event()

        def fake_run(session, prompt, args, emit=None, control=None):
            events.append(f"start {prompt}")
            if prompt == "slow":
                release.wait(3)
            events.append(f"end {prompt}")
            return AgentRun([{"role": "assistant", "content": "over"}], "max_steps", 1)
        runtime.run = lambda command, timeout_s: SimpleNamespace(ok=True, stdout="", stderr="")
        ivon_terminal.apply_settings({})
        self.drive(runtime, ["slow\r", lambda _: events, "later\t", "/diff\r", lambda text: "No changes detected" in text,
                             "", lambda _: release.set() or events[-1] == "end later", "\x04"], fake_run)
        self.assertEqual(events, ["start slow", "end slow", "start later", "end later"])

    def test_a_message_queued_behind_a_shell_command_waits_after_an_interrupt(self):
        runtime, prompts, release = Runtime(self.base), [], threading.Event()

        def fake_run(session, prompt, args, emit=None, control=None):
            prompts.append((prompt, session.stop_requested))
            return AgentRun([{"role": "assistant", "content": "over"}], "max_steps", 1)
        runtime.run = lambda command, timeout_s: SimpleNamespace(ok=release.wait(5), stdout="done", stderr="")
        ivon_terminal.apply_settings({})
        self.drive(runtime, ["!sleep\r", "later\r", "\x1b", lambda _: runtime.stop_requested,
                             lambda text: release.set() or "You ran" in text, lambda _: not runtime.stop_requested,
                                 "\r", lambda text: "Stopped after" in text, "\x04"], fake_run)
        self.assertEqual(prompts, [("later", False)])

    def test_every_session_runs_qwen4_and_starts_from_the_saved_reasoning_level(self):
        ivon_terminal.apply_settings({})  # the environment named fireworks
        self.assertEqual((os.environ["PROVIDER"], os.environ["MODEL"], os.environ["QWEN_BASE_URL"], ivon_terminal.STATE["effort"]),
                         ("qwen", "qwen4", display.QWEN_URL, None))
        ivon_terminal.save_choice({"provider": "qwen", "model": "qwen4", "effort": "none"})
        ivon_terminal.apply_settings({})
        self.assertEqual(ivon_terminal.STATE["effort"], "none")
        ivon_terminal.apply_settings({"provider": "fireworks", "model": "kimi-k3", "effort": "low"})  # an older session
        self.assertEqual((os.environ["PROVIDER"], os.environ["MODEL"], ivon_terminal.STATE["effort"]), ("qwen", "qwen4", "none"))
        ivon_terminal.apply_settings({"provider": "qwen", "model": "qwen4", "effort": "high"})
        self.assertEqual(ivon_terminal.STATE["effort"], "high")
        ivon_terminal.apply_settings({"thinking": False})  # a session saved before reasoning levels
        self.assertEqual(ivon_terminal.STATE["effort"], "none")
        with patch.dict(os.environ, {"QWEN_BASE_URL": "http://box:9000/v1"}):
            ivon_terminal.apply_settings({})
            self.assertEqual(os.environ["QWEN_BASE_URL"], "http://box:9000/v1")

    def test_colours_follow_the_terminal_background(self):
        dark, light, unknown = ivon_terminal.palette((0, 0, 0)), ivon_terminal.palette((255, 255, 255)), ivon_terminal.palette(None)
        self.assertEqual((dark["composer"], dark["user"], dark["accent"]), ("bg:#1f1f1f", "bg:#292929", "#63a8f8"))
        self.assertEqual((light["composer"], light["accent"]), ("bg:#f5f5f5", "#1c64c8"))
        self.assertEqual((unknown["composer"], unknown["accent"], unknown["selected"]), ("", "ansicyan", "reverse bold"))

    def test_headless_formats_flags_and_failures(self):
        runtime = Runtime(self.base)
        runtime.conversation["settings"] = {"provider": "qwen", "model": "qwen4", "effort": "high"}
        ivon_terminal.apply_settings(runtime.conversation["settings"])
        seen = []

        def fake_run(session, prompt, args, emit=None, control=None):
            seen.append((os.environ.get("PROVIDER"), os.environ.get("MODEL"), ivon_terminal.STATE["effort"]))
            if emit:
                emit({"type": "text", "delta": "hi"})
            if prompt == "fail":
                return AgentRun([], "error", 0, "APIConnectionError: Connection error.")
            return AgentRun([{"type": "function_call", "call_id": "1", "name": "done", "arguments": "{}"},
                             {"type": "function_call_output", "call_id": "1", "output": "hi"},
                             {"role": "assistant", "content": "hi"}], "done", 1)

        def headless(prompt, output_format, **flags):
            self.args.prompt, self.args.output_format = prompt, output_format
            self.args.provider, self.args.model, self.args.effort = flags.get("provider"), flags.get("model"), flags.get("effort")
            out, err = io.StringIO(), io.StringIO()
            with patch.object(ivon_terminal, "run", fake_run), patch("sys.stdout", out), patch("sys.stderr", err):
                code = ivon_terminal.print_run(runtime, self.args)
            return code, out.getvalue(), err.getvalue()

        self.assertEqual(headless("go", "text"), (0, "hi\n", ""))
        code, out, _ = headless("go", "json", provider="qwen", model="qwen4")
        self.assertEqual((code, json.loads(out)), (0, {"ok": True, "answer": "hi", "steps": 1, "stop_reason": "done"}))
        code, out, _ = headless("go", "stream-json")
        self.assertEqual((code, [json.loads(line) for line in out.splitlines()]), (0, [{"type": "text", "delta": "hi"}]))
        code, out, err = headless("fail", "text")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("ivon: Could not reach Qwen at " + display.QWEN_URL, err)
        self.assertEqual(display.QWEN_URL, ivon_account.gateway({}))
        code, out, _ = headless("fail", "json")
        self.assertEqual((code, json.loads(out)["ok"], json.loads(out)["stop_reason"]), (1, False, "error"))
        with self.assertRaisesRegex(ValueError, "empty prompt"):
            headless("  ", "text")
        self.assertEqual(headless("go", "text", effort="off")[0], 0)
        self.assertEqual((seen[-1], runtime.conversation["settings"]["effort"]), (("qwen", "qwen4", "none"), "none"))
        self.assertEqual(headless("go", "text", effort="on")[0], 0)
        self.assertEqual(seen[-1], ("qwen", "qwen4", "high"))
        with self.assertRaisesRegex(ValueError, "qwen4 takes these reasoning levels: off, on"):
            headless("go", "text", effort="low")
        os.environ["QWEN_BASE_URL"] = "http://box.example:9000/v1"  # a user's own server may serve any model
        for flags, expected in (({"provider": "openai", "model": "gpt-6-luna"}, ("openai", "gpt-6-luna")),
                                ({"provider": "qwen", "model": "qwen3.5-9b"}, ("qwen", "qwen3.5-9b")),
                                ({"provider": "fireworks", "model": "kimi-k3"}, ("fireworks", "accounts/fireworks/models/kimi-k3"))):
            self.assertEqual(headless("go", "text", **flags)[0], 0)
            self.assertEqual(seen[-1][:2], expected)


if __name__ == "__main__":
    unittest.main()
