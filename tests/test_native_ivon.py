# AI_OWNED
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
import platform
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import PIL
from PIL import Image

from agent_loop import coding, embed, ivon_terminal, loop
from agent_loop.providers import ModelTurn, ToolCall
from agent_loop.runtime import DockerRuntime
from agent_loop.tools import Tool
from ivon.cli import choose_workspace, main, project_record, runner_workspace, write_config
from ivon.native import project_tools, session_lock
from ivon.worker import Workspace


class NativeIvonTests(unittest.TestCase):
    def test_project_tool_menu_and_mcp_isolation(self):
        args = SimpleNamespace(max_steps=1, nudge_steps=None)
        turn = ModelTurn(None, [ToolCall("1", "done", '{"answer":"ok"}')], None, "completed")
        coding = {"exec_command", "write_stdin", "apply_patch", "update_plan", "view_image"}
        for model in ("kimi-k3", "deepseek-v4-pro"):
            with patch.dict(os.environ, PROVIDER="fireworks", MODEL=model), patch("agent_loop.loop.generate", return_value=turn) as generate:
                self.assertTrue(ivon_terminal.run(DockerRuntime(), "hello", args).ok)
                names = {t["name"] for t in generate.call_args.kwargs["tools"]}
                expected = coding if model == "kimi-k3" else coding - {"view_image"}
                self.assertEqual(names, expected | {"done", "web_fetch", "web_search"})
        runtime = DockerRuntime()
        runtime.project_tools = [Tool(name, "", {}, None) for name in coding | {"shell_run", "fs_read", "fs_write", "image_view"}]
        for platform_name, shown in (("linux", {"shell_run", "fs_read", "fs_write", "update_plan", "view_image"}), ("darwin", coding)):
            with patch.dict(os.environ, PROVIDER="fireworks", MODEL="kimi-k3"), patch("sys.platform", platform_name), \
                 patch("agent_loop.loop.generate", return_value=turn) as generate:
                self.assertTrue(ivon_terminal.run(runtime, "hello", args).ok)
                self.assertEqual({t["name"] for t in generate.call_args.kwargs["tools"]}, shown | {"done"})
        for name in coding:
            with self.assertRaises(embed.Refused):
                embed.check_allowed([name])

    def test_resume_refreshes_workspace_and_permissions(self):
        runtime = DockerRuntime()
        runtime.project_tools = []
        runtime.conversation["messages"] = [{"role": "system", "content": "Mimo on Linux, full access"}]
        reply = ModelTurn("Ivon", None, None, "completed")
        with patch("agent_loop.loop.generate", return_value=reply) as generate:
            ivon_terminal.run(runtime, "Explain access", SimpleNamespace(max_steps=1, nudge_steps=None))
        prompt = generate.call_args.kwargs["messages"][0]["content"]
        for value in ("Ivon", platform.system(), str(runtime.cwd), ivon_terminal.permissions(runtime)):
            self.assertIn(value, prompt)
        self.assertNotIn("Mimo", prompt)

    def test_concurrent_session_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            lock = Path(temp) / "lock"
            with session_lock(lock), self.assertRaisesRegex(ValueError, "already open"), session_lock(lock):
                pass
            with session_lock(lock):
                pass

    def test_home_can_be_trusted(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            with patch.dict(os.environ, {"XDG_CONFIG_HOME": str(home/".config")}):
                write_config(project_record(home), "trusted\n")
                self.assertTrue(choose_workspace(home, ask=False))

    def test_the_worker_loads_only_the_packages_of_this_installation(self):
        with tempfile.TemporaryDirectory() as folder:
            command = project_tools(Path(folder), Path(folder), Path(folder), ()).command
        command = command[command.index("--") + 1:]
        start = command.index("-c") + 1
        command[start] = ("import sys; print([p for p in sys.path if p.endswith('-packages')])\n"  # such as Debian's
                          + command[start].replace("serve(sys.argv[1])", "import PIL; print(PIL.__file__)"))
        done = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stdout.splitlines()), (0, ["[]", PIL.__file__]), done.stderr)

    def test_a_command_may_stay_silent_for_ten_minutes(self):
        clock, ends = [0.0], 600

        def request(method, params, timeout=None):
            if method != "process/read":
                return {}
            clock[0] = min(clock[0] + params["waitMs"] / 1000 + 0.001, max(clock[0], ends))
            return {"nextSeq": 1, "chunks": [], "closed": clock[0] >= ends, "exitCode": 0 if clock[0] >= ends else None}
        time_now = SimpleNamespace(monotonic=lambda: clock[0])
        commands = coding.Commands(SimpleNamespace(cwd=Path.cwd(), _env=lambda _: {}))
        commands.server, commands.shell = SimpleNamespace(request=request), "/bin/sh"
        poll = Tool("write_stdin", "", {}, commands.write_stdin)
        for tool in (poll, ivon_terminal.stoppable(poll, lambda: False)):
            clock[0], polls = 0.0, []

            def generate(messages, **_):
                last = messages[-1].get("output") or ""
                polls.append(last)
                session = next(iter(commands.cursors), 0)
                call = (("exec_command", {"cmd": "make"}) if len(polls) == 1 else ("done", {"answer": "built"}) if "exited" in last
                        else ("write_stdin", {"session_id": session}))
                return ModelTurn(None, [ToolCall(str(len(polls)), call[0], json.dumps(call[1]))], None, "completed")
            with patch.object(coding, "time", time_now), patch.object(ivon_terminal, "time", time_now), \
                    patch.object(loop, "generate", side_effect=generate), redirect_stderr(io.StringIO()):
                done = loop.agent_loop("build", None, builtins=False, verbose=False,
                                       extra_tools=[Tool("exec_command", "", {}, commands.exec_command), tool])
            self.assertEqual((done.stop_reason, done.answer), ("done", "built"))
            self.assertGreater(clock[0], 599)

    @unittest.skipIf(os.name == "nt", "needs a POSIX shell")
    def test_a_poll_ends_with_its_command_and_with_the_turn(self):
        with tempfile.TemporaryDirectory() as scratch:
            runtime, stopped = Workspace(scratch), threading.Event()
            tools = {tool.name: tool.execute for tool in coding.coding_tools(runtime)}
            poll = ivon_terminal.stoppable(Tool("write_stdin", "", {}, tools["write_stdin"]), stopped.is_set).execute
            try:
                for command, stop_after, expected in (("sleep 1.5; echo built; exit 3", None, "Process exited with code 3\nOutput:\nbuilt\n"),
                                                      ("sleep 60", 0.3, "Process running with session ID")):
                    session = tools["exec_command"](cmd=command, yield_time_ms=250).metadata["session_id"]
                    began = time.monotonic()
                    if stop_after:
                        threading.Timer(stop_after, stopped.set).start()
                    self.assertIn(expected, poll(session_id=session).output)
                    self.assertLess(time.monotonic() - began, 5)
            finally:
                runtime.teardown()

    @unittest.skipUnless(os.getenv("IVON_TEST_NATIVE_ROOT"), "set IVON_TEST_NATIVE_ROOT to a non-temporary parent")
    def test_a_shell_command_has_no_network(self):
        with tempfile.TemporaryDirectory(dir=os.environ["IVON_TEST_NATIVE_ROOT"]) as temp, socket.create_server(("127.0.0.1", 0)) as listener:
            project, scratch, private = (Path(temp) / name for name in ("project", "scratch", "private"))
            for directory in (project, scratch, private):
                directory.mkdir()
            (project / "call.py").write_text(f"import socket\ntry:\n    socket.create_connection(('127.0.0.1', {listener.getsockname()[1]}), 5)\n"
                                             "    print('connected')\nexcept OSError:\n    print('refused')\n")
            server = project_tools(project, scratch, private, [private])
            try:
                server.start()
                result = server.call_tool("shell_run", {"command": f'"{os.path.realpath(sys.executable)}" -I call.py'})["structuredContent"]
                self.assertIn("refused", result["output"], result)
            finally:
                server.close()

    def test_the_runner_opens_a_folder_only_when_the_user_may(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, XDG_CONFIG_HOME=temp + "/config"):
            for name in ("", temp + "/missing"):
                with self.assertRaisesRegex(ValueError, "workspace folder"):
                    runner_workspace(name)
            self.assertTrue(callable(runner_workspace(temp)))
            write_config(project_record(Path(temp)), "isolated\n")
            with self.assertRaisesRegex(ValueError, "untrusted"):
                runner_workspace(temp)
        with redirect_stderr(io.StringIO()) as said:
            self.assertEqual(embed.cli(["-p", "x", "--cwd", tempfile.gettempdir(), "--provider", "qwen", "--qwen-base-url", "http://127.0.0.1:1/v1"]), 2)
        self.assertIn("ivon runner", said.getvalue())

    @unittest.skipUnless(os.getenv("IVON_TEST_NATIVE_ROOT"), "set IVON_TEST_NATIVE_ROOT to a non-temporary parent")
    def test_the_runner_has_the_same_tools_as_a_normal_run(self):
        """`ivon -p` and `ivon runner -p --cwd` in one folder: equal tools, and the runner's really write there."""
        with tempfile.TemporaryDirectory(dir=os.environ["IVON_TEST_NATIVE_ROOT"]) as temp:
            project = Path(temp) / "project"
            project.mkdir()
            offered = []
            def generate(**kwargs):
                offered.append({t["name"] for t in kwargs["tools"]})
                if len(offered) == 2:
                    return ModelTurn(None, [ToolCall("1", "fs_write" if "fs_write" in offered[1] else "apply_patch", json.dumps(
                        {"path": "a.txt", "content": "hello"} if "fs_write" in offered[1] else
                        {"input": "*** Begin Patch\n*** Add File: a.txt\n+hello\n*** End Patch"}))], None, "completed")
                return ModelTurn(None, [ToolCall("2", "done", '{"answer": "ok", "completed": true}')], None, "completed")
            settings = {"XDG_CONFIG_HOME": temp + "/config", "XDG_STATE_HOME": temp + "/state", "PROVIDER": "qwen", "MODEL": "qwen4",
                        "QWEN_BASE_URL": "http://127.0.0.1:1/v1"}
            with patch.dict(os.environ, settings), patch("agent_loop.loop.generate", side_effect=generate), \
                 redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(main(["-p", "x", "--cwd", str(project)]), 0)
                self.assertEqual(main(["runner", "-p", "x", "--cwd", str(project)]), 0)
            normal, runner = offered[0], offered[1]
            self.assertEqual(runner - {embed.SavedResults.name}, normal)
            self.assertLessEqual({"web_search", "web_fetch", "preview_site", "update_plan"}, runner)
            self.assertEqual((project / "a.txt").read_text().strip(), "hello")
            self.assertFalse(list((Path(temp) / "state/ivon").glob("runner-*")))

    @unittest.skipUnless(os.getenv("IVON_TEST_NATIVE_ROOT"), "set IVON_TEST_NATIVE_ROOT to a non-temporary parent")
    def test_packaged_sandbox_project_access(self):
        with tempfile.TemporaryDirectory(dir=os.environ["IVON_TEST_NATIVE_ROOT"]) as temp:
            root = Path(temp)
            project, scratch = root / "project", root / "scratch"
            cfg = project / ".private"
            for directory in (project, cfg, scratch):
                directory.mkdir()
            outside = root / "outside"
            outside.write_text("keep")
            with patch.dict(os.environ, {"IVON_TEST_SECRET": "must-not-reach-tools"}):
                server = project_tools(project, scratch, cfg, [cfg])
                try:
                    server.start()
                    def call(name, **kwargs):
                        return server.call_tool(name, kwargs)["structuredContent"]

                    def shell(command):
                        name, key = ("shell_run", "command") if sys.platform == "linux" else ("exec_command", "cmd")
                        return call(name, **{key: command})

                    if sys.platform != "linux":  # Codex's command server cannot run in its own Linux sandbox
                        add = "*** Begin Patch\n*** Add File: a.txt\n+Hello\n*** End Patch"
                        self.assertIn("A a.txt", call("apply_patch", input=add)["output"])
                        self.assertFalse(call("apply_patch", input=add.replace("a.txt", "../outside"))["ok"])
                        bad = "*** Begin Patch\n*** Update File: a.txt\n@@\n-oops\n+World\n*** End Patch"
                        self.assertFalse(call("apply_patch", input=bad)["ok"])
                        self.assertTrue(call("apply_patch", input=bad.replace("oops", "Hello"))["ok"])
                        self.assertIn("World", call("exec_command", cmd="cat a.txt")["output"])
                        running = call("exec_command", cmd="read value; echo got:$value", tty=True, yield_time_ms=250)
                        session = running["metadata"]["session_id"]
                        result = call("write_stdin", session_id=session, chars="hi\n", yield_time_ms=5000)
                        self.assertIn("got:hi", result["output"])
                        self.assertEqual(result["metadata"]["exit_code"], 0)
                        self.assertFalse(call("write_stdin", session_id=session)["ok"])

                    self.assertFalse(shell("echo denied > ../outside")["ok"])
                    self.assertEqual(outside.read_text(), "keep")
                    failed = shell("echo changed > scene.js && exit 1")
                    self.assertFalse(failed["ok"])
                    self.assertEqual(failed["metadata"]["changed_files"], ["scene.js"])
                    large = shell("printf '%030000d needle' 1")
                    ref = large["output"].split("Saved to ")[1].split("]")[0]
                    self.assertIn("needle", call("search_result", ref=ref, query="needle")["output"])
                    self.assertFalse(call("search_result", ref=str(outside), query="keep")["ok"])

                    Image.new("RGB", (16, 16), "blue").save(project / "shot.png")
                    image = call("view_image", path="shot.png")
                    self.assertEqual(image["metadata"]["attachments"][-1]["type"], "input_image")
                    plan = [{"step": "inspect", "status": "in_progress"}]
                    self.assertTrue(call("update_plan", plan=plan)["ok"])
                    self.assertFalse(call("update_plan", plan=plan * 2)["ok"])

                    result = server.call_tool("fs_write", {"path": "proof.txt", "content": "safe"})
                    self.assertTrue(result["structuredContent"]["ok"])
                    self.assertEqual((project / "proof.txt").read_text(), "safe")
                    command = (f'test ! -t 0 && ! read -r line && test -z "$IVON_TEST_SECRET" && test ! -r "{outside}" '
                               f'&& test ! -r "{cfg}/config.toml" && ! touch "{outside}"')
                    result = server.call_tool("shell_run", {"command": command})
                    self.assertTrue(result["structuredContent"]["ok"], result)
                finally:
                    server.close()
