# AI_OWNED
"""Container-side checks for Ivon conversation and workspace behavior."""
from contextlib import ExitStack
import os
from pathlib import Path
import tempfile
import unittest

from agent_loop.ivon_display import compact_tokens, elapsed_compact, matching_commands
from agent_loop.runtime import DockerRuntime


class IvonRuntimeTests(unittest.TestCase):
    def test_codex_command_picker_and_status_formatting(self):
        self.assertEqual(matching_commands("/MO"), ["/model"])
        self.assertEqual(matching_commands("normal input"), [])
        self.assertEqual(matching_commands("/status argument"), [])
        self.assertEqual(matching_commands("/s"), ["/status"])
        self.assertEqual(matching_commands("/settings"), ["/settings"])
        self.assertEqual(elapsed_compact(3609), "1h 00m 09s")
        self.assertEqual(compact_tokens(12_300), "12.3K")
        self.assertEqual(compact_tokens(999_500), "1M")

    def test_disposable_chat_keeps_history_and_settings(self):
        rt = DockerRuntime()
        rt.conversation["settings"] = {"thinking": False}
        history = [{"role": "user", "content": "Remember this"}]
        rt.checkpoint(history, interactive=True)
        self.assertEqual(rt.conversation["messages"], history)
        self.assertTrue(rt.conversation["interactive"])
        self.assertEqual(rt.conversation["settings"], {"thinking": False})

    def test_snapshots_and_saved_tool_results_stay_in_the_scratch_workspace(self):
        with tempfile.TemporaryDirectory(dir="/work") as tmp, ExitStack() as cleanup:
            os.chmod(tmp, 0o777)
            root = Path(tmp)
            project = root / "mounted"
            project.mkdir(mode=0o777)
            scratch = root / "scratch"
            scratch.mkdir(mode=0o777)
            os.chmod(scratch, 0o777)
            with DockerRuntime(root=scratch) as rt:
                # Git writes as sandbox. Allow the fixture owner to clean up after the assertions.
                cleanup.callback(rt.run, "chmod -R a+rwX .git", cwd=str(scratch))
                rt.cwd = project
                rt._mounts = [{"container_path": str(project), "read_only": False}]
                # The actual mount identity is exercised by the Docker session integration.
                (project / "original").write_text("keep")
                saved = Path(rt.save_tool_result("captured"))
                self.assertEqual(saved.parent, scratch)
                self.assertEqual(saved.read_text(), "captured")
                self.assertTrue(rt.snapshot())
                rt.reset()
                self.assertEqual((project / "original").read_text(), "keep")
                self.assertFalse((project / ".git").exists())
