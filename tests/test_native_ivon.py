# AI_OWNED
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ivon.cli import choose_workspace, project_record, write_config
from ivon.native import project_tools, session_lock


class NativeIvonTests(unittest.TestCase):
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
                    result = server.call_tool("fs_write", {"path": "proof.txt", "content": "safe"})
                    self.assertTrue(result["structuredContent"]["ok"])
                    self.assertEqual((project / "proof.txt").read_text(), "safe")
                    command = (f'test ! -t 0 && ! read -r line && test -z "$IVON_TEST_SECRET" && test ! -r "{outside}" '
                               f'&& test ! -r "{cfg}/config.toml" && ! touch "{outside}"')
                    result = server.call_tool("shell_run", {"command": command})
                    self.assertTrue(result["structuredContent"]["ok"], result)
                finally:
                    server.close()
