# AI_OWNED
"""Host-side tests. Run with python -m unittest tests.test_ivon_cli."""
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from ivon.cli import choose_workspace, main, project_record
from launcher.main import Session


class IvonCliTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        self.project = base / "project"
        self.project.mkdir()
        self.enterContext(patch.dict(os.environ, {"XDG_CONFIG_HOME": str(base / "config")}))
        self.enterContext(patch("ivon.cli.version", return_value="0.1.0"))
        self.enterContext(redirect_stderr(io.StringIO()))

    def test_unknown_pipe_never_grants_or_persists_trust(self):
        self.assertFalse(choose_workspace(self.project, ask=False))
        self.assertFalse(project_record(self.project).exists())

    def test_decision_is_for_this_directory_and_can_be_changed(self):
        def decide(answer):
            with patch("sys.stdin", io.StringIO(answer)):
                return choose_workspace(self.project, ask=True, reconsider=True)
        self.assertFalse(decide("no\n"))
        self.assertFalse(choose_workspace(self.project, ask=False))
        self.assertTrue(decide("yes\n"))
        self.assertTrue(choose_workspace(self.project.resolve(), ask=False))
        alias = self.project.with_name("alias")
        alias.symlink_to(self.project, target_is_directory=True)
        self.assertTrue(choose_workspace(alias, ask=False))
        previous = self.project.with_name("previous")
        self.project.rename(previous)
        self.project.mkdir()
        self.assertFalse(choose_workspace(self.project, ask=False))

    def test_saved_settings_and_piped_headless_run(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(["config", "--provider", "qwen", "--model", "test-model"]), 0)
        with patch("sys.stdin", io.StringIO("inspect\n")), self.assertRaises(SystemExit) as error:
            main(["-p", "--output-format", "json", "--max-steps", "4"])
        self.assertEqual(error.exception.code, 2)
        with patch("ivon.cli.choose_workspace", return_value=True), patch("ivon.native.run", return_value=7) as run:
            with patch("sys.stdin", io.StringIO("inspect\n")):
                self.assertEqual(main(["-p", "--output-format", "json", "--max-steps", "4"]), 7)
        args = run.call_args.args[1]
        self.assertEqual((args.prompt, args.output_format, args.max_steps), ("inspect\n", "json", 4))
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["config"]), 0)
        self.assertEqual(json.loads(output.getvalue()), {"PROVIDER": "qwen", "MODEL": "test-model"})

    def test_launcher_rejects_additional_mount_in_trusted_session(self):
        session = Session(self.project, {"ivon_project": str(self.project)}, None, None)
        with self.assertRaisesRegex(ValueError, "scoped"):
            session.dispatch({"op": "mount", "host_path": str(self.project.parent), "read_only": False})
        self.assertEqual(session.mounts, [])
