# AI_OWNED
"""Host-side tests. Run with python -m unittest tests.test_ivon_cli."""
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from unittest.mock import patch

from agent_loop import ivon_account
from agent_loop.ivon_account import httpx
from ivon.cli import choose_workspace, main, project_record
from launcher.main import Session


class IvonCliTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        self.project = base / "project"
        self.project.mkdir()
        contexts = ExitStack()
        self.addCleanup(contexts.close)
        contexts.enter_context(patch.dict(os.environ, {"XDG_CONFIG_HOME": str(base / "config")}))
        for name in ("QWEN_BASE_URL", "QWEN_API_KEY", "IVON_API_URL", "PROVIDER", "MODEL"):
            os.environ.pop(name, None)
        contexts.enter_context(patch("ivon.cli.version", return_value="0.1.0"))
        contexts.enter_context(redirect_stderr(io.StringIO()))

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

    def test_explicit_print_workspace_does_not_persist_or_override_trust(self):
        with patch("ivon.native.run", return_value=0) as run:
            args = ["--cwd", str(self.project), "-p", "inspect", "--provider", "openai"]
            self.assertEqual(main(args), 0)
            self.assertEqual(run.call_args.args[0], self.project.resolve())
            self.assertFalse(project_record(self.project).exists())
            for bad in ("", str(self.project / "absent")):
                with self.assertRaises(SystemExit):
                    main(["--cwd", bad, "-p", "inspect"])
            with patch("sys.stdin", io.StringIO("no\n")):
                choose_workspace(self.project, ask=True, reconsider=True)
            with self.assertRaises(SystemExit):
                main(args)
            run.assert_called_once()

    def test_an_unattended_job_keeps_to_the_chosen_server(self):
        job = ["--cwd", str(self.project), "-p", "inspect", "--provider", "qwen"]
        for env, said in (({"QWEN_BASE_URL": ""}, "QWEN_BASE_URL is empty"), ({"QWEN_BASE_URL": "box"}, "QWEN_BASE_URL needs"), ({}, "not signed in")):
            with self.subTest(env), patch.dict(os.environ, env), patch("ivon.native.run", return_value=0) as run, \
                 redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main(job), 1)
                run.assert_not_called()
                self.assertIn(said, err.getvalue())

    def test_saved_settings_and_piped_headless_run(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(["config", "--provider", "qwen", "--model", "test-model"]), 0)
        with patch("sys.stdin", io.StringIO("inspect\n")), self.assertRaises(SystemExit) as error:
            main(["-p", "--output-format", "json", "--max-steps", "4"])
        self.assertEqual(error.exception.code, 2)
        ivon_account.save("ivon_token", "a@b.c")
        with patch("ivon.cli.choose_workspace", return_value=True), patch("ivon.native.run", return_value=7) as run:
            with patch("sys.stdin", io.StringIO("inspect\n")):
                self.assertEqual(main(["-p", "--output-format", "json", "--max-steps", "4"]), 7)
        args = run.call_args.args[1]
        self.assertEqual((args.prompt, args.output_format, args.max_steps), ("inspect\n", "json", 4))
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["config"]), 0)
        self.assertEqual(json.loads(output.getvalue()), {"PROVIDER": "qwen", "MODEL": "test-model"})

    def backend(self, polls):
        """The ivon backend's device flow: each poll answers with the next (status, body)."""
        seen = []

        def answer(request):
            seen.append((request.method, request.url.path, dict(request.url.params)))
            if request.url.path == "/cli/auth/device/start":
                return httpx.Response(200, json={"device_code": "device", "user_code": "ABCD-EFGH", "interval": 3, "expires_in": 600,
                                                 "verification_uri_complete": "https://ivon.ai/cli-auth?user_code=ABCD-EFGH"})
            status, body = polls.pop(0)
            return httpx.Response(status, json=body)

        return httpx.Client(transport=httpx.MockTransport(answer)), seen

    def test_sign_in_waits_for_the_browser_and_saves_a_private_token(self):
        http, seen = self.backend([(428, {"error": "authorization_pending"}), (200, {"api_token": "ivon_secret", "email": "a@b.c"})])
        said, opened, waits = [], [], []
        account = ivon_account.sign_in(said.append, opened.append, waits.append, http)
        self.assertEqual(account, {"api_token": "ivon_secret", "email": "a@b.c", "api_url": ivon_account.API_URL})
        self.assertEqual(opened, ["https://ivon.ai/cli-auth?user_code=ABCD-EFGH"])
        self.assertEqual(waits, [3, 3])
        self.assertEqual(seen[1:], [("GET", "/cli/auth/device/poll", {"device_code": "device"})] * 2)
        screen = "\n".join(said)
        self.assertIn("ABCD-EFGH", screen)
        self.assertIn("Signed in as a@b.c.", screen)
        self.assertNotIn("ivon_secret", screen)
        saved = ivon_account.saved_file()
        self.assertEqual((saved.stat().st_mode & 0o777, ivon_account.load()), (0o600, account))
        # The token is the Qwen key only at the gateway of the backend that issued it.
        env = {}
        ivon_account.connect(account, env)
        self.assertEqual(env, {"QWEN_BASE_URL": ivon_account.API_URL + "/v1", "QWEN_API_KEY": "ivon_secret"})
        self.assertEqual(ivon_account.active(env), "a@b.c")
        self.assertEqual(ivon_account.active({"QWEN_BASE_URL": "http://box:9000/v1"}), "")
        self.assertIsNone(ivon_account.load({"IVON_API_URL": "https://elsewhere.example"}))

    def test_sign_in_that_cannot_finish_saves_nothing(self):
        for polls, message in (([(403, {"error": "denied"})], "declined"), ([(403, {"error": "expired"})], "expired"),
                               ([(200, {"api_token": "not-a-token"})] * 2 + [(403, {"error": "already_consumed"})], "could not be completed")):
            http, _ = self.backend(polls)
            with self.assertRaisesRegex(OSError, message):
                ivon_account.sign_in(lambda _: None, lambda _: None, lambda _: None, http)
        down = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(500)))
        with self.assertRaisesRegex(OSError, "could not start"):
            ivon_account.sign_in(lambda _: None, lambda _: None, lambda _: None, down)
        self.assertIsNone(ivon_account.load())
        for url in ("http://example.org", "https://user:pw@example.org", "ftp://localhost"):
            with self.assertRaises(ValueError):
                ivon_account.api_url({"IVON_API_URL": url})
        self.assertEqual(ivon_account.api_url({}), "https://api.ivon.ai")
        self.assertEqual(ivon_account.api_url({"IVON_API_URL": "http://127.0.0.1:8765/"}), "http://127.0.0.1:8765")

    def test_the_model_service_needs_an_account_and_a_named_server_does_not(self):
        class Terminal(io.StringIO):
            def isatty(self):
                return True

        def launch(arguments, account=None, stream=io.StringIO):
            seen = {}

            def run(folder, args):
                seen.update(url=os.environ.get("QWEN_BASE_URL"), key=os.environ.get("QWEN_API_KEY"))
                return 0

            with patch("ivon.cli.choose_workspace", return_value=True), patch("ivon.native.run", run), \
                    patch.object(ivon_account, "sign_in", side_effect=lambda: account or self.fail("asked to sign in")) as sign_in, \
                    patch.dict(os.environ), patch("sys.stdin", stream()), redirect_stderr(stream()), \
                    redirect_stdout(stream()) as output:
                code = main(arguments)
            return code, seen, sign_in.called, output.getvalue()

        gateway = ivon_account.API_URL + "/v1"
        code, seen, _, _ = launch(["-p", "hi"])  # scripts never open a browser
        self.assertEqual((code, seen), (1, {}))
        fresh = {"api_token": "ivon_new", "email": "a@b.c", "api_url": ivon_account.API_URL}
        self.assertEqual(launch([], fresh, Terminal)[1:3], ({"url": gateway, "key": "ivon_new"}, True))  # first launch signs in
        ivon_account.save("ivon_saved", "a@b.c")
        self.assertEqual(launch(["-p", "hi"])[:3], (0, {"url": gateway, "key": "ivon_saved"}, False))
        with patch.dict(os.environ, {"QWEN_BASE_URL": "http://box:9000/v1"}):
            self.assertEqual(launch(["-p", "hi"])[:3], (0, {"url": "http://box:9000/v1", "key": None}, False))
        with patch.object(ivon_account, "revoke", return_value=""):
            self.assertEqual(launch(["logout"])[3], "Signed out.\n")
            self.assertEqual(launch(["logout"])[3], "Not signed in.\n")
        self.assertEqual(launch(["-p", "hi", "--qwen-base-url", "http://box:9000/v1"])[:2], (0, {"url": "http://box:9000/v1", "key": None}))
        self.assertEqual(launch(["login"], fresh)[::2], (0, True))
        with self.assertRaises(SystemExit):
            main(["login", "-p", "hi"])

    def test_launcher_rejects_additional_mount_in_trusted_session(self):
        session = Session(self.project, {"ivon_project": str(self.project)}, None, None)
        with self.assertRaisesRegex(ValueError, "scoped"):
            session.dispatch({"op": "mount", "host_path": str(self.project.parent), "read_only": False})
        self.assertEqual(session.mounts, [])
