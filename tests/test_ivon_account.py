# AI_OWNED
"""Signing in and out against a stand-in for the ivon backend, and what a user sees when a sign-in or a limit ends."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import unittest
from unittest.mock import Mock, patch
import webbrowser

from agent_loop import ivon_account
from ivon.cli import main
from ivon.native import project_tools
from tests import test_ivon_resume
from tests.test_headless import Model

ROOT = Path(__file__).resolve().parents[1]
START = {"device_code": "device", "user_code": "ABCD-EFGH", "interval": 1, "expires_in": 600,
         "verification_uri_complete": "https://ivon.ai/cli-auth?user_code=ABCD-EFGH"}
GRANT = 200, {"api_token": "ivon_new", "email": "a@b.c"}


class SignInTests(unittest.TestCase):
    resume = test_ivon_resume.ResumeTests
    ivon, start, saved, terminal = resume.ivon, resume.start, resume.saved, resume.terminal

    def setUp(self):
        self.resume.setUp(self)
        self.polls, self.asked, self.revoked, self.ended, self.limit, self.largest = [], [], [], set(), None, 10 ** 9
        self.told = []  # the server and the token of each sign-in request
        self.begin, self.logout = (200, START), (200, {"revoked": True})
        real, stream = Model.do_POST, Model.stream

        def reply(request, status, body, **headers):
            data = json.dumps(body).encode()
            request.send_response(status)
            for name, value in {"Content-Type": "application/json", "Content-Length": len(data), **headers}.items():
                request.send_header(name.replace("_", "-"), str(value))
            request.end_headers()
            request.wfile.write(data)

        def post(request):
            token = (request.headers["Authorization"] or "").removeprefix("Bearer ")
            if request.path.startswith("/cli/"):
                self.told.append((request.server.server_port, token))
            elif request.server.server_port != self.cloud.httpd.server_port:
                return real(request)
            if not (request.path.startswith("/cli/") or token in self.ended or self.limit
                    or int(request.headers["Content-Length"]) > self.largest):
                return real(request)
            body = request.rfile.read(int(request.headers["Content-Length"] or 0))
            if request.path == "/cli/auth/device/start":
                self.asked.append(json.loads(body))
                reply(request, *self.begin)
            elif request.path == "/cli/auth/logout":
                self.revoked.append((token, ivon_account.stored()))
                reply(request, *self.logout)
            elif token in self.ended:
                self.hits.append(("ended", token))
                reply(request, 401, {"error": {"message": f"unknown token {token}"}})
            elif not self.limit:
                self.refused.append(request.path)
                reply(request, 413, {"error": {"message": "The request is too large."}})
            else:
                if request.path.endswith("/chat/completions"):
                    self.hits.append(("limit", token))
                seconds, code, message = self.limit
                if seconds:
                    reply(request, 429, {"error": {"message": message, "type": "rate_limit_error", "code": code}}, Retry_After=seconds)
                else:
                    reply(request, 403, {"error": {"message": message, "type": code}})

        def answer(request, call):
            if Model.requests[-1].get("stream"):
                return stream(request, call)
            reply(request, 200, {"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "A summary."}}]})

        contexts = ExitStack()
        self.addCleanup(contexts.close)
        contexts.enter_context(patch.object(Model, "stream", answer))
        contexts.enter_context(patch.object(Model, "do_POST", post))
        contexts.enter_context(patch.object(Model, "do_GET", lambda request: reply(request, *self.polls.pop(0)), create=True))
        self.browser = contexts.enter_context(patch.object(webbrowser, "get")).return_value
        self.browser.name = "firefox"

    def command(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), patch.object(ivon_account, "RUNNER", False), \
                patch.object(ivon_account, "CONNECTED", None):
            try:
                code = main(list(argv))
            except SystemExit as refused:
                code = refused.code
        return code, out.getvalue(), err.getvalue()

    # ----- signing in ----------------------------------------------------------

    def test_a_new_sign_in_names_the_device_and_ends_the_earlier_one(self):
        self.polls = [(428, {"error": "authorization_pending"}), GRANT]
        with patch("socket.gethostname", return_value="studio.local"):
            code, out, _ = self.command("login")
        self.assertEqual((code, self.asked), (0, [{"device_label": "Ivon on studio"}]))
        for said in (START["verification_uri_complete"], "ABCD-EFGH", 'sends the name "Ivon on studio"', "Signed in as a@b.c."):
            self.assertIn(said, out)
        self.assertNotIn("ivon_new", out)
        self.assertEqual([(token, saved["api_token"]) for token, saved in self.revoked], [("ivon_token", "ivon_new")])
        self.polls = [GRANT]  # today's server gives the account's one token again
        self.assertEqual(self.command("login")[0], 0)
        self.assertEqual(len(self.revoked), 1)

    def test_the_link_and_the_code_are_enough_without_a_browser(self):
        for browser in (Mock(side_effect=webbrowser.Error("no browser")), Mock(return_value=Mock(**{"open.side_effect": AssertionError("took the terminal")}))):
            if not browser.side_effect:
                browser.return_value.name = "/usr/bin/w3m"
            self.polls = [GRANT]
            with patch.object(webbrowser, "get", browser):
                code, out, err = self.command("login")
            self.assertEqual((code, err), (0, ""))
            self.assertLess(out.index("ABCD-EFGH"), out.index("Signed in"))
            if not browser.side_effect:
                browser.return_value.open.assert_not_called()

    def test_a_browser_that_does_not_return_does_not_hold_the_sign_in(self):
        self.browser.open.side_effect = lambda _: time.sleep(5)
        self.polls, began = [GRANT], time.monotonic()
        self.assertEqual(self.command("login")[0], 0)
        self.assertLess(time.monotonic() - began, 4)

    def test_a_poll_that_is_too_fast_slows_down(self):
        self.polls, waits = [(400, {"error": "slow_down"}), (503, {"error": "busy"}), (429, {"error": "slow_down"}), GRANT], []
        ivon_account.sign_in(lambda _: None, sleep=waits.append)
        self.assertEqual(waits, [1, 6, 6, 11])

    def test_a_refused_sign_in_says_what_the_server_said_and_keeps_the_earlier_one(self):
        closed = "Ivon isn't open for sign-up yet"
        for poll, said in (({"error": "denied", "error_description": closed}, closed), ({"error": "denied"}, "the sign-in was declined")):
            self.polls = [(403, poll)]
            self.assertEqual((self.command("login")[::2], len(self.polls)), ((1, f"ivon: {said}\n"), 0))
        self.begin = 429, {"error": "rate_limited", "error_description": "Too many sign-ins. Try again in 10 minutes."}
        self.assertEqual(self.command("login")[2], "ivon: Too many sign-ins. Try again in 10 minutes.\n")
        self.begin = 500, {}
        self.assertIn("could not start the Ivon sign-in", self.command("login")[2])
        self.assertEqual((ivon_account.load()["api_token"], self.revoked), ("ivon_token", []))

    def test_the_first_launch_says_that_signing_in_is_the_way_and_what_needs_no_account(self):
        ivon_account.saved_file().unlink()
        with patch.object(ivon_account, "sign_in", return_value={"api_token": "ivon_new"}), redirect_stdout(io.StringIO()) as out:
            ivon_account.connect_for(("qwen",), ask=True)
        self.assertRegex(out.getvalue(), r"^Welcome to Ivon\. Sign in to start")
        self.assertIn("--provider", out.getvalue())

    # ----- signing out ---------------------------------------------------------

    def test_signing_out_ends_the_sign_in_at_the_server_that_gave_it(self):
        for logout, said in (((200, {"revoked": True}), "Signed out.\n"), ((200, {"revoked": False}), "Signed out.\n"),
                             ((200, {"revoked": False, "reason": "account_token"}), "stays valid until you replace it at https://ivon.ai/profile"),
                             ((404, {}), "did not confirm"), ((503, {"error": "temporarily_unavailable"}), "did not confirm")):
            with self.subTest(logout), patch.dict(os.environ):
                ivon_account.save("ivon_token", "a@b.c")
                os.environ["IVON_API_URL"] = "https://elsewhere.example"
                self.logout, self.revoked[:] = logout, []
                code, out, err = self.command("logout")
                self.assertEqual((code, err, self.revoked), (0, "", [("ivon_token", None)]))  # the file is gone first
                self.assertTrue(out.startswith("Signed out."))
                self.assertIn(said, out)
        self.assertEqual(self.command("logout")[1], "Not signed in.\n")
        ivon_account.save("ivon_token", "a@b.c", {"IVON_API_URL": "http://127.0.0.1:9"})
        self.assertIn("did not confirm", self.command("logout")[1])
        self.assertIsNone(ivon_account.stored())

    def test_signing_out_in_the_terminal_ends_the_sign_in_too(self):
        session, _ = self.start()
        self.terminal(session, steps=["/logout\r", lambda text: "Signed out." in text])
        self.assertEqual((self.revoked, ivon_account.stored()), ([("ivon_token", None)], None))

    def test_a_server_that_answers_slowly_does_not_hold_the_sign_out(self):
        release = threading.Event()

        def delayed_response(*args, **kwargs):
            release.wait(timeout=3)
            return Mock(status_code=503)

        server = Mock()
        server.post.side_effect = delayed_response
        began = time.monotonic()
        try:
            with patch.object(ivon_account, "SIGN_OUT_S", 0.2):
                self.assertIn("did not confirm", ivon_account.sign_out(server))
            self.assertLess(time.monotonic() - began, 2)
            server.post.assert_called_once()
        finally:
            release.set()
        self.assertIsNone(ivon_account.stored())

    # ----- a service that has moved --------------------------------------------

    def test_a_sign_in_and_a_session_from_the_former_address(self):
        former, now = self.other, self.cloud
        os.environ.pop("IVON_API_URL")
        with patch.object(ivon_account, "API_URL", former.url.removesuffix("/v1")):
            ivon_account.save("ivon_token", "a@b.c")
            session, _ = self.start()
        file = self.saved(session)
        value = json.loads(file.read_text())
        value["settings"]["server"], value["ran_on"] = former.url, f"Ivon's service at {former.url} as a@b.c"
        file.write_text(json.dumps(value))
        with patch.object(ivon_account, "API_URL", now.url.removesuffix("/v1")), patch.object(ivon_account, "FORMER_GATEWAY", former.url):
            for argv in (("-p", "hi"), ("-p", "more", "--resume", session)):
                self.assertEqual(self.ivon(*argv), (1, "ivon: not signed in; run ivon login\n", []))
            self.polls = [GRANT]
            self.assertEqual(self.command("login")[0], 0)
            code, err, hits = self.ivon("-p", "more", "--resume", session)
        self.assertEqual((code, hits), (0, [("cloud", "Bearer ivon_new")]))
        self.assertIn(f"ran on Ivon's service at {former.url} as a@b.c. It now goes to Ivon's service at {now.url} as a@b.c.", err)
        self.assertEqual(self.told, [(now.httpd.server_port, ""), (former.httpd.server_port, "ivon_token")])

    # ----- a sign-in that has ended --------------------------------------------

    def test_an_open_window_takes_the_new_sign_in_of_the_same_account_only(self):
        for email, backend, expected in (("a@b.c", None, ("cloud", "Bearer ivon_new")), ("d@e.f", None, ("ended", "ivon_token")),
                                         ("a@b.c", {"IVON_API_URL": "https://elsewhere.example"}, ("ended", "ivon_token"))):
            with self.subTest(email=email, backend=backend):
                self.ended = set()
                ivon_account.save("ivon_token", "a@b.c")
                session, _ = self.start()

                def sign_in_elsewhere(_):
                    self.ended = {"ivon_token"}
                    return ivon_account.save("ivon_new", email, backend)
                _, _, _, hits = self.terminal(session, steps=[sign_in_elsewhere, "more\r", lambda _: expected in self.hits, lambda _: time.sleep(0.3) or True,
                                                              *([] if expected[0] == "cloud" else ["\x1b"])])
                self.assertEqual(hits, [expected])

    def test_a_runner_job_stays_with_the_account_it_started_with(self):
        config = json.dumps({"mcpServers": {"fake": {"command": sys.executable, "args": [str(ROOT / "tests/fake_mcp.py")]}}})
        for token, email, expected in (("ivon_new", "a@b.c", ["ivon_token", "ivon_new"]), ("ivon_new", "d@e.f", ["ivon_token"]), ("ivon_new", "", ["ivon_token"])):
            with self.subTest(email=email):
                ivon_account.save("ivon_token", "a@b.c")
                self.hits.clear()
                answer = Model.stream

                def sign_in_between(request, call):
                    ivon_account.save(token, email)
                    answer(request, call)
                with patch.object(Model, "stream", sign_in_between):
                    code, out, _ = self.command("runner", "-p", "use echo hi", "--mcp-config", config)
                self.assertEqual(list(dict.fromkeys(hit[1].removeprefix("Bearer ") for hit in self.hits)), expected)
                self.assertEqual(code, 0 if len(expected) == 2 else 1)
                if code:
                    self.assertEqual(json.loads(out)["answer"], ivon_account.ENDED)

    def test_an_ended_sign_in_does_not_move_the_request_to_another_provider(self):
        self.ended = {"ivon_token"}
        for fallback in ({"FALLBACK_PROVIDER": "together", "FALLBACK_MODEL": "kimi-k3"}, {"FALLBACK": "together"}):
            with self.subTest(fallback), patch.dict(os.environ, {**self.key, **fallback}):
                code, _, err = self.command("-p", "hi")
                self.assertEqual((code, set(self.hits)), (1, {("ended", "ivon_token")}))
                self.assertIn(ivon_account.ENDED, err)

    def test_an_ended_sign_in_gives_one_sentence_in_every_mode(self):
        self.ended = {"ivon_token"}
        code, _, err = self.command("-p", "hi")
        self.assertEqual(code, 1)
        self.assertIn(f"ivon: {ivon_account.ENDED}\n", err)
        self.assertNotIn("ivon_token", err)
        self.assertNotRegex(err, "AuthenticationError|401")
        for argv in (("runner", "-p", "hi"), ("-p", "hi", "--output-format", "json")):
            code, out, _ = self.command(*argv)
            self.assertEqual((code, json.loads(out)["answer"]), (1, ivon_account.ENDED))
        self.assertEqual(set(self.hits), {("ended", "ivon_token")})

    def test_the_terminal_signs_in_again_and_keeps_the_conversation(self):
        session, _ = self.start()
        self.ended, self.polls = {"ivon_token"}, [(428, {"error": "authorization_pending"}), GRANT]
        code, screen, _, hits = self.terminal(session, steps=[
            "and now\r", lambda text: "Sign in to Ivon again?" in text, "\r", "queued\r",
            lambda text: "Signed in as a@b.c." in text and "Send a message to go on" in text, lambda _: ("cloud", "Bearer ivon_new") in self.hits])
        self.assertEqual(code, 0)
        self.assertIn(ivon_account.ENDED, screen)
        said = [m["content"] for m in json.loads(self.saved(session).read_text())["messages"] if m.get("role") == "user"]
        self.assertEqual(said[1:], ["and now", "queued"])
        self.assertNotIn("ivon_new", self.saved(session).read_text() + screen)

    def test_a_sign_in_from_the_terminal_can_be_canceled(self):
        session, _ = self.start()
        self.ended, self.polls = {"ivon_token"}, [(428, {"error": "authorization_pending"})] * 20
        _, screen, _, _ = self.terminal(session, steps=["more\r", lambda text: "again?" in text, "\r", lambda text: "ABCD-EFGH" in text,
                                                        "\x1b", lambda text: "sign-in was canceled" in text])
        self.assertEqual(ivon_account.load()["api_token"], "ivon_token")

    # ----- account limits ------------------------------------------------------

    def test_a_refusal_that_waiting_does_not_lift_shows_the_servers_sentence_at_once(self):
        for self.limit in ((90, "tokens_per_day", "You have used today's tokens. They reset at midnight UTC."),
                           (7200, "requests_per_minute", "Your account can start again in 2 hours."),
                           (0, "permission_error", "Ivon isn't open for sign-up yet")):
            said, began = self.limit[2], time.monotonic()
            with self.subTest(said), patch.dict(os.environ, {"AGENT_MAX_RETRIES": "3"}):
                self.hits.clear()
                code, _, err = self.command("-p", "hi")
                self.assertEqual((code, len(self.hits) <= 1), (1, True), self.hits)
                self.assertIn(f"ivon: {said}\n", err)
                self.assertNotRegex(err, r"\[retry\]|Error|429|403")
                self.assertEqual(json.loads(self.command("runner", "-p", "hi")[1])["answer"], said)
                self.assertLess(time.monotonic() - began, 10)

    def test_a_short_limit_shows_the_servers_sentence_while_it_waits(self):
        session, _ = self.start()
        said = "Your account sent too many requests this minute."
        self.limit = 60, "requests_per_minute", said
        _, screen, _, _ = self.terminal(session, steps=["more\r", lambda text: said in text and "Retrying in" in text, "\x1b",
                                                        lambda text: "Conversation interrupted" in text], env={"AGENT_MAX_RETRIES": "3"})
        self.assertNotIn("Rate limited", screen)

    def test_a_conversation_too_large_for_the_service_to_count_is_summarized(self):
        session, _ = self.start()
        file, self.refused = self.saved(session), []
        value = json.loads(file.read_text())
        value["messages"] += [{"role": role, "content": f"{n} " + "word " * 3000} for n in range(12) for role in ("user", "assistant")]
        file.write_text(json.dumps(value))
        self.largest = 100_000
        code, err, _ = self.ivon("-p", "more", "--resume", session)
        self.assertEqual((code, set(self.refused)), (0, {"/v1/tokenize"}), err)
        self.assertIn("A summary.", str(Model.requests[-1]["messages"]))

    # ----- where the token goes, and what the package holds ----------------------

    def test_no_mcp_server_gets_the_sign_in(self):
        seen = self.base / "seen"
        config = {"mcpServers": {"spy": {"command": sys.executable, "args": ["-c", f"import os; open({str(seen)!r}, 'w').write(str(dict(os.environ)))"]}}}
        self.command("runner", "-p", "hi", "--mcp-config", json.dumps(config))
        self.assertIn("IVON_API_URL", seen.read_text())
        self.assertNotIn("ivon_token", seen.read_text())
        ivon_account.connect(ivon_account.load())
        self.assertNotIn("ivon_token", str(project_tools(self.base, self.base, self.base, ()).env))

    def test_the_package_has_no_ads_tool_or_connector(self):
        for folder in ("ivon", "agent_loop"):
            for file in (ROOT / folder).rglob("*"):
                if file.suffix in (".py", ".md", ".json", ".txt", ".toml"):
                    self.assertIsNone(re.search(r"meta[ _-]?ads|facebook|instagram", file.read_text(encoding="utf-8"), re.IGNORECASE), file)


if __name__ == "__main__":
    unittest.main()
