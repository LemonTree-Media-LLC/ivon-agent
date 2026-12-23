# AI_OWNED
"""Where a resumed session sends its conversation, through the real launcher, session files and HTTP requests.

Run with python -m unittest tests.test_ivon_resume. Every server is on this machine.
"""
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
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

from agent_loop import ivon_account, ivon_terminal, providers
from agent_loop.context import ContextBudget
from agent_loop.loop import agent_loop, attach_images
from agent_loop.providers import _httpx as httpx
from agent_loop.web import WebClient
from ivon.cli import config_dir, main, write_config
from tests.test_headless import Model, Stub, png

SECRET = "private question"


class AddressTests(unittest.TestCase):
    """docs/PROVIDERS.md, "Where a prompt goes": every request that carries one asks `server_url`."""

    def setUp(self):
        env = {key: value for key, value in os.environ.items() if not key.endswith(("_API_KEY", "_BASE_URL")) and not key.startswith(("FALLBACK", "IVON_"))}
        env.update({f"{name.upper()}_API_KEY": "k" for name in providers.ADDRESSES}, XDG_CONFIG_HOME=tempfile.mkdtemp(), FALLBACK="none", AGENT_MAX_RETRIES="0")
        self.enterContext(patch.dict(os.environ, env, clear=True))
        self.enterContext(patch.object(ivon_account, "RUNNER", False))

    def test_every_client_gets_its_address_from_one_function(self):
        for name, (variable, default) in providers.ADDRESSES.items():
            for value, expected in ((None, default), ("http://proxy.example/v1", "http://proxy.example/v1")):
                with self.subTest(name, value=value), patch.dict(os.environ, {variable: value} if value else {}):
                    self.assertEqual(providers.server_url(name), expected)
                    self.assertEqual(str(providers.make_provider(name).client.base_url).rstrip("/"), expected)
            for value in ("", " ", "proxy.example"):
                with self.subTest(name, value=value), patch.dict(os.environ, {variable: value}), self.assertRaisesRegex(ValueError, variable):
                    providers.make_provider(name)

    def test_every_request_that_carries_a_conversation_goes_to_the_chosen_server(self):
        long = [{"role": "system", "content": "s"}, *({"role": role, "content": f"{n} " + "word " * 3000} for n in range(12) for role in ("user", "assistant"))]
        picture = {"type": "input_image", "image_url": "data:image/png;base64," + png()}
        ask = partial(agent_loop, "hi", None, max_steps=1, extra_tools=(), builtins=False)
        senders = {"a turn": (1, lambda: ask(history=long[:3])), "a summary": (2, lambda: ask(history=long, context_budget=ContextBudget("compaction"))),
                   "a batch of pictures": (2, lambda: attach_images([], [picture] * 40, "look")),
                   "a question about a web page": (1, lambda: WebClient().extract("page", "question"))}
        for provider, model in (("qwen", "qwen4"), ("together", "kimi-k3"), ("fireworks", "kimi-k3")):
            for name, (least, send) in senders.items():
                seen = []

                def answer(_client, request, **_):
                    seen.append(str(request.url))
                    tokens = [0] * (len(request.content) // 5)
                    message = {"id": "x", "created": 0, "model": "m", "count": len(tokens), "tokens": tokens, "max_model_len": 32768, "choices": [
                        {"index": 0, "finish_reason": "stop", "delta": {"content": "seen"}, "message": {"role": "assistant", "content": "seen"}}]}
                    if json.loads(request.content).get("stream"):
                        return httpx.Response(200, request=request, headers={"content-type": "text/event-stream"}, text=f"data: {json.dumps(message)}\n\ndata: [DONE]\n\n")
                    return httpx.Response(200, request=request, json=message)
                with self.subTest(name, provider=provider), patch.dict(os.environ, {
                        "PROVIDER": provider, "MODEL": model, "CONTEXT_WINDOW_TOKENS": "32768", providers.ADDRESSES[provider][0]: "http://box:9000/v1"}), \
                        patch.object(httpx.Client, "send", answer), redirect_stderr(io.StringIO()):
                    send()
                    self.assertGreaterEqual(len(seen), least)
                    self.assertEqual({url.partition("/v1")[0] for url in seen}, {"http://box:9000"})


class ResumeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.own, self.other, self.cloud, self.together, self.fireworks = (self.enterContext(Stub()) for _ in range(5))
        self.hits, self.down, real = [], set(), Model.do_POST

        def record(request):
            names = {server.httpd.server_port: name for name, server in self.servers.items()}
            self.hits.append((names[request.server.server_port], request.headers["Authorization"]))
            if names[request.server.server_port] in self.down:
                request.rfile.read(int(request.headers["Content-Length"]))
                request.send_response(503)
                request.send_header("Content-Length", "0")
                request.end_headers()
            else:
                real(request)
        self.servers = {"own": self.own, "other": self.other, "cloud": self.cloud, "together": self.together, "fireworks": self.fireworks}
        self.enterContext(patch.object(Model, "do_POST", record))
        env = {key: value for key, value in os.environ.items()
               if not key.endswith(("_API_KEY", "_BASE_URL")) and not key.startswith(("PROVIDER", "MODEL", "FALLBACK", "IVON_"))}
        env.update(XDG_CONFIG_HOME=str(self.base / "config"), XDG_STATE_HOME=str(self.base / "state"),
                   IVON_API_URL=self.cloud.url.removesuffix("/v1"), FALLBACK="none", AGENT_MAX_RETRIES="0")
        self.enterContext(patch.dict(os.environ, env, clear=True))
        self.enterContext(patch.dict(ivon_terminal.STATE))
        self.enterContext(patch.object(ivon_account, "RUNNER", False))
        self.enterContext(patch("ivon.cli.choose_workspace", return_value=True))
        tools = SimpleNamespace(start=lambda: None, list_tools=lambda: [], close=lambda: None)
        self.enterContext(patch("ivon.native.project_tools", return_value=tools))
        ivon_account.save("ivon_token", "a@b.c")
        self.key = {"TOGETHER_API_KEY": "together-key", "TOGETHER_BASE_URL": self.together.url}
        self.pair = {**self.key, "FIREWORKS_API_KEY": "fireworks-key", "FIREWORKS_BASE_URL": self.fireworks.url, "FALLBACK": "together"}

    def ivon(self, *argv, **env):
        """Run the command. Returns its exit status, stderr and the requests it made."""
        self.hits.clear()
        err = io.StringIO()
        with patch.dict(os.environ, env), redirect_stdout(io.StringIO()), redirect_stderr(err):
            try:
                code = main(list(argv))
            except SystemExit as refused:
                code = refused.code
        return code, err.getvalue(), sorted(set(self.hits))

    def start(self, *flags, **env):
        code, err, hits = self.ivon("-p", SECRET, *flags, **env)
        self.assertEqual((code, len(hits)), (0, 1), err)
        return re.search(r"ivon --resume (\S+)", err)[1], hits[0][0]

    def saved(self, session):
        return next((self.base / "state").rglob(f"{session}/conversation.json"))

    def older(self, session, **settings):
        """The session as an earlier version saved it."""
        file = self.saved(session)
        value = json.loads(file.read_text())
        value.pop("ran_on"), value.pop("settings")
        file.write_text(json.dumps({**value, **({"settings": settings} if settings else {})}))

    def terminal(self, session, *argv, steps=(), env=None):
        """Resume in the terminal, typing `steps` or waiting on them. Returns the status, screen, stderr and requests."""
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output.plain_text import PlainTextOutput
        screen, stalled = io.StringIO(), []

        class Tty(io.StringIO):
            isatty = lambda self: True

        with create_pipe_input() as keyboard:
            def typist():
                for step in [*steps, "\x04"]:
                    deadline = time.monotonic() + 10
                    while callable(step) and not step(" ".join(screen.getvalue().split())):
                        if time.monotonic() > deadline:
                            stalled.append(step)
                            keyboard.send_text("\x03\x03\x04")
                            return
                        time.sleep(0.02)
                    if not callable(step):
                        time.sleep(0.15)
                        keyboard.send_text(step)
            inside = partial(ivon_terminal.terminal, keyboard=keyboard, screen=PlainTextOutput(screen))

            def opened(*args):
                threading.Thread(target=typist, daemon=True).start()
                return inside(*args)
            err = Tty()
            self.hits.clear()
            with patch.object(ivon_terminal, "terminal", opened), patch.dict(os.environ, env or {}), patch("sys.stdin", Tty()), \
                    redirect_stdout(Tty()), redirect_stderr(err):
                code = main(["--resume", session, *argv])
        self.assertFalse(stalled, screen.getvalue()[-1500:])
        return code, " ".join(screen.getvalue().split()), err.getvalue(), sorted(set(self.hits))

    def test_the_printed_command_goes_back_to_the_users_own_server(self):
        session, server = self.start("--qwen-base-url", self.own.url)
        self.assertEqual(server, "own")
        for env in ({}, {"QWEN_BASE_URL": self.other.url}, {"QWEN_BASE_URL": ""}, {"PROVIDER": "together", "MODEL": "kimi-k3", **self.key}):
            with self.subTest(env):
                code, err, hits = self.ivon("-p", "more", "--resume", session, **env)
                self.assertEqual((code, hits), (0, [("own", "Bearer EMPTY")]), err)
        write_config(config_dir() / "settings.json", json.dumps({"QWEN_BASE_URL": self.other.url}))
        self.assertEqual(self.ivon("-p", "more", "--resume", session)[2], [("own", "Bearer EMPTY")])
        ivon_account.forget()  # and needs no account there
        self.assertEqual(self.ivon("-p", "more", "--resume", session)[2], [("own", "Bearer EMPTY")])
        code, screen, _, hits = self.terminal(session, steps=["more\r", lambda _: self.hits, lambda text: text.count("Nothing to do.") > 5])
        self.assertEqual((code, hits), (0, [("own", "Bearer EMPTY")]))
        self.assertNotIn("next message sends", screen)

    def test_the_printed_command_goes_back_to_the_provider_or_stops(self):
        session, _ = self.start("--provider", "together", "--model", "kimi-k3", **self.key)
        self.assertEqual(self.ivon("-p", "more", "--resume", session, TOGETHER_API_KEY="together-key")[2], [("together", "Bearer together-key")])
        self.assertEqual(Model.requests[-1]["model"], "moonshotai/Kimi-K3")
        code, err, hits = self.ivon("-p", "more", "--resume", session)
        self.assertEqual((code, hits, err.count("\n")), (1, [], 1))
        self.assertRegex(err, r"^ivon: .*together at http.*TOGETHER_API_KEY is not set.*--provider")
        code, _, err, hits = self.terminal(session)
        self.assertEqual((code, hits), (1, []))
        self.assertIn("TOGETHER_API_KEY is not set", err)

    def test_a_covered_turn_says_so_and_the_session_stays_with_the_provider_the_user_chose(self):
        self.down.add("fireworks")
        both = [("fireworks", "Bearer fireworks-key"), ("together", "Bearer together-key")]
        flags = ("--provider", "fireworks", "--model", "kimi-k3")
        for command in (("-p", "q"), ("-p", "q", "--output-format", "json"), ("runner", "-p", "q")):
            with self.subTest(command):
                code, err, hits = self.ivon(*command, *flags, **self.pair)
                self.assertEqual((code, hits), (0, both), err)
                self.assertRegex(err, r"(?m)^\[fallback\] fireworks -> together \(.*503")
        session = re.search(r"ivon --resume (\S+)", self.ivon("-p", SECRET, *flags, **self.pair)[1])[1]
        said = f"fireworks could not take a request (HTTP 503). Ivon sent it to together at {self.together.url}."
        code, screen, _, hits = self.terminal(session, env=self.pair, steps=[
            "more\r", lambda text: said in text and text.count("Nothing to do.") > 1])
        self.assertEqual((code, hits, screen.count(said)), (0, both, 1))
        saved = json.loads(self.saved(session).read_text())
        self.assertEqual((saved["settings"]["provider"], saved["settings"]["server"], saved["ran_on"]),
                         ("fireworks", self.fireworks.url, f"fireworks at {self.fireworks.url}"))
        self.down.clear()
        code, err, hits = self.ivon("-p", "more", "--resume", session, **self.pair)
        self.assertEqual((code, hits), (0, both[:1]), err)
        self.assertNotIn("It now goes to", err)
        code, err, hits = self.ivon("-p", "more", "--resume", session, **self.key)  # no key for the chosen one
        self.assertEqual((code, hits), (1, []))
        self.assertIn("FIREWORKS_API_KEY is not set", err)

    def test_a_second_model_is_announced_in_the_terminal_once_a_turn(self):
        self.down.add("own")
        session, _ = self.start("--provider", "together", "--model", "kimi-k3", **self.key)
        env = {**self.key, "FALLBACK_PROVIDER": "together", "FALLBACK_MODEL": "kimi-k3"}
        said = f"qwen could not take a request (HTTP 503). Ivon sent it to together at {self.together.url}."
        _, screen, _, hits = self.terminal(session, "--provider", "qwen", "--qwen-base-url", self.own.url, env=env, steps=[
            "more\r", lambda text: text.count(said) == 1 and text.count("Nothing to do.") > 1,
            "again\r", lambda text: text.count(said) == 2 and text.count("Nothing to do.") > 2])
        self.assertEqual({name for name, _ in hits}, {"own", "together"})

    def test_a_session_on_ivons_service_stays_there(self):
        session, server = self.start()
        self.assertEqual(server, "cloud")
        write_config(config_dir() / "settings.json", json.dumps({"QWEN_BASE_URL": self.other.url}))
        self.assertEqual(self.ivon("-p", "more", "--resume", session)[2], [("cloud", "Bearer ivon_token")])
        ivon_account.forget()
        code, err, hits = self.ivon("-p", "more", "--resume", session)
        self.assertEqual((code, err, hits), (1, "ivon: not signed in; run ivon login\n", []))

    def test_only_a_flag_moves_a_conversation_and_the_screen_says_where(self):
        session, _ = self.start("--qwen-base-url", self.own.url)
        self.assertEqual(self.ivon("-p", "more", "--resume", session, "--model", "qwen4", "--provider", "qwen")[2], [("own", "Bearer EMPTY")])
        code, err, hits = self.ivon("-p", "more", "--resume", session, "--provider", "together", **self.key)
        self.assertEqual((code, hits), (0, [("together", "Bearer together-key")]), err)
        self.assertIn(f"This conversation ran on qwen at {self.own.url}. It now goes to together at {self.together.url}.", err)
        self.assertEqual(self.ivon("-p", "more", "--resume", session, **self.key)[2], [("together", "Bearer together-key")])  # and stays
        _, screen, _, hits = self.terminal(session, "--provider", "qwen", "--qwen-base-url", self.other.url, env=self.key,
                                           steps=[lambda text: f"It now goes to qwen at {self.other.url}" in text])
        self.assertEqual(hits, [])

    def test_a_model_choice_in_the_terminal_says_where_the_conversation_goes(self):
        session, _ = self.start("--qwen-base-url", self.own.url)
        _, screen, _, hits = self.terminal(session, env=self.key, steps=[
            "/model together kimi-k3 low\r", lambda text: f"This conversation ran on qwen at {self.own.url}. It now goes to together at {self.together.url}." in text,
            "/model qwen qwen4 on\r", lambda text: text.count("Model changed") == 2])
        self.assertEqual((hits, screen.count("It now goes to")), ([], 1))
        self.terminal(session, env=self.key, steps=["/model together kimi-k3 low\r", lambda text: "Model changed" in text])
        code, _, hits = self.ivon("-p", "more", "--resume", session, **self.key)  # the choice was explicit
        self.assertEqual((code, hits), (0, [("together", "Bearer together-key")]))

    def test_a_session_of_unknown_origin_sends_nothing_by_itself(self):
        for settings in ({}, {"provider": "qwen", "model": "qwen4", "effort": None}):
            session, _ = self.start("--qwen-base-url", self.own.url)
            self.older(session, **settings)
            for flags in ((), ("--model", "qwen4"), ("--effort", "on")):
                code, err, hits = self.ivon("-p", "more", "--resume", session, *flags)
                self.assertEqual((code, hits, err.count("\n")), (1, [], 1))
                self.assertIn("pass --provider", err)
            file = self.saved(session)
            file.write_text(json.dumps({**json.loads(file.read_text()), "continue": True}))
            said = f"Ivon did not record where this conversation ran. It now goes to Ivon's service at {self.cloud.url}."
            _, screen, _, hits = self.terminal(session, steps=[lambda text: said in text, lambda _: time.sleep(0.5) or True])
            self.assertEqual(hits, [])
            self.assertEqual(self.ivon("-p", "more", "--resume", session, "--qwen-base-url", self.own.url)[2], [("own", "Bearer EMPTY")])

    def test_no_secret_is_saved_and_an_address_that_needs_one_is_asked_for_again(self):
        address = self.own.url.replace("http://", "http://user:pass-word@")
        session, _ = self.start(QWEN_BASE_URL=address, QWEN_API_KEY="own-key")
        self.start("--provider", "together", **self.key)
        self.start()
        for file in (self.base / "state").rglob("conversation.json"):
            for secret in ("pass-word", "own-key", "together-key", "ivon_token"):
                self.assertNotIn(secret, file.read_text())
        self.assertEqual(self.ivon("-p", "more", "--resume", session, QWEN_BASE_URL=address)[2][0][0], "own")
        code, err, hits = self.ivon("-p", "more", "--resume", session)
        self.assertEqual((code, hits), (1, []))
        self.assertRegex(err, "^ivon: .*Ivon does not save.*QWEN_BASE_URL")

    def test_a_named_qwen_server_is_never_passed_over_for_another_provider(self):
        flags = ("--qwen-base-url", self.own.url)
        for command, status in ((("-p", "q"), 1), (("runner", "-p", "q"), 2)):
            code, err, hits = self.ivon(*command, *flags, PROVIDER="together", MODEL="kimi-k3", **self.key)
            self.assertEqual((code, hits), (status, []))
            self.assertIn("--provider qwen", err)
        session, _ = self.start("--provider", "together", **self.key)
        code, err, hits = self.ivon("-p", "more", "--resume", session, *flags, **self.key)
        self.assertEqual((code, hits), (1, []))
        self.assertIn("--provider qwen", err)


if __name__ == "__main__":
    unittest.main()
