# AI_OWNED
"""Ivon on more than one model: what the picker offers, what a missing key says, and what each request carries.

Run with python -m unittest tests.test_ivon_models. Nothing here reaches a network.
"""
import os
import unittest
from unittest.mock import Mock, patch

from openai import APIStatusError

from agent_loop import context, ivon_account, ivon_terminal, providers
from agent_loop import ivon_display as display
from agent_loop.loop import AgentRun, attach_images
from agent_loop.providers import CATALOG, ChatProvider, FallbackProvider, ModelFallbackProvider, ModelTurn, _httpx as httpx
from tests import test_ivon_display as terminal_tests
from tests.test_providers import FailingClient, FakeClient, status_error

Runtime = terminal_tests.Runtime
KEYS = {"TOGETHER_API_KEY": "together-key-1", "FIREWORKS_API_KEY": "fireworks-key-1"}


class OfferTests(unittest.TestCase):
    def test_the_picker_lists_providers_whose_key_is_present_after_qwen(self):
        self.assertEqual([row["value"] for row in display.provider_choices({})], ["qwen"])
        self.assertEqual([row["value"] for row in display.provider_choices(KEYS)], ["qwen", "together", "fireworks"])
        self.assertEqual([row["value"] for row in display.provider_choices({"ANTHROPIC_API_KEY": "k", "OPENAI_API_KEY": "k"})],
                         ["qwen", "anthropic", "openai"])
        self.assertNotIn(KEYS["TOGETHER_API_KEY"], str(display.provider_choices(KEYS)))

    def test_every_offered_model_describes_itself_from_the_catalog(self):
        rows = {row["value"]: row for row in display.model_choices("together")}
        self.assertIn("deepseek-v4.1-flash", rows)
        self.assertIn("images", rows["kimi-k3"]["note"])
        self.assertNotIn("images", rows["glm-5.3"]["note"])
        self.assertEqual(sum(row["default"] for row in rows.values()), 1)
        for provider, models in display.SUPPORTED.items():
            for model in models:
                spec = CATALOG[provider][model]
                self.assertFalse(spec.retired, (provider, model))
                expected = ["none", "high"] if provider == "qwen" else list(spec.reasoning)
                self.assertEqual(display.effort_choices(provider, model), expected)

    def test_models_their_platform_dropped_are_not_offered(self):
        for provider, model in (("together", "deepseek-v4-pro"), ("openai", "gpt-5"), ("fireworks", "qwen-3.7-plus")):
            self.assertNotIn(model, display.SUPPORTED[provider])
            self.assertIn("Choose one of", display.refusal(provider, model, {**KEYS, "OPENAI_API_KEY": "k"}))

    def test_a_refusal_is_one_sentence_that_names_the_fix(self):
        missing = display.refusal("together", "kimi-k3", {})
        self.assertIn("TOGETHER_API_KEY is not set", missing)
        self.assertNotIn("\n", missing)
        self.assertIn("together, fireworks", display.refusal("qwen", "kimi-k3", {}))
        for provider, model in (("qwen", "qwen4"), ("together", "kimi-k3"), ("together", "moonshotai/Kimi-K3")):
            self.assertIsNone(display.refusal(provider, model, KEYS))

    def test_without_the_key_a_saved_choice_falls_back_to_qwen4(self):
        self.assertEqual(display.supported("together", "kimi-k3", {}), ("qwen", "qwen4"))
        self.assertEqual(display.supported("together", "kimi-k3", KEYS), ("together", "kimi-k3"))
        self.assertEqual(display.supported("together", "moonshotai/Kimi-K3", KEYS), ("together", "kimi-k3"))
        self.assertEqual(display.supported("together", None, KEYS), ("together", providers.DEFAULT_MODELS["together"]))

    def test_a_refused_key_is_named_and_not_shown(self):
        text = "AuthenticationError: Error code: 401 - {'error': {'message': 'Invalid API key together-key-1'}}"
        shown = display.explain_error(text, "together", KEYS, interactive=False)
        self.assertIn("TOGETHER_API_KEY", shown)
        self.assertNotIn(KEYS["TOGETHER_API_KEY"], shown)


class SessionTests(unittest.TestCase):
    setUp, drive = terminal_tests.TerminalTests.setUp, terminal_tests.TerminalTests.drive

    def test_switching_model_in_the_terminal(self):
        runtime, calls = Runtime(self.base), []

        def fake_run(session, prompt, args, emit=None, *_):
            calls.append((os.environ["PROVIDER"], os.environ["MODEL"], os.environ.get("REASONING_EFFORT")))
            return AgentRun([{"role": "assistant", "content": "ok"}], "max_steps", 1)

        os.environ["TOGETHER_API_KEY"] = KEYS["TOGETHER_API_KEY"]
        os.environ["PROVIDER"] = "qwen"
        ivon_terminal.apply_settings({})
        models = display.SUPPORTED["together"]
        screen = self.drive(runtime, [
            "/model kimi-k3 low\r", lambda text: "Model changed to kimi-k3 low (together)" in text,
            "one\r", lambda text: len(calls) == 1 and "Stopped after" in text,
            "/model kimi-k3 off\r", lambda text: "takes these reasoning levels: low, high, max" in text,
            "/model fireworks kimi-k3 low\r", lambda text: "FIREWORKS_API_KEY is not set" in text,
            "/model\r", "2", str(models.index("deepseek-v4.1-flash") + 1), "1",
            lambda text: "Model changed to deepseek-v4.1-flash off (together)" in text,
            "/model qwen qwen4 on\r", lambda text: "Model changed to qwen4 thinking on (qwen)" in text,
            "\x04"], fake_run)
        self.assertEqual(calls, [("together", "kimi-k3", "low")])
        self.assertNotIn(KEYS["TOGETHER_API_KEY"], screen)

    def test_a_saved_choice_without_its_key_says_so_and_uses_the_account(self):
        ivon_account.save("ivon_token", "a@b.c")
        os.environ["PROVIDER"] = "together"
        ivon_terminal.apply_settings({"provider": "together", "model": "kimi-k3", "effort": "low"})
        self.assertEqual((os.environ["PROVIDER"], os.environ["MODEL"], os.environ["QWEN_API_KEY"]), ("qwen", "qwen4", "ivon_token"))
        screen = self.drive(Runtime(self.base), ["\x04"], lambda *_: None)
        self.assertIn("TOGETHER_API_KEY is not set", screen)
        self.assertIn("uses qwen4", screen)

    def test_qwen_users_see_no_notice(self):
        for settings in ({}, {"provider": "qwen", "model": "qwen3.5-9b"}, {"provider": "qwen", "model": "qwen4", "effort": "none"}):
            os.environ.update(PROVIDER="qwen", MODEL="qwen4")
            ivon_terminal.apply_settings(settings)
            self.assertFalse(ivon_terminal.STATE.get("notice"))
            self.assertEqual((os.environ["PROVIDER"], os.environ["MODEL"]), ("qwen", "qwen4"))

    def test_a_flag_that_cannot_be_honoured_stops_the_session(self):
        for provider, model, expected in (("together", "kimi-k3", "TOGETHER_API_KEY is not set"), (None, "kimi-k3", "together, fireworks")):
            os.environ["PROVIDER"] = provider or "qwen"
            ivon_terminal.apply_settings({"provider": provider, "model": model})
            self.args.provider, self.args.model = provider, model
            with self.assertRaisesRegex(ValueError, expected):
                ivon_terminal.apply_flags(Runtime(self.base), self.args)


class RequestTests(unittest.TestCase):
    def sent(self, provider, model, **kw):
        client = FakeClient()
        ChatProvider(provider, client=client, **kw).generate("hi", CATALOG[provider][model].id, None)
        return client.seen["reasoning_effort"]

    def test_a_level_the_model_does_not_take_is_refused_before_it_is_sent(self):
        self.assertEqual(self.sent("together", "kimi-k3", reasoning_effort="low"), "low")
        with self.assertRaisesRegex(ValueError, "kimi-k3 does not take effort 'none'; it takes these reasoning levels: low, high, max"):
            self.sent("together", "kimi-k3", reasoning_effort="none")
        self.assertEqual(self.sent("fireworks", "glm-5.3", reasoning_effort="4096"), "4096")  # a token budget passes through

    def test_a_covering_model_takes_the_nearest_level(self):
        for asked, expected in (("none", "low"), ("medium", "high"), ("xhigh", "max")):
            client = FakeClient()
            secondary = ChatProvider("together", client=client, reasoning_effort=asked)
            primary = ChatProvider("qwen", client=FailingClient(status_error(503)))
            ModelFallbackProvider(primary, secondary, "qwen", "together", CATALOG["together"]["kimi-k3"].id).generate("hi", "qwen4", None)
            self.assertEqual(client.seen["reasoning_effort"], expected)

    def test_a_retired_twin_does_not_hide_the_outage(self):
        second = FakeClient()
        pair = FallbackProvider(ChatProvider("fireworks", client=FailingClient(status_error(503))), ChatProvider("together", client=second))
        with self.assertRaises(APIStatusError) as raised:
            pair.generate("hi", CATALOG["fireworks"]["deepseek-v4-pro"].id, None)
        self.assertEqual((raised.exception.status_code, second.seen), (503, {}))

    def test_a_provider_error_never_repeats_a_key(self):
        key = "sk-secret-value-123"
        def refuse():
            raise APIStatusError(f"bad key {key}", response=httpx.Response(401, request=httpx.Request("POST", "https://x.example")), body=None)
        with patch.dict(os.environ, {"TOGETHER_API_KEY": key}), self.assertRaises(APIStatusError) as raised:
            providers.with_retries(refuse, max_retries=0)
        self.assertNotIn(key, str(raised.exception))
        self.assertIn("bad key", str(raised.exception))

    def test_images_reach_a_model_that_has_an_explicit_fallback(self):
        wrapped = ModelFallbackProvider(Mock(), Mock(), "qwen", "together", CATALOG["together"]["kimi-k3"].id)
        messages, image = [], {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
        with patch.dict(os.environ, {"PROVIDER": "qwen", "MODEL": "qwen4"}):
            attach_images(messages, [image], "look", provider=wrapped)
        self.assertEqual(messages[0]["content"], [image])

    def test_a_model_that_always_reasons_gets_room_to_write_its_handoff(self):
        limits = {}
        for model in ("kimi-k3", "deepseek-v4.1-flash"):
            def generate(**kw):
                limits[model] = kw["max_output_tokens"]
                return ModelTurn("handoff", None, None, "completed")
            with patch.dict(os.environ, {"PROVIDER": "together", "MODEL": model, "CONTEXT_WINDOW_TOKENS": "65536", "MAX_OUTPUT_TOKENS": "4096"}):
                budget = context.ContextBudget()
                items = [{"role": "system", "content": "s"}]
                for n in range(8):
                    items += [{"role": "user", "content": f"{n} " + "x" * 30_000}, {"role": "assistant", "content": "ok"}]
                items.append({"role": "user", "content": "now"})
                budget.request(items, [], len(items) - 1, None, generate, Mock())
        self.assertGreaterEqual(limits["kimi-k3"], 8192)
        self.assertEqual(limits["deepseek-v4.1-flash"], 1024)


class RunnerAccountTests(unittest.TestCase):
    """`ivon runner -p` on Qwen 4 uses the sign-in, and only the model client ever holds the token."""
    setUp = terminal_tests.TerminalTests.setUp

    def client(self):
        os.environ.pop("QWEN_API_KEY", None)
        return providers.make_provider("qwen").client

    def test_the_saved_account_serves_the_runner_without_entering_the_environment(self):
        ivon_account.save("ivon_token", "a@b.c")
        self.assertNotIn("ivon.ai", str(self.client().base_url))
        self.assertEqual(str(self.client().base_url), providers.QWEN_BASE_URL + "/")  # python -m agent_loop is unchanged
        with patch.object(ivon_account, "RUNNER", True):
            client = self.client()
            self.assertEqual((str(client.base_url), client.api_key), (ivon_account.gateway() + "/", "ivon_token"))
            self.assertNotIn("ivon_token", str(dict(os.environ)))
            os.environ["QWEN_BASE_URL"] = "http://box:9000/v1"  # a named server never sees the token
            self.assertNotEqual(self.client().api_key, "ivon_token")


if __name__ == "__main__":
    unittest.main()
