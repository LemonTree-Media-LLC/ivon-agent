# AI_OWNED
"""Ivon on more than one model: what the picker offers, what a missing key says, and what each request carries.

Run with python -m unittest tests.test_ivon_models. Nothing here reaches a network.
"""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from openai import APIStatusError

from agent_loop import context, embed, ivon_account, ivon_terminal, providers
from agent_loop import ivon_display as display
from agent_loop.loop import AgentRun, attach_images
from agent_loop.providers import CATALOG, ChatProvider, FallbackProvider, ModelFallbackProvider, ModelTurn, _httpx as httpx
from ivon.cli import config_dir, load_env_file, main, write_config
from tests import test_ivon_display as terminal_tests
from tests.test_headless import ROOT, Stub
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
            self.assertRegex(display.refusal(provider, model, {**KEYS, "OPENAI_API_KEY": "k"}), f"{provider} no longer serves {model}; use .+[.]$")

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
            pair.generate("hi", CATALOG["fireworks"]["qwen-3.8-max"].id, None)
        self.assertEqual((raised.exception.status_code, second.seen), (503, {}))

    def test_images_reach_a_model_whose_twin_is_retired(self):
        model, image = CATALOG["fireworks"]["qwen-3.8-max"].id, {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
        client, messages = FakeClient(), []
        pair = FallbackProvider(ChatProvider("fireworks", client=client), ChatProvider("together", client=FakeClient()))
        with patch.dict(os.environ, {"PROVIDER": "fireworks", "MODEL": "qwen-3.8-max"}):
            attach_images(messages, [image], "look", provider=pair)
        self.assertEqual(messages[0]["content"], [image])
        pair.generate(messages, model, None)
        self.assertEqual(client.seen["model"], model)

    def fall_over(self, provider, model, primary=None, tools=None, env=(), **kw):
        """The request a second model gets after the first is unavailable."""
        with patch.dict(os.environ, dict(env)):
            client = FakeClient()
            secondary = ChatProvider(provider, client=client)
            wrapped = ModelFallbackProvider(primary or ChatProvider("qwen", client=FailingClient(status_error(503))), secondary,
                                            "qwen", provider, CATALOG[provider][model].id)
            with redirect_stderr(io.StringIO()):
                wrapped.generate("hi", "qwen4", tools, **kw)
        return client.seen

    def test_the_second_model_reasons_as_much_as_the_run_asked_for(self):
        for model, off, on in (("kimi-k3", "low", "high"), ("deepseek-v4.1-flash", "none", "high")):
            for thinking, level in ((False, off), (True, on), (None, on)):
                self.assertEqual(self.fall_over("together", model, thinking=thinking)["reasoning_effort"], level, (model, thinking))
            self.assertEqual(self.fall_over("together", model, env={"QWEN_THINKING": "0"})["reasoning_effort"], off)
            self.assertEqual(self.fall_over("together", model, env={"REASONING_EFFORT": "max"})["reasoning_effort"], "max")
        seen = self.fall_over("qwen", "qwen4", ChatProvider("together", client=FailingClient(status_error(503))), env={"REASONING_EFFORT": "none"})
        self.assertFalse(seen["extra_body"]["chat_template_kwargs"]["enable_thinking"])

    def test_a_second_model_that_always_reasons_has_room_for_a_short_answer(self):
        tool = {"name": "done", "description": "", "parameters": {}}
        self.assertGreaterEqual(self.fall_over("together", "kimi-k3", thinking=False, max_output_tokens=1024)["max_tokens"], 8192)
        self.assertEqual(self.fall_over("together", "deepseek-v4.1-flash", thinking=False, max_output_tokens=1024)["max_tokens"], 1024)
        self.assertEqual(self.fall_over("together", "kimi-k3", tools=[tool], thinking=False, max_output_tokens=1024)["max_tokens"], 1024)

    def test_a_retired_model_is_never_sent_and_names_its_replacement(self):
        for provider, models in CATALOG.items():
            for alias, spec in models.items():
                if spec.retired:
                    sentence = providers.retirement(spec.id, provider)
                    self.assertRegex(sentence, f"^{provider} no longer serves {alias}; use [^ ]+( from [a-z]+)?$")
                    name, _, other = sentence.rpartition("; use ")[2].partition(" from ")
                    self.assertFalse(CATALOG[other or provider][name].retired, sentence)
                else:
                    self.assertIsNone(providers.retirement(spec.id, provider))
        for provider, name in (("fireworks", "deepseek-v4-flash"), ("fireworks", CATALOG["fireworks"]["deepseek-v4-flash"].id), ("openai", "gpt-5-nano")):
            with patch.dict(os.environ, {**KEYS, "OPENAI_API_KEY": "k", "PROVIDER": provider, "MODEL": name}), \
                 self.assertRaisesRegex(ValueError, f"{provider} no longer serves .+; use "):
                providers.make_provider()
        with patch.dict(os.environ, {**KEYS, "PROVIDER": "qwen", "MODEL": "qwen4", "FALLBACK_PROVIDER": "together", "FALLBACK_MODEL": "deepseek-v4-pro"}), \
             self.assertRaisesRegex(ValueError, "together no longer serves deepseek-v4-pro; use "):
            providers.make_provider()

    def test_no_offered_model_is_given_more_input_than_its_provider_accepts(self):
        # From each provider's model page, 2026-12-23. Fireworks publishes no limit for Qwen 3.8 Max.
        published = {("openai", "gpt-5.4-nano"): 272_000, ("openai", "gpt-6-luna"): 922_000, ("anthropic", "claude-haiku-5-5"): 1_000_000,
                     ("together", "deepseek-v4.1-flash"): 1_000_000, ("together", "glm-5.3"): 1_048_575, ("together", "glm-5.3-flash"): 1_048_575,
                     ("together", "kimi-k3"): 1_048_576, ("fireworks", "glm-5.3"): 1_048_576, ("fireworks", "glm-5.3-flash"): 1_048_576,
                     ("fireworks", "kimi-k3"): 1_048_576, ("fireworks", "nemotron-lightning-3.5"): 262_144, ("qwen", "qwen4"): 262_144}
        offered = {(provider, model) for provider, models in display.SUPPORTED.items() for model in models}
        self.assertEqual(offered - set(published), {("fireworks", "qwen-3.8-max")})
        for (provider, model), limit in published.items():
            with self.subTest(provider=provider, model=model), patch.dict(os.environ, {"PROVIDER": provider, "MODEL": model, "FALLBACK": "none"}):
                self.assertEqual(context.model_limits()[0], limit)

    def test_a_long_prompt_is_priced_at_the_long_rate(self):
        for provider, model, short, long, limit in (("anthropic", "claude-haiku-5-5", (0.10, 0.01, 0.50), (0.50, 0.05, 2.50), 100_000),
                                                    ("openai", "gpt-6-luna", (0.10, 0.01, 0.50), (0.20, 0.02, 0.75), 272_000)):
            for prompt, (fresh, cached, out) in ((limit, short), (limit + 1, long)):
                expected = ((prompt - 50_000 - 1000) * fresh + 50_000 * cached + 1000 * fresh * 1.25 + 2000 * out) / 1e6
                self.assertAlmostEqual(providers.compute_cost(model, prompt, 50_000, 2000, provider, cache_write_tokens=1000), expected, 12)
        self.assertAlmostEqual(providers.compute_cost("moonshotai/Kimi-K3", 900_000, 0, 0, "together", cache_write_tokens=1000), 2.7)

    def test_each_wire_prices_its_cache_writes_and_long_prompts(self):
        details = SimpleNamespace(cached_tokens=100_000, cache_write_tokens=200_000)
        response = SimpleNamespace(output=[], output_text="ok", status="completed", usage=SimpleNamespace(
            input_tokens=300_000, input_tokens_details=details, output_tokens=1000, output_tokens_details=None))
        turn = providers.OpenAIProvider._to_turn(response, "gpt-6-luna")
        self.assertAlmostEqual(turn.usage.cost_usd, (100_000 * 0.02 + 200_000 * 0.25 + 1000 * 0.75) / 1e6, 12)
        turn = providers.AnthropicProvider(client=Mock())._to_turn("ok", [], {
            "input_tokens": 1000, "cache_read_input_tokens": 60_000, "cache_creation_input_tokens": 50_000, "output_tokens": 1000}, "end_turn", "claude-haiku-5-5")
        self.assertAlmostEqual(turn.usage.cost_usd, (1000 * 0.50 + 60_000 * 0.05 + 50_000 * 0.625 + 1000 * 2.50) / 1e6, 12)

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

    def test_qwen_4_is_sampled_at_its_own_temperature_unless_one_is_set(self):
        sent = {}
        for model, env in (("qwen4", {}), ("qwen3.5-9b", {}), ("qwen4", {"QWEN_TEMPERATURE": "0.3"})):
            client = FakeClient()
            with patch.dict(os.environ, {"PROVIDER": "qwen", "QWEN_MODEL": model, **env}):
                ChatProvider("qwen", client=client).generate([], model, None)
            sent[(model, *env.values())] = client.seen["temperature"]
        self.assertEqual(sent, {("qwen4",): 1.0, ("qwen3.5-9b",): 0.6, ("qwen4", "0.3"): 0.3})

    def test_qwen_4_gets_its_earlier_reasoning_back_and_no_other_model_does(self):
        history = [{"role": "user", "content": "count"}, {"role": "assistant", "content": "Looking.", "reasoning": "List first."},
                   {"type": "function_call", "call_id": "a", "name": "run", "arguments": "{}"},
                   {"type": "function_call", "call_id": "b", "name": "run", "arguments": "{}"},
                   {"type": "function_call_output", "call_id": "a", "output": "1"}, {"type": "function_call_output", "call_id": "b", "output": "2"},
                   {"type": "function_call", "call_id": "c", "name": "run", "arguments": "{}", "reasoning": "Now the largest."},
                   {"type": "function_call_output", "call_id": "c", "output": "3"}]
        def sent(backend, model):
            client = FakeClient()
            ChatProvider(backend, client=client).generate(history, model, None)
            return [m for m in client.seen["messages"] if m["role"] == "assistant"]
        first, second = sent("qwen", "qwen4")
        self.assertEqual((first["content"], first["reasoning_content"], len(first["tool_calls"])), ("Looking.", "List first.", 2))
        self.assertEqual((second["reasoning_content"], len(second["tool_calls"])), ("Now the largest.", 1))
        self.assertNotIn("reasoning", json.dumps([sent("qwen", "qwen3.5-9b"), sent("together", "kimi-k3"), providers.resendable(history)]))
        self.assertIn("reasoning", history[1])

    def test_qwen_4_takes_the_effort_levels_of_its_chat_template(self):
        def sent(model, **kw):
            client = FakeClient()
            ChatProvider("qwen", client=client, reasoning_effort="low").generate("hi", model, None, **kw)
            return client.seen["extra_body"]["chat_template_kwargs"]
        self.assertEqual(sent("qwen4"), {"enable_thinking": True, "reasoning_effort": "low"})
        self.assertEqual(sent("qwen4", thinking=True), {"enable_thinking": True, "reasoning_effort": "low"})
        self.assertEqual(sent("qwen4", thinking=False), {"enable_thinking": False})
        self.assertEqual(sent("qwen3.5-9b"), {"enable_thinking": True})

    def test_only_qwen_4_reports_its_reasoning_to_the_loop(self):
        provider = ChatProvider("qwen", client=FakeClient())
        for model, kept in (("qwen4", "Think."), ("qwen3.5-9b", None)):
            self.assertEqual(provider._to_turn("hi", [], None, "stop", model, reasoning=" Think.\n").reasoning, kept)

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
        self.assertEqual(limits["deepseek-v4.1-flash"], 4096)  # twice the 2,730 it aims for, but no more than the run's longest answer


    def test_a_model_that_always_reasons_gets_room_to_describe_an_image_batch(self):
        limits, image = {}, {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
        for model in ("kimi-k3", "qwen-3.8-max"):
            provider = ChatProvider("fireworks", client=Mock())
            def generate(messages, *_, **kw):
                limits[model] = kw["max_output_tokens"]
                return ModelTurn("seen", None, None, "completed")
            with patch.dict(os.environ, {"PROVIDER": "fireworks", "MODEL": model}), patch.object(provider, "generate", generate):
                attach_images([], [image] * 40, "look", provider=provider)
        self.assertGreaterEqual(limits["kimi-k3"], 8192)
        self.assertEqual(limits["qwen-3.8-max"], providers.answer_room(2048, CATALOG["fireworks"]["qwen-3.8-max"].id, "fireworks"))


class RunnerAccountTests(unittest.TestCase):
    """`ivon runner -p` on Qwen 4 uses the sign-in, and only the model client ever holds the token."""
    setUp = terminal_tests.TerminalTests.setUp

    def client(self):
        os.environ.pop("QWEN_API_KEY", None)
        os.environ["MODEL"] = "qwen4"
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

    def ivon(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                code = main(list(argv))
            except SystemExit as refused:
                code = refused.code
        return code, out.getvalue(), err.getvalue()

    def save_settings(self, **values):
        write_config(config_dir() / "settings.json", json.dumps(values))

    def test_a_saved_server_beats_the_sign_in_in_every_mode(self):
        os.environ.update(PROVIDER="qwen", MODEL="qwen4")
        self.save_settings(QWEN_BASE_URL="http://box.example:9000/v1")
        env_file = self.base / "keys.env"
        env_file.write_text("QWEN_BASE_URL=http://filed.example/v1\nTOGETHER_API_KEY=unused\n")
        ivon_account.save("ivon_token", "a@b.c")
        for extra, server in (({}, "http://box.example:9000/v1"), ({"QWEN_BASE_URL": ""}, "http://box.example:9000/v1"),
                              ({"IVON_ENV_FILE": str(env_file)}, "http://filed.example/v1")):
            for argv in (["runner", "-p", "q"], ["-p", "q", "--mcp-config", '{"mcpServers": {}}'], ["-p", "q"]):
                seen = []

                def look(*_, **__):
                    client = providers.make_provider("qwen").client
                    seen.append((str(client.base_url), client.api_key))
                    return {"ok": True, "messages": []} if len(argv) != 2 else 0
                with patch.dict(os.environ, extra), patch.object(ivon_account, "RUNNER", False), patch("ivon.cli.choose_workspace", return_value=True), \
                     patch("ivon.native.run", look), patch.object(embed, "run_headless", look):
                    self.assertEqual(self.ivon(*argv)[0], 0)
                self.assertEqual(seen, [(server + "/", "EMPTY")], argv)

    def test_a_chosen_server_that_cannot_be_used_stops_the_run(self):
        """Signed in, so anything that is not refused would go to Ivon's service."""
        ivon_account.save("ivon_token", "a@b.c")
        os.environ.pop("PROVIDER"), os.environ.pop("MODEL")
        filed = lambda name, text: (self.base / name).write_text(text) and str(self.base / name)
        settings = config_dir() / "settings.json"
        cases = {
            "empty variable": ({"QWEN_BASE_URL": ""}, None, (), "QWEN_BASE_URL is empty"),
            "blank variable": ({"QWEN_BASE_URL": " "}, None, (), "QWEN_BASE_URL is empty"),
            "no scheme": ({"QWEN_BASE_URL": "box:9000/v1"}, None, (), "QWEN_BASE_URL needs an HTTP(S) URL"),
            "bad port": ({"QWEN_BASE_URL": "http://box:port/v1"}, None, (), "QWEN_BASE_URL needs an HTTP(S) URL"),
            "empty backend": ({"IVON_API_URL": ""}, None, (), "IVON_API_URL needs an HTTPS URL"),
            "missing file": ({"IVON_ENV_FILE": str(self.base / "gone.env")}, None, (), "cannot read IVON_ENV_FILE"),
            "missing file, saved server": ({"IVON_ENV_FILE": str(self.base / "gone.env")}, '{"QWEN_BASE_URL": "http://box/v1"}', (), "cannot read IVON_ENV_FILE"),
            "folder as file": ({"IVON_ENV_FILE": str(self.base)}, None, (), "cannot read IVON_ENV_FILE"),
            "empty file name": ({"IVON_ENV_FILE": ""}, None, (), "cannot read IVON_ENV_FILE"),
            "empty in file": ({"IVON_ENV_FILE": filed("a.env", "QWEN_BASE_URL=\n")}, None, (), "QWEN_BASE_URL is empty"),
            "bare name in file": ({"IVON_ENV_FILE": filed("b.env", "QWEN_BASE_URL\n")}, None, (), "QWEN_BASE_URL is empty"),
            "unset name in file": ({"IVON_ENV_FILE": filed("c.env", "QWEN_BASE_URL=${NO_SUCH_NAME}\n")}, None, (), "QWEN_BASE_URL is empty"),
            "after a byte order mark": ({"IVON_ENV_FILE": filed("e.env", "\ufeffQWEN_BASE_URL=\n")}, None, (), "QWEN_BASE_URL is empty"),
            "malformed line in file": ({"IVON_ENV_FILE": filed("d.env", "A=1\nexport QWEN_BASE_URL http://box/v1\n")}, None, (), "cannot read QWEN_BASE_URL in IVON_ENV_FILE"),
            "shell syntax in file": ({"IVON_ENV_FILE": filed("f.env", "set QWEN_BASE_URL=http://box/v1\n")}, None, (), "cannot read QWEN_BASE_URL in IVON_ENV_FILE"),
            "PowerShell in file": ({"IVON_ENV_FILE": filed("g.env", "$env:QWEN_BASE_URL='http://box/v1'\n")}, None, (), "cannot read QWEN_BASE_URL in IVON_ENV_FILE"),
            "colon in file": ({"IVON_ENV_FILE": filed("h.env", "QWEN_BASE_URL: http://box/v1\n")}, None, (), "cannot read QWEN_BASE_URL in IVON_ENV_FILE"),
            "lower case in file": ({"IVON_ENV_FILE": filed("i.env", "qwen_base_url=http://box/v1\n")}, None, (), "cannot read QWEN_BASE_URL in IVON_ENV_FILE"),
            "two on a line in file": ({"IVON_ENV_FILE": filed("j.env", "A=1 QWEN_BASE_URL=http://box/v1\n")}, None, (), "cannot read QWEN_BASE_URL in IVON_ENV_FILE"),
            "open quote in file": ({"IVON_ENV_FILE": filed("k.env", "QWEN_BASE_URL=\"http://box/v1\nA=1\n")}, None, (), "cannot read QWEN_BASE_URL in IVON_ENV_FILE"),
            "swallowed by a quote in file": ({"IVON_ENV_FILE": filed("m.env", "NOTE=\"open\nQWEN_BASE_URL=http://box/v1\nEND=\"\n")}, None, (), "cannot read QWEN_BASE_URL in IVON_ENV_FILE"),
            "swallowed without a sign in file": ({"IVON_ENV_FILE": filed("n.env", "NOTE='open\n  export QWEN_BASE_URL http://box/v1'\n")}, None, (), "cannot read QWEN_BASE_URL in IVON_ENV_FILE"),
            "backend in file": ({"IVON_ENV_FILE": filed("l.env", "set IVON_API_URL=https://box\n")}, None, (), "cannot read IVON_API_URL in IVON_ENV_FILE"),
            "saved empty": ({}, '{"QWEN_BASE_URL": ""}', (), "QWEN_BASE_URL is empty"),
            "saved without scheme": ({}, '{"QWEN_BASE_URL": "box:9000"}', (), "QWEN_BASE_URL needs an HTTP(S) URL"),
            "saved number": ({}, '{"QWEN_BASE_URL": 3}', (), "invalid Ivon settings"),
            "saved not JSON": ({}, '{"QWEN_BASE_URL": "http://box/v1"', (), "invalid Ivon settings"),
            "empty flag": ({}, None, ("--qwen-base-url", ""), "--qwen-base-url needs an HTTP(S) URL"),
            "empty flag, saved server": ({}, '{"QWEN_BASE_URL": "http://box/v1"}', ("--qwen-base-url", ""), "--qwen-base-url needs an HTTP(S) URL"),
            "broken flag": ({}, None, ("--qwen-base-url", "http://[box"), "--qwen-base-url needs an HTTP(S) URL"),
        }
        for name, (env, saved, flags, sentence) in cases.items():
            for argv, status in ((("-p", "q"), 1), (("runner", "-p", "q"), 2)):
                with self.subTest(name, argv=argv), patch.dict(os.environ, env), patch.object(ivon_account, "RUNNER", False), \
                     patch("ivon.cli.choose_workspace", return_value=True), patch("ivon.native.run", side_effect=AssertionError("started")), \
                     patch.object(embed, "run_headless", side_effect=AssertionError("started")):
                    settings.unlink(missing_ok=True)
                    if saved is not None:
                        write_config(settings, saved)
                    code, out, err = self.ivon(*argv, *flags)
                    self.assertEqual((code, out), (2 if flags else status, ""))
                    self.assertIn(sentence, err)
                    if not flags:  # argparse shows the usage first
                        self.assertEqual((err[:6], err.count("\n")), ("ivon: ", 1), err)

    def test_a_file_may_mention_the_address_without_setting_it(self):
        env_file = self.base / "keys.env"
        os.environ.update(PROVIDER="qwen", MODEL="qwen4", IVON_ENV_FILE=str(env_file))
        for text in ("# QWEN_BASE_URL=http://old/v1\nQWEN_BASE_URL=http://box/v1\n", "A=1 # QWEN_BASE_URL was here\nexport QWEN_BASE_URL='http://box/v1' # mine\n",
                     "QWEN_BASE_URL=http://box/v1\nCOPY=${QWEN_BASE_URL}\nMY_QWEN_BASE_URL=x\n",
                     "api_base_url=/x\nAPI_BASE_URL=/x\nNOTE=\"see QWEN_BASE_URL\"\nNOTE2=see QWEN_BASE_URL and ivon_api_url\nQWEN_BASE_URL=http://box/v1\n"):
            env_file.write_text(text)
            with self.subTest(text), patch.dict(os.environ):
                load_env_file()
                self.assertEqual(providers.server_url("qwen"), "http://box/v1")

    def test_the_runner_takes_every_address_from_the_file_and_no_other_setting(self):
        env_file = self.base / "keys.env"
        env_file.write_text("TOGETHER_BASE_URL=http://proxy.example/v1\nPROVIDER=openai\n")
        os.environ.update(PROVIDER="together", MODEL="kimi-k3", IVON_ENV_FILE=str(env_file), TOGETHER_API_KEY=KEYS["TOGETHER_API_KEY"])
        seen = []
        with patch.object(ivon_account, "RUNNER", False), patch.object(embed, "run_headless", lambda *_, **__: seen.append(
                str(providers.make_provider().client.base_url)) or {"ok": True, "messages": []}):
            self.assertEqual((self.ivon("runner", "-p", "q")[0], seen), (0, ["http://proxy.example/v1/"]))

    def test_a_broken_ivon_address_does_not_stop_the_users_own_server(self):
        os.environ.update(PROVIDER="qwen", MODEL="qwen4", QWEN_BASE_URL="http://box/v1")
        for broken in ("", " ", "box:80"):
            seen = []

            def look(*_, **__):
                seen.append((str(providers.make_provider().client.base_url), ivon_account.active()))
                return {"ok": True, "messages": []} if argv[0] == "runner" else 0
            for argv in (("-p", "q"), ("runner", "-p", "q")):
                with self.subTest(broken, argv=argv), patch.dict(os.environ, {"IVON_API_URL": broken}), patch.object(ivon_account, "RUNNER", False), \
                     patch("ivon.cli.choose_workspace", return_value=True), patch("ivon.native.run", look), patch.object(embed, "run_headless", look):
                    self.assertEqual(self.ivon(*argv)[0], 0)
            self.assertEqual(seen, [("http://box/v1/", "")] * 2)

    def test_an_empty_server_is_filled_from_the_file_and_then_from_the_settings(self):
        env_file = self.base / "keys.env"
        os.environ.update(PROVIDER="qwen", MODEL="qwen4", QWEN_BASE_URL="", IVON_ENV_FILE=str(env_file))
        ivon_account.save("ivon_token", "a@b.c")
        self.save_settings(QWEN_BASE_URL="http://saved.example/v1")
        for text, server in (("QWEN_BASE_URL=http://filed.example/v1\n", "http://filed.example/v1/"), ("QWEN_BASE_URL=\n", "http://saved.example/v1/")):
            env_file.write_text(text)
            for argv in (("-p", "q"), ("runner", "-p", "q")):
                seen = []

                def look(*_, **__):
                    seen.append(str(providers.make_provider("qwen").client.base_url))
                    return {"ok": True, "messages": []} if argv[0] == "runner" else 0
                with self.subTest(text, argv=argv), patch.dict(os.environ), patch.object(ivon_account, "RUNNER", False), \
                     patch("ivon.cli.choose_workspace", return_value=True), patch("ivon.native.run", look), patch.object(embed, "run_headless", look):
                    self.assertEqual((self.ivon(*argv)[0], seen), (0, [server]))

    def test_a_broken_qwen_address_does_not_stop_another_provider(self):
        os.environ.update(PROVIDER="together", MODEL="kimi-k3", QWEN_BASE_URL="", TOGETHER_API_KEY=KEYS["TOGETHER_API_KEY"])
        with patch.object(ivon_account, "RUNNER", False), patch("ivon.cli.choose_workspace", return_value=True), \
             patch("ivon.native.run", return_value=0), patch.object(embed, "run_headless", return_value={"ok": True, "messages": []}):
            self.assertEqual((self.ivon("-p", "q")[0], self.ivon("runner", "-p", "q")[0]), (0, 0))

    def test_an_empty_provider_variable_does_not_hide_the_saved_provider(self):
        ivon_account.save("ivon_token", "a@b.c")
        self.save_settings(PROVIDER="together", MODEL="kimi-k3")
        os.environ.update(PROVIDER="", MODEL="", TOGETHER_API_KEY=KEYS["TOGETHER_API_KEY"])
        with patch("ivon.cli.choose_workspace", return_value=True), patch("ivon.native.run", lambda folder, args: ivon_terminal.apply_settings({}, headless=True) or 0):
            self.assertEqual(self.ivon("-p", "q")[0], 0)
            self.assertEqual((os.environ["PROVIDER"], os.environ.get("QWEN_BASE_URL")), ("together", None))

    def test_the_terminal_will_not_switch_to_a_server_it_cannot_use(self):
        ivon_account.save("ivon_token", "a@b.c")
        os.environ.update(PROVIDER="together", MODEL="kimi-k3", QWEN_BASE_URL="", TOGETHER_API_KEY=KEYS["TOGETHER_API_KEY"])
        self.assertEqual(display.refusal("qwen", "qwen4"), "QWEN_BASE_URL is empty; set it to your Qwen server, or unset it to use Ivon's service.")
        with self.assertRaisesRegex(ValueError, "QWEN_BASE_URL is empty"):
            ivon_terminal.apply_settings({"provider": "qwen", "model": "qwen4"})
        self.assertEqual((os.environ["PROVIDER"], os.environ["QWEN_BASE_URL"]), ("together", ""))
        os.environ.pop("QWEN_BASE_URL")
        os.environ["PROVIDER"] = "ollama"
        ivon_terminal.apply_settings({})
        self.assertIn("Unknown provider 'ollama'", ivon_terminal.STATE["notice"])

    def test_a_model_choice_never_erases_settings_it_cannot_read(self):
        write_config(config_dir() / "settings.json", '{"QWEN_BASE_URL": "http://box/v1"')
        ivon_terminal.save_choice({"provider": "together", "model": "kimi-k3", "effort": "low"})
        self.assertIn("http://box/v1", (config_dir() / "settings.json").read_text())

    def test_the_prompt_reaches_the_saved_server_and_not_ivon(self):
        with Stub() as private, Stub() as gateway:
            self.save_settings(QWEN_BASE_URL=private.url)
            env = {**os.environ, "PYTHONPATH": str(ROOT), "PROVIDER": "qwen", "AGENT_MAX_RETRIES": "0", "IVON_API_URL": gateway.url.removesuffix("/v1")}
            ivon_account.save("ivon_token", "a@b.c", env)
            for server, saved in ((private, True), (gateway, False)):
                if not saved:
                    (config_dir() / "settings.json").unlink()
                port = server.httpd.server_port
                hits = []
                handler = server.httpd.RequestHandlerClass
                with patch.object(handler, "do_POST", lambda request, real=handler.do_POST: (
                        hits.append((request.server.server_port, request.headers["Authorization"])), real(request))[1]):
                    done = subprocess.run([sys.executable, "-m", "ivon", "runner", "-p", "hello"], env=env, cwd=tempfile.gettempdir(),
                                          capture_output=True, text=True, timeout=60)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertTrue(hits)
                self.assertEqual(set(hits), {(port, "Bearer EMPTY" if saved else "Bearer ivon_token")})

    def test_the_runner_refuses_at_once_without_a_sign_in_or_a_server(self):
        os.environ.update(PROVIDER="qwen", MODEL="", TOGETHER_API_KEY=KEYS["TOGETHER_API_KEY"])
        sentence = "ivon: not signed in; run ivon login\n"
        second = ("--provider", "together", "--fallback-provider", "qwen", "--fallback-model", "qwen4")
        with patch.object(ivon_account, "RUNNER", False), patch("ivon.cli.choose_workspace", return_value=True), \
             patch("ivon.native.run", side_effect=AssertionError("started")), patch.object(embed, "run_headless", side_effect=AssertionError("started")):
            self.assertEqual(self.ivon("-p", "q"), (1, "", sentence))
            self.assertEqual(self.ivon("-p", "q", *second), (1, "", sentence))
            self.assertEqual(self.ivon("runner", "-p", "q"), (2, "", sentence))
            self.assertEqual(self.ivon("runner", "-p", "q", *second), (2, "", sentence))
        with patch.object(ivon_account, "RUNNER", False), patch.object(embed, "run_headless", side_effect=lambda *_, **__: {"ok": True, "messages": []}):
            os.environ.pop("FALLBACK_PROVIDER"), os.environ.pop("FALLBACK_MODEL")
            self.assertEqual(self.ivon("runner", "-p", "q", "--provider", "together")[0], 0)
            with patch.dict(os.environ, {"QWEN_BASE_URL": ivon_account.gateway(), "QWEN_API_KEY": "ivon_given"}):
                self.assertEqual(self.ivon("runner", "-p", "q")[0], 0)
                self.assertEqual(providers.make_provider("qwen").client.api_key, "ivon_given")

    def test_a_sign_out_during_a_run_does_not_send_the_prompt_elsewhere(self):
        with patch.object(ivon_account, "RUNNER", True), self.assertRaisesRegex(ValueError, "^not signed in; run ivon login$"):
            self.client()
        os.environ["FALLBACK_PROVIDER"] = " Qwen"  # as make_provider reads it
        with patch.object(ivon_account, "RUNNER", False), patch.object(embed, "run_headless", side_effect=AssertionError("started")):
            self.assertEqual(self.ivon("runner", "-p", "q", "--provider", "together")[0], 2)

    def test_qwen4_covers_for_another_model_as_the_signed_in_account(self):
        ivon_account.save("ivon_token", "a@b.c")
        os.environ.update(PROVIDER="together", TOGETHER_API_KEY=KEYS["TOGETHER_API_KEY"])
        seen = []

        def look(*_, **__):
            client = providers.make_provider().secondary.client
            seen.append((str(client.base_url), client.api_key))
            return 0
        with patch("ivon.cli.choose_workspace", return_value=True), patch("ivon.native.run", look):
            self.assertEqual(self.ivon("-p", "q", "--model", "kimi-k3", "--fallback-provider", "qwen", "--fallback-model", "qwen4")[0], 0)
        self.assertEqual(seen, [(ivon_account.gateway() + "/", "ivon_token")])

    def test_a_token_a_server_quotes_is_never_printed(self):
        token = "ivon_" + "s3cretvalue" * 3
        ivon_account.save(token, "a@b.c")
        os.environ.update(PROVIDER="qwen", MODEL="qwen4", AGENT_MAX_RETRIES="0")

        def refuse(*_, **__):
            raise APIStatusError(f"Invalid key {token}", response=httpx.Response(401, request=httpx.Request("POST", "https://x.example")), body={"message": token})
        client = Mock(post=refuse)
        client.chat.completions.with_raw_response.create = refuse
        long = [{"role": role, "content": f"{n} " + "word " * 3000} for n in range(12) for role in ("user", "assistant")]
        with patch.object(ivon_account, "RUNNER", True), patch.object(providers, "OpenAI", return_value=client):
            for history in ([], long):  # the second fails while counting tokens, before any generation
                out, err = io.StringIO(), io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    result = embed.run_headless("hi", history=history, on_event=lambda event: print(json.dumps(event)))
                self.assertIn("Invalid key [sign-in token]", result["error"])
                self.assertNotIn(token, out.getvalue() + err.getvalue() + str(result))

    def test_a_saved_retired_model_is_explained_and_not_sent(self):
        os.environ.update(KEYS)
        sentence = "fireworks no longer serves deepseek-v4-flash; use "
        self.save_settings(PROVIDER="fireworks", MODEL="deepseek-v4-flash")
        for name in ("PROVIDER", "MODEL"):
            os.environ.pop(name)
        with patch("ivon.cli.choose_workspace", return_value=True), patch("ivon.native.run", lambda folder, args: ivon_terminal.apply_settings({}, headless=True)):
            code, out, err = self.ivon("-p", "q")
        self.assertEqual((code, out), (1, ""))
        self.assertTrue(err.startswith("ivon: " + sentence) and err.count("\n") == 1, err)
        os.environ.update(PROVIDER="fireworks", MODEL="deepseek-v4-flash")
        ivon_terminal.apply_settings({})
        self.assertIn(sentence, ivon_terminal.STATE["notice"])
        os.environ.update(PROVIDER="fireworks", MODEL="deepseek-v4-flash", FIREWORKS_BASE_URL="http://127.0.0.1:9/v1", TOGETHER_BASE_URL="http://127.0.0.1:9/v1")
        with patch.object(ivon_account, "RUNNER", False):
            code, out, err = self.ivon("runner", "-p", "q")
        self.assertEqual((code, json.loads(out)["failed_attempts"]), (1, 0))
        self.assertTrue(json.loads(out)["error"].startswith("ValueError: " + sentence), out)

    def test_ivons_own_service_no_longer_serves_the_older_qwen(self):
        ivon_account.save("ivon_token", "a@b.c")
        with self.assertRaisesRegex(ValueError, "Ivon no longer serves qwen3.5-9b; use qwen4"):
            ivon_terminal.apply_settings({"provider": "qwen", "model": "qwen3.5-9b"}, headless=True)
        os.environ["QWEN_BASE_URL"] = "http://box.example:9000/v1"  # a user's own server may serve any model
        ivon_terminal.apply_settings({"provider": "qwen", "model": "qwen3.5-9b"}, headless=True)
        self.assertEqual(os.environ["MODEL"], "qwen3.5-9b")


if __name__ == "__main__":
    unittest.main()
