"""Headless provider overrides; local stubs only, no inference service calls."""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent_loop import embed, ivon_terminal, providers
from ivon.cli import main
from tests.test_headless import Stub, Model, FAKE, ROOT


class OverrideTests(unittest.TestCase):
    def test_provider_model_effort_override_and_environment_restore(self):
        seen = {}
        def run(*args, **kw):
            seen.update(provider=os.getenv("PROVIDER"), model=os.getenv("MODEL"), effort=os.getenv("REASONING_EFFORT"))
            return {"ok": True, "answer": "ok", "messages": []}
        with patch.dict(os.environ, {"PROVIDER": "qwen", "MODEL": "old", "REASONING_EFFORT": "high"}), patch.object(embed, "run_headless", run), redirect_stdout(io.StringIO()):
            self.assertEqual(main(["runner", "-p", "q", "--provider", "together", "--model", "deepseek-v4.1-flash", "--effort", "low"]), 0)
            self.assertEqual((os.environ["PROVIDER"], os.environ["MODEL"], os.environ["REASONING_EFFORT"]), ("qwen", "old", "high"))
        self.assertEqual(seen, {"provider": "together", "model": "deepseek-v4.1-flash", "effort": "low"})

    def test_provider_only_does_not_inherit_another_providers_model(self):
        with patch.dict(os.environ, {"PROVIDER": "qwen", "MODEL": "qwen4"}), patch.object(embed, "_cli", lambda args: os.environ["MODEL"]):
            self.assertEqual(embed.cli(["-p", "q", "--provider", "openai"]), "gpt-5.4-nano")

    def test_project_print_override_skips_ivon_login(self):
        with patch.dict(os.environ, {"XDG_CONFIG_HOME": tempfile.mkdtemp(), "PROVIDER": "qwen"}), patch("ivon.cli.choose_workspace", return_value=True), patch("agent_loop.ivon_account.required", side_effect=AssertionError("login")), patch("ivon.native.run", return_value=0) as run:
            self.assertEqual(main(["-p", "q", "--provider", "openai", "--model", "gpt-6-luna"]), 0)
            self.assertEqual(run.call_args.args[1].model, "gpt-6-luna")

    def test_project_print_settings_honor_hosted_models(self):
        with patch.dict(os.environ, {"PROVIDER": "together", "MODEL": "deepseek-v4.1-flash"}), patch.object(ivon_terminal, "saved_choice", return_value={}):
            ivon_terminal.apply_settings({}, headless=True)
            self.assertEqual((ivon_terminal.active_provider(), ivon_terminal.active_model()), ("together", "deepseek-v4.1-flash"))

    def test_ivon_print_with_mcp_streams_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp, Stub() as stub:
            cfg = Path(tmp)/"mcp.json"
            cfg.write_text(json.dumps({"mcpServers": {"fake": {"command": sys.executable, "args": [FAKE]}}}))
            history = Path(tmp)/"history.json"
            env = {k:v for k,v in os.environ.items() if not k.startswith(("PROVIDER", "MODEL", "QWEN_", "FALLBACK", "REASONING_"))}
            env.update(PYTHONPATH=str(ROOT), FALLBACK="none", AGENT_MAX_RETRIES="0")
            args = [sys.executable, "-m", "ivon", "-p", "use echo footage", "--mcp-config", str(cfg), "--output-format", "stream-json", "--qwen-base-url", stub.url, "--effort", "off", "--history-out", str(history)]
            for extra in ([], ["--history-in", str(history)]):
                result = subprocess.run(args+extra, cwd=tmp, env=env, text=True, capture_output=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                events = [json.loads(line) for line in result.stdout.splitlines()]
                self.assertEqual((events[0]["provider"], events[0]["model"]), ("qwen", "qwen4"))
                self.assertIn('echo: footage', events[-1]["answer"])
                self.assertNotIn("shell_run", events[0]["tools"])
            self.assertTrue(all(r["model"] == "qwen4" for r in Model.requests))
            self.assertTrue(all(r["chat_template_kwargs"]["enable_thinking"] is False for r in Model.requests))


class FallbackTests(unittest.TestCase):
    def test_failure_before_stream_falls_back_and_counts_usage(self):
        from unittest.mock import Mock
        from agent_loop.providers import _httpx as httpx
        from openai import APIConnectionError
        primary, secondary = Mock(), Mock()
        primary.generate.side_effect = APIConnectionError(request=httpx.Request("POST", "https://qwen.example"))
        secondary.generate.return_value = providers.ModelTurn(text="ok", tool_calls=None, usage=None, stop_reason="completed")
        wrapped = providers.ModelFallbackProvider(primary, secondary, "qwen", "together", "deepseek-ai/DeepSeek-V4.1-Flash")
        result = wrapped.generate([], "qwen4", [], thinking=True)
        self.assertEqual(result.usage.fallback_calls, 1)
        self.assertEqual(secondary.generate.call_args.args[1], "deepseek-ai/DeepSeek-V4.1-Flash")
        self.assertIsNone(secondary.generate.call_args.kwargs["thinking"])

    def test_partial_response_or_request_error_never_falls_back(self):
        from unittest.mock import Mock
        from agent_loop.providers import _httpx as httpx
        from openai import APIConnectionError
        primary, secondary = Mock(), Mock()
        def partial(*args, **kw):
            kw["on_tool_call"]("done", "function_call")
            raise APIConnectionError(request=httpx.Request("POST", "https://qwen.example"))
        wrapped = providers.ModelFallbackProvider(primary, secondary, "qwen", "together", "deepseek-v4.1-flash")
        primary.generate.side_effect = partial
        with self.assertRaises(APIConnectionError):
            wrapped.generate([], "qwen4", [], on_tool_call=lambda *a: None)
        primary.generate.side_effect = ValueError("invalid schema")
        with self.assertRaises(ValueError):
            wrapped.generate([], "qwen4", [])
        secondary.generate.assert_not_called()


class FallbackWiringTests(unittest.TestCase):
    def test_cli_fallback_flags_are_scoped_to_the_run(self):
        with patch.dict(os.environ, {"FALLBACK_PROVIDER": "", "FALLBACK_MODEL": ""}), patch.object(embed, "_cli", lambda args: (os.getenv("FALLBACK_PROVIDER"), os.getenv("FALLBACK_MODEL"))):
            self.assertEqual(main(["runner", "-p", "q", "--fallback-provider", "together", "--fallback-model", "deepseek-v4.1-flash"]), ("together", "deepseek-v4.1-flash"))
            self.assertEqual(os.environ["FALLBACK_MODEL"], "")

    def test_explicit_fallback_builds_two_providers_and_resolves_the_alias(self):
        from unittest.mock import Mock
        primary, secondary = Mock(), Mock()
        with patch.dict(os.environ, {"PROVIDER": "qwen", "MODEL": "qwen4", "FALLBACK_PROVIDER": "together", "FALLBACK_MODEL": "deepseek-v4.1-flash"}), patch.object(providers, "_make_provider", side_effect=[primary, secondary]) as factory:
            wrapped = providers.make_provider()
            self.assertIsInstance(wrapped, providers.ModelFallbackProvider)
            self.assertEqual(wrapped.model, "deepseek-ai/DeepSeek-V4.1-Flash")
            self.assertEqual([c.args[0] for c in factory.call_args_list], ["qwen", "together"])
            self.assertTrue(all(c.kwargs["platform_fallback"] is False for c in factory.call_args_list))
