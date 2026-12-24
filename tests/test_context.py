# AI_OWNED
"""Offline response budgets and conversation rollover: run inside ./run.sh."""
import importlib
import io
import json
import os
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agent_loop.runtime import DockerRuntime
from agent_loop.context import ContextBudget, model_limits, work_record
from agent_loop.loop import AgentRun
from agent_loop.providers import ChatProvider, OpenAIProvider, ModelTurn, Usage, ToolCall, model_spec, resendable, resendable_arguments
from tests.test_providers import FakeClient, pair, status_error
from voice import bridge

loop = importlib.import_module('agent_loop.loop')


class ResponseBudgetTests(unittest.TestCase):
    def test_thinking_defaults_on_and_explicit_off_is_respected(self):
        with patch.dict(os.environ, {}, clear=True):
            for backend, model in [('qwen', 'qwen3.5-9b'), ('fireworks', 'deepseek-v4-pro')]:
                client = FakeClient()
                provider = ChatProvider(backend, client=client)
                provider.generate([], model, None, max_output_tokens=8192)
                if backend == 'qwen':
                    self.assertTrue(client.seen['extra_body']['chat_template_kwargs']['enable_thinking'])
                else:
                    self.assertNotEqual(client.seen['reasoning_effort'], 'none')
                provider.generate([], model, None, thinking=False)
                if backend == 'qwen':
                    self.assertFalse(client.seen['extra_body']['chat_template_kwargs']['enable_thinking'])
                else:
                    self.assertEqual(client.seen['reasoning_effort'], 'none')
            client = Mock()
            provider = OpenAIProvider(client=client)
            with patch.object(provider, '_to_turn', return_value=None):
                provider.generate([], 'gpt-5.4-nano', None)
                self.assertEqual(client.responses.create.call_args.kwargs['reasoning'], {'effort': 'high'})
                provider.generate([], 'gpt-5.4-nano', None, thinking=False)
                self.assertEqual(client.responses.create.call_args.kwargs['reasoning'], {'effort': 'none'})
        with patch.dict(os.environ, {'QWEN_THINKING': '0'}, clear=True):
            self.assertFalse(ChatProvider('qwen', client=FakeClient()).thinking)
            self.assertTrue(ChatProvider('fireworks', client=FakeClient()).thinking)

    def test_chat_override_is_per_call_and_survives_fallback(self):
        client = FakeClient()
        provider = ChatProvider('qwen', client=client, max_output_tokens=8192, thinking=True)
        provider.generate([], 'qwen3.5-9b', None, max_output_tokens=128, thinking=False)
        self.assertEqual(client.seen['max_tokens'], 128)
        self.assertFalse(client.seen['extra_body']['chat_template_kwargs']['enable_thinking'])
        provider.generate([], 'qwen3.5-9b', None)
        self.assertEqual(client.seen['max_tokens'], 8192)
        self.assertTrue(client.seen['extra_body']['chat_template_kwargs']['enable_thinking'])
        fallback, client = pair(status_error(503))
        fallback.generate([], 'accounts/fireworks/models/glm-5p3-flash', None, max_output_tokens=128)
        self.assertEqual(client.seen['max_tokens'], 128)

    def test_responses_override_and_validation(self):
        client = Mock()
        provider = OpenAIProvider(client=client)
        with patch.object(provider, '_to_turn', return_value=None):
            provider.generate([], 'gpt-5-nano', None, max_output_tokens=128)
            self.assertEqual(client.responses.create.call_args.kwargs['max_output_tokens'], 128)
            provider.generate([], 'gpt-5-nano', None)
            self.assertNotIn('max_output_tokens', client.responses.create.call_args.kwargs)
            for invalid in (True, 0, -1, 1.5, '128', 65537):
                with self.assertRaises(ValueError):
                    provider.generate([], 'gpt-5-nano', None, max_output_tokens=invalid)

    def test_limits_follow_model_provider_fallback_and_custom_deployment(self):
        with patch.dict(os.environ, {'PROVIDER': 'qwen', 'MODEL': '', 'QWEN_MODEL': 'qwen3.5-9b'}, clear=True):
            self.assertEqual(model_limits()[0], 32768)
        with patch.dict(os.environ, {'PROVIDER': 'together', 'MODEL': 'qwen-3.7-plus', 'FALLBACK': 'fireworks'}, clear=True):
            self.assertEqual(model_limits()[0], 262144)
        with patch.dict(os.environ, {'PROVIDER': 'qwen', 'MODEL': 'custom'}, clear=True):
            self.assertEqual(model_limits()[0], 32768)
            os.environ['CONTEXT_WINDOW_TOKENS'] = '16384'
            self.assertEqual(model_limits()[0], 16384)

    def test_threshold_uses_input_usage_and_reserves_output(self):
        messages = [{'role': 'system', 'content': 'rules'}, {'role': 'user', 'content': 'old'},
                    {'role': 'assistant', 'content': 'old reply'}, {'role': 'user', 'content': 'new'}]
        budget = ContextBudget('auto-clear', window=2000)
        budget.observe(messages, [], Usage(input_tokens=1660, cached_input_tokens=1500))
        self.assertFalse(budget.prepare(messages, [], 3, 128))
        self.assertTrue(budget.prepare(messages, [], 3, 140))  # exactly 90%
        self.assertEqual([m['content'] for m in messages], ['rules', 'new'])
        self.assertIsNone(budget.anchor)

    def test_clear_preserves_current_tools_and_under_budget_compaction_preserves_history(self):
        current = [{'role': 'user', 'content': 'new'},
                   {'type': 'function_call', 'call_id': 'x', 'name': 'fs_read', 'arguments': '{}'},
                   {'type': 'function_call_output', 'call_id': 'x', 'output': 'result'}]
        messages = [{'role': 'system', 'content': 'rules'}, {'role': 'user', 'content': '中' * 800}, *current]
        before = deepcopy(messages)
        view, cleared = ContextBudget('compaction', window=2000).request(messages, [], 2, 128, None, None)
        self.assertFalse(cleared)
        self.assertEqual(view, before)
        self.assertEqual(messages, before)
        self.assertTrue(ContextBudget('auto-clear', window=2000).prepare(messages, [], 2, 128))
        self.assertEqual(messages[1:], current)

    def test_oversized_current_turn_or_tool_schema_is_rejected(self):
        budget = ContextBudget('auto-clear', window=2000)
        for messages, schema in (([{'role': 'user', 'content': 'x' * 2000}], []),
                                 ([{'role': 'user', 'content': 'hello'}], [{'description': 'x' * 2000}])):
            with self.assertRaisesRegex(ValueError, 'too large'):
                budget.prepare(messages, schema, 1, 128)

    def test_actual_loop_limits_every_step_and_drops_previous_turns(self):
        requests = []
        def generate(**kwargs):
            requests.append(deepcopy(kwargs))
            call = ToolCall('x', 'fs_read' if len(requests) == 1 else 'done', '{}')
            return ModelTurn(None, [call], Usage(input_tokens=100), 'tool_calls')
        registry = Mock()
        registry.schema.return_value = []
        registry.execute.return_value = SimpleNamespace(metadata={}, ok=True, output='short answer', to_model_output=lambda: 'result')
        history = [{'role': 'system', 'content': 'old rules'}, {'role': 'user', 'content': 'x' * 4000}]
        with patch.object(loop, 'generate', side_effect=generate), patch.object(loop, 'build_registry', return_value=registry):
            run = loop.agent_loop('new request', DockerRuntime(), history=history, system_prompt='rules', verbose=False,
                                  max_output_tokens=128, context_budget=ContextBudget('auto-clear', window=3000))
        self.assertTrue(run.ok)
        self.assertTrue(run.history_cleared)
        self.assertEqual(len(requests), 2)
        self.assertTrue(all(r['max_output_tokens'] == 128 for r in requests))
        self.assertEqual(requests[0]['messages'][1]['content'], 'new request')
        self.assertEqual(requests[1]['messages'][-1]['type'], 'function_call_output')

    def test_large_tool_result_clears_old_turns_without_replaying_current_work(self):
        requests = []
        def generate(**kwargs):
            requests.append(deepcopy(kwargs['messages']))
            call = ToolCall('x', 'fs_read' if len(requests) == 1 else 'done', '{}')
            return ModelTurn(None, [call], Usage(input_tokens=1800), 'tool_calls')
        registry = Mock()
        registry.schema.return_value = []
        registry.execute.return_value = SimpleNamespace(metadata={}, ok=True, output='answer', to_model_output=lambda: 'x' * 1000)
        history = [{'role': 'system', 'content': 'rules'}, {'role': 'user', 'content': 'old'}]
        with patch.object(loop, 'generate', side_effect=generate), patch.object(loop, 'build_registry', return_value=registry):
            run = loop.agent_loop('new', DockerRuntime(), history=history, system_prompt='rules', verbose=False,
                                  max_output_tokens=128, context_budget=ContextBudget('auto-clear', window=3000))
        self.assertTrue(run.ok)
        self.assertTrue(run.history_cleared)
        self.assertEqual(registry.execute.call_count, 2)
        self.assertEqual(requests[0][1]['content'], 'old')
        self.assertEqual(requests[1][1]['content'], 'new')
        self.assertEqual(requests[1][-2]['call_id'], requests[1][-1]['call_id'])

    def test_bridge_turn_overrides_do_not_leak_and_interrupt_survives_clear(self):
        calls = []
        def fake_loop(prompt, runtime, **kwargs):
            calls.append((prompt, kwargs))
            return AgentRun([{'role': 'system', 'content': 'rules'}, {'role': 'user', 'content': prompt},
                             {'role': 'assistant', 'content': 'x' * 20000}], 'done', 1)
        events = [ {'type': 'clock', 'max_output_tokens': 128, 'mode': 'auto-clear'},
                   {'type': 'prompt', 'text': 'first'},
                   {'type': 'heard', 'text': 'heard fragment'},
                   {'type': 'prompt', 'text': 'second', 'max_output_tokens': 256},
                   {'type': 'prompt', 'text': 'third'},
                   {'type': 'prompt', 'text': 'invalid', 'max_output_tokens': True}]
        registry = Mock()
        registry.schema.return_value = []
        with patch.dict(os.environ, {'PROVIDER': 'qwen', 'MODEL': '', 'CONTEXT_WINDOW_TOKENS': '16000'}), \
             patch.object(bridge, 'agent_loop', side_effect=fake_loop), patch.object(bridge, 'build_registry', return_value=registry), \
             patch.object(bridge, 'emit') as emit:
            bridge.serve(io.StringIO('\n'.join(map(json.dumps, events))), None)
        self.assertEqual([kw['max_output_tokens'] for _, kw in calls], [128, 256, 128])
        self.assertTrue(all(kw.get('thinking') is None for _, kw in calls))
        self.assertIsNone(calls[1][1]['history'])
        self.assertIn('heard fragment', calls[1][0])
        self.assertIn('second', calls[1][0])
        self.assertTrue(any(c.args[0]['type'] == 'context_cleared' for c in emit.call_args_list))
        self.assertFalse(emit.call_args.args[0]['ok'])


class WorkRecordTests(unittest.TestCase):
    """What a summary may not lose: a run of 2026-12-23 forgot every MCP command that had worked and did them again."""
    @staticmethod
    def ran(command, stdout='', code=0, name='mcp__lemon__execute'):
        body = json.dumps({'ok': code == 0, 'result': {'exit_code': code, 'stdout': stdout, 'stderr': 'boom' if code else '', 'limited': False}})
        return [{'type': 'function_call', 'call_id': command, 'name': name, 'arguments': json.dumps({'command': command})},
                {'type': 'function_call_output', 'call_id': command, 'output': body if code == 0 else 'error: ' + body}]

    def test_mcp_commands_are_recorded_by_what_they_did(self):
        script = ("cd /workspace/research && python3 - <<'EOF'\nimport urllib.request\n"
                  "d = urllib.request.urlopen('https://patents.google.com/patent/US1219881A/en').read()\n"
                  "open('zipper.html', 'wb').write(d)\nEOF")
        record = work_record([*self.ran(script, 'saved 91233 bytes'), *self.ran('rgba whoami', 'user_id: 1'), *self.ran('curl x', code=127)])
        self.assertIn('https://patents.google.com/patent/US1219881A/en zipper.html: exit 0, saved 91233 bytes', record)
        self.assertIn('rgba whoami: exit 0, user_id: 1', record)
        self.assertIn('Recent failures: curl x: error: exit 127, boom', record)
        self.assertNotIn('urllib', record)

    def test_a_result_that_was_cut_off_still_reads_as_a_result(self):
        call, result = self.ran('cat page.txt', 'line "one"\nline two ' * 2000)
        result['output'] = result['output'][:8000] + '\n... [truncated 9000 chars]'
        self.assertIn('cat page.txt: exit 0, line "one" line two line "one"', work_record([call, result]))

    def test_a_repeated_command_does_not_push_out_the_others(self):
        items = [item for n in range(4) for item in self.ran(f'step {n}')] + self.ran('poll') * 20
        record = work_record(items)
        self.assertEqual(record.count('poll'), 1)
        self.assertLess(record.index('step 0'), record.index('step 3'))
        self.assertEqual(work_record(self.ran('rgba whoami', name='mcp__rgba__query')), '')


class SummaryFrequencyTests(unittest.TestCase):
    def test_a_summary_leaves_room_for_many_more_steps(self):
        for provider, model in (('qwen', 'qwen4'), ('together', 'kimi-k3')):  # Kimi always reasons, so its handoff is given more room
            with self.subTest(model=model), patch.dict(os.environ, {'PROVIDER': provider, 'MODEL': model}):
                self.check_frequency()

    def check_frequency(self):
        budget = ContextBudget(window=32_768, output=4096)
        messages = [{'role': 'system', 'content': 'rules'}, {'role': 'user', 'content': 'task ' * 2000}]
        notes, summaries, calls = [], [], 0
        def summarize(**kwargs):
            notes.append(kwargs['messages'][0]['content'])
            return ModelTurn('note', None, None, 'completed')
        for step in range(60):
            messages += [{'type': 'function_call', 'call_id': str(step), 'name': 'x', 'arguments': '{}'},
                         {'type': 'function_call_output', 'call_id': str(step), 'output': 'y' * 3000}]
            view, _ = budget.request(messages, [], 1, 4096, summarize, None)
            calls, before = budget.summary_calls, calls
            if calls > before:  # one summary may take several calls
                summaries.append(step)
                self.assertLessEqual(budget.size(view, [], bytes_per_token=3) + 4096, 32_768 * 0.5)
            self.assertEqual(view[-1]['call_id'], str(step))
        self.assertGreaterEqual(min(b - a for a, b in zip(summaries, summaries[1:])), 10)
        self.assertIn('source URL', notes[0])


class OutputRoomTests(unittest.TestCase):
    def sent(self, window):
        limits = []
        def generate(**kwargs):
            limits.append(kwargs.get('max_output_tokens'))
            return ModelTurn('done', None, None, 'completed')
        with patch.dict(os.environ, {'PROVIDER': 'qwen', 'MODEL': 'qwen4', 'CONTEXT_WINDOW_TOKENS': str(window)}), patch.object(loop, 'generate', generate):
            for name in ('MAX_OUTPUT_TOKENS', 'QWEN_MAX_OUTPUT_TOKENS'):
                os.environ.pop(name, None)
            loop.agent_loop('hi', None, system_prompt='rules', verbose=False, builtins=False, allow_text=True)
        return limits

    def test_qwen_4_has_room_to_finish_reasoning_unless_the_window_is_narrow(self):
        self.assertEqual(model_spec('qwen4', 'qwen').max_output, 12_288)
        self.assertEqual(self.sent(262_144), [None])  # the catalog's own limit applies
        self.assertEqual(self.sent(32_768), [8192])


class QwenCountingTests(unittest.TestCase):
    def test_native_count_controls_trigger_cut_and_final_fit(self):
        history = [{'role': 'system', 'content': 'rules'}, {'role': 'user', 'content': 'old'},
                   {'role': 'assistant', 'content': 'finished'}, {'role': 'user', 'content': 'continue'}]
        provider = ChatProvider('qwen', client=Mock())
        budget = ContextBudget(window=32768, output=512)
        # A small local estimate cannot override the serving tokenizer or its smaller model window.
        budget.observe(history, [], Usage(input_tokens=100))
        provider.count_qwen_tokens = Mock(side_effect=lambda items, *a, **kw: (
            (3600 if not any('Historical handoff' in str(item) for item in items) else 1000), 4096))
        view, cleared = budget.request(history, [], 3, 512,
                                       lambda **kw: ModelTurn('Prior work done.', [], None, 'completed'),
                                       provider, thinking=False)
        self.assertFalse(cleared)
        self.assertIn('Prior work done.', str(view))
        counts = provider.count_qwen_tokens.call_args_list
        self.assertGreaterEqual(len(counts), 3)
        self.assertEqual(counts[-1].args[0], view)
        self.assertTrue(all(call.kwargs['thinking'] is False for call in counts))

    def test_large_byte_estimate_does_not_force_handoff_when_tokenizer_says_it_fits(self):
        history = [{'role':'system', 'content':'rules'}, {'role':'user', 'content':'A' * 15000}]
        provider = ChatProvider('qwen', client=Mock())
        provider.count_qwen_tokens = Mock(return_value=(1200, 4096))
        budget = ContextBudget(window=4096, output=512)
        view, _ = budget.request(history, [], 1, 512, None, provider)
        self.assertEqual(view, history)
        provider.count_qwen_tokens.assert_called_once()

    def test_vision_reserve_preserves_the_actual_request(self):
        history = [{'role': 'system', 'content': 'rules'}, {'role': 'user', 'content': [
            {'type': 'input_text', 'text': 'Inspect'}, {'type': 'input_image', 'image_url': 'data:image/jpeg;base64,AAAA'}]}]
        provider = ChatProvider('qwen', client=Mock())
        provider.count_qwen_tokens = Mock(return_value=(100, 8192))
        view, _ = ContextBudget(window=8192).request(history, [], 1, 100, None, provider)
        self.assertEqual(view, history)
        stripped = provider.count_qwen_tokens.call_args.args[0]
        self.assertIn('Inspect', str(stripped))
        self.assertNotIn('data:image', str(stripped))
        with self.assertRaisesRegex(ValueError, 'too large'):
            ContextBudget(window=4000).request(history, [], 1, 100, None, provider)

    def test_unsupported_tokenizer_uses_conservative_budget_and_malformed_counts_fail(self):
        messages = [{'role': 'system', 'content': 'rules'}, {'role': 'user', 'content': 'A' * 3000}]
        provider = ChatProvider('qwen', client=Mock())
        budget = ContextBudget(window=2400, output=100)
        for code in (404, 503):
            provider.client.post.side_effect = status_error(code)
            with self.assertWarnsRegex(RuntimeWarning, 'conservative'), self.assertRaisesRegex(ValueError, 'too large'):
                budget.request(messages, [], 1, 100, None, provider)
        provider.client.post.side_effect = None
        for response in ({'count': 3, 'tokens': [9], 'max_model_len': 32768},
                         {'count': 1, 'tokens': [7], 'max_model_len': 0}):
            provider.client.post.return_value = response
            with self.assertRaisesRegex(ValueError, 'Malformed'):
                budget.request(messages, [], 1, 100, None, provider)


class TruncatedCallTests(unittest.TestCase):
    """A tool call cut off by the output limit (seen live 2026-09-09: `done` with a whole
    program in it, at 128 tokens) must neither poison the next request nor be retried
    verbatim."""
    CUT = '{"answer": "here is the program:\\n```python\\nimport csv'

    def test_invalid_arguments_are_resent_as_json_and_valid_ones_untouched(self):
        self.assertEqual(resendable_arguments('{"a": 1}'), '{"a": 1}')
        wrapped = json.loads(resendable_arguments(self.CUT))
        self.assertEqual(wrapped, {'truncated': self.CUT})
        items = [{'role': 'user', 'content': 'x'},
                 {'type': 'function_call', 'call_id': 'c1', 'name': 'done', 'arguments': self.CUT},
                 {'type': 'function_call_output', 'call_id': 'c1', 'output': 'error: not JSON'}]
        sent = resendable(items)
        self.assertEqual(items[1]['arguments'], self.CUT)  # history keeps what the model said
        json.loads(sent[1]['arguments'])
        self.assertEqual(resendable('plain prompt'), 'plain prompt')
        chat = ChatProvider._to_chat_messages(items)
        json.loads(chat[1]['tool_calls'][0]['function']['arguments'])

    def test_loop_tells_the_model_what_was_cut_off_and_where_long_output_goes(self):
        requests = []
        def generate(**kwargs):
            requests.append(deepcopy(kwargs['messages']))
            if len(requests) == 1:
                return ModelTurn(None, [ToolCall('c1', 'done', self.CUT)], Usage(input_tokens=10, output_tokens=128), 'incomplete')
            return ModelTurn(None, [ToolCall('c2', 'done', '{"answer": "It is in weather.py and it ran."}')], Usage(input_tokens=10), 'tool_calls')
        registry = Mock()
        registry.schema.return_value = []
        def execute(call):
            ok = call.id == 'c2'
            out = 'It is in weather.py and it ran.' if ok else "arguments for 'done' are not valid JSON"
            return SimpleNamespace(metadata={}, ok=ok, output=out, to_model_output=lambda: out)
        registry.execute.side_effect = execute
        with patch.object(loop, 'generate', side_effect=generate), patch.object(loop, 'build_registry', return_value=registry):
            run = loop.agent_loop('write me a program', DockerRuntime(), system_prompt='rules', verbose=False, max_output_tokens=128)
        self.assertTrue(run.ok)
        self.assertEqual(run.answer, 'It is in weather.py and it ran.')
        self.assertEqual(len(requests), 2)
        second = requests[1]
        self.assertEqual(second[-1]['role'], 'user')
        self.assertIn('128 tokens', second[-1]['content'])
        self.assertIn('file', second[-1]['content'])
        self.assertEqual(second[-2]['type'], 'function_call_output')
        self.assertEqual(second[-3]['arguments'], self.CUT)
        # A clean turn under the limit gets no nudge.
        self.assertFalse(any(m.get('role') == 'user' and 'cut off' in m.get('content', '') for m in requests[0]))


if __name__ == '__main__':
    unittest.main()
