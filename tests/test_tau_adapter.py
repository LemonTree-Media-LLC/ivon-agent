# AI_OWNED
"""Exercise the real loop and tau message/tool contracts at a fake provider boundary."""
import importlib
import json
import os
import unittest
from unittest.mock import patch

if importlib.util.find_spec('tau2') is None:
    raise unittest.SkipTest('Run tau adapter tests with evals.tau.bootstrap')

from agent_loop.providers import ModelTurn, Usage
from agent_loop.tools import ToolCall as NativeCall
from evals.tau.adapter import NativeLoopAgent, factory
from evals.tau.context import TokenizedBudget
from tau2.data_model.message import ToolMessage, MultiToolMessage, UserMessage
from tau2.environment.tool import as_tool

loop = importlib.import_module('agent_loop.loop')


def turn(name, arguments, call_id='call'):
    return ModelTurn(text='', tool_calls=[NativeCall(call_id, name, json.dumps(arguments))],
                     usage=Usage(input_tokens=100, output_tokens=10), stop_reason='tool_calls')


class ScriptedProvider:
    def __init__(self, turns):
        self.turns = iter(turns)
        self.requests = []

    def generate(self, messages, model, tools, **kwargs):
        self.requests.append((list(messages), tools, kwargs))
        return next(self.turns)


@as_tool
def lookup(value: str) -> str:
    """Look up a value."""
    raise AssertionError('The adapter must never execute tau tools itself')


class TauAdapterTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {'PROVIDER': 'qwen', 'MODEL': 'qwen4',
                              'FALLBACK': 'none', 'CONTEXT_WINDOW_TOKENS': '32768'})
        self.env.start()
        self.addCleanup(self.env.stop)

    def agent(self):
        agent = NativeLoopAgent([lookup], 'Use verified facts.', wait_seconds=3)
        self.addCleanup(agent.stop)
        return agent, agent.get_init_state()

    def test_domain_execution_owned_by_tau_and_history_survives_user_reply(self):
        p = ScriptedProvider([turn('lookup', {'value': 'account'}, 'one'),
                              turn('done', {'answer': 'Please confirm.'}),
                              turn('done', {'answer': 'Confirmed.'})])
        agent, state = self.agent()
        with patch.object(loop, 'make_provider', return_value=p):
            out, state = agent.generate_next_message(UserMessage.text('Find my account'), state)
            self.assertEqual(out.tool_calls[0].id, 'one')
            self.assertIsNone(out.content)
            out, state = agent.generate_next_message(MultiToolMessage(role='tool', tool_messages=[
                ToolMessage(role='tool', id='one', content='ACCOUNT FOUND')]), state)
            self.assertEqual(out.content, 'Please confirm.')
            out, state = agent.generate_next_message(UserMessage.text('Yes'), state)
            self.assertEqual(out.content, 'Confirmed.')
        serialized = json.dumps(p.requests[-1][0])
        self.assertIn('ACCOUNT FOUND', serialized)
        self.assertIn('Find my account', serialized)
        self.assertEqual({t['name'] for t in p.requests[0][1]}, {'done', 'lookup'})

    def test_error_result_reaches_native_recovery_and_wrong_id_is_refused(self):
        p = ScriptedProvider([turn('lookup', {'value': 'bad'}, 'one'),
                              turn('done', {'answer': 'Lookup failed.'})])
        agent, state = self.agent()
        with patch.object(loop, 'make_provider', return_value=p):
            agent.generate_next_message(UserMessage.text('Lookup'), state)
            with self.assertRaises(ValueError):
                agent.generate_next_message(ToolMessage(role='tool', id='wrong', content='x'), state)
            out, state = agent.generate_next_message(ToolMessage(role='tool', id='one',
                                                    content='missing', error=True), state)
            self.assertEqual(out.content, 'Lookup failed.')
        self.assertIn('error: missing', json.dumps(p.requests[-1][0]))

    def test_stop_unblocks_tool_without_another_model_call(self):
        p = ScriptedProvider([turn('lookup', {'value': 'x'})])
        agent, state = self.agent()
        with patch.object(loop, 'make_provider', return_value=p):
            agent.generate_next_message(UserMessage.text('Lookup'), state)
            agent.stop(state=state)
        self.assertFalse(state.thread.is_alive())
        self.assertEqual(len(p.requests), 1)

    def test_hidden_task_is_never_forwarded_to_native_agent(self):
        a = factory(tools=[lookup], domain_policy='Policy', task={'secret': 'GOLD ANSWER'})
        self.assertNotIn('GOLD ANSWER', a.system_prompt)
        self.assertNotIn('task', vars(a))

    def test_multiple_native_tools_are_externally_executed_in_order(self):
        both = turn('lookup', {'value': 'first'}, 'one')
        both.tool_calls.append(NativeCall('two', 'lookup', '{"value":"second"}'))
        p = ScriptedProvider([both, turn('done', {'answer': 'Both found.'})])
        a, state = self.agent()
        with patch.object(loop, 'make_provider', return_value=p):
            first, state = a.generate_next_message(UserMessage.text('Find both'), state)
            second, state = a.generate_next_message(ToolMessage(role='tool', id='one', content='1'), state)
            self.assertEqual(first.tool_calls[0].id, 'one')
            self.assertEqual(second.tool_calls[0].id, 'two')
            self.assertEqual(len(p.requests), 1)
            answer, state = a.generate_next_message(ToolMessage(role='tool', id='two', content='2'), state)
            self.assertEqual(answer.content, 'Both found.')

    def test_verified_token_budget_accepts_large_schemas_and_preserves_current_turn(self):
        budget = TokenizedBudget(counter=lambda messages, tools: (9000, 32768))
        messages = [{'role': 'system', 'content': 'policy'}, {'role': 'user', 'content': 'request'}]
        self.assertFalse(budget.prepare(messages, [{'description': 'x' * 40000}], 1, 2048))
        budget.counter = lambda messages, tools: (32000 if len(messages) > 2 else 9000, 32768)
        messages = [{'role': 'system', 'content': 'policy'}, {'role': 'user', 'content': 'old'},
                    {'role': 'assistant', 'content': 'old'}, {'role': 'user', 'content': 'current'}]
        self.assertTrue(budget.prepare(messages, [], 3, 2048))
        self.assertEqual(messages[-1]['content'], 'current')
        budget.counter = lambda messages, tools: (32000, 32768)
        with self.assertRaises(ValueError): budget.prepare(messages, [], 1, 2048)

    def test_requested_model_must_match_native_environment(self):
        from evals.tau.worker import task_run
        with self.assertRaisesRegex(ValueError, 'actual native provider'):
            task_run(0, 'qwen3.5-9b')

    def test_bounded_score_keeps_timeouts_and_errors_in_denominator(self):
        from evals.tau.hour import summarize
        result = summarize([{'task_id': str(i), 'status': status, 'reward': reward}
            for i, (status, reward) in enumerate([('passed', 1), ('failed', 0), ('timeout', None), ('error', None)])])
        self.assertEqual(result['pass@1'], 0.25)
        self.assertEqual(result['completed_conversations'], 2)
        self.assertEqual(result['timeouts'], 1)
        self.assertEqual(result['ungraded'], 2)

    def test_real_tau_orchestrator_builds_from_frozen_english_task(self):
        from evals.tau.worker import PROFILE, config, load
        from tau2.registry import registry
        from tau2.runner.build import build_text_orchestrator
        registry.register_agent_factory(factory, 'agent_loop_native')
        for item in PROFILE['tasks']:
            with self.subTest(domain=item['domain'], task_id=item['id']):
                loaded, task, context = load(item)
                cfg = config(item, 'qwen4')
                orch = build_text_orchestrator(cfg, task, seed=42, language_context=context)
                self.assertIsInstance(orch.agent, NativeLoopAgent)
                self.assertEqual(orch.task.id, item['id'])
                self.assertEqual(orch.user.llm, 'openai/gpt-5.5')
                self.assertEqual(orch.agent.domain_policy.find('GOLD ANSWER'), -1)


if __name__ == '__main__':
    unittest.main()
