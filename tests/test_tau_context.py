# AI_OWNED
"""Capture actual tokenize HTTP payloads; no model or network calls."""
from copy import deepcopy
import json
import os
import unittest
from unittest.mock import Mock, patch

from agent_loop.providers import ChatProvider

from evals.tau.context import count_tokens


class TauTokenizerTests(unittest.TestCase):
    def history(self):
        return [
            {'role': 'system', 'content': 'Follow policy.'},
            {'role': 'user', 'content': 'Help with my order.'},
            {'type': 'function_call', 'call_id': 'done-1', 'name': 'done',
             'arguments': json.dumps({'answer': 'Please confirm.'})},
            {'type': 'function_call_output', 'call_id': 'done-1', 'output': 'Please confirm.'},
            {'role': 'assistant', 'content': 'Please confirm.'},
            {'role': 'user', 'content': 'Yes, please continue.'},
        ]

    def capture(self, model, history):
        captured = []

        client = Mock()
        def response(path, *, body, cast_to, options):
            captured.append(body)
            self.assertEqual(path, "/tokenize")
            self.assertEqual(options["timeout"], 30)
            return {"count": 2, "tokens": [1, 2], "max_model_len": 32768}
        client.post.side_effect = response
        provider = ChatProvider("qwen", client=client)
        env = {'PROVIDER': 'qwen', 'MODEL': model, 'FALLBACK': 'none',
               'QWEN_BASE_URL': 'https://tokenizer.invalid/v1', 'QWEN_API_KEY': 'test-placeholder'}
        tools = [{'type': 'function', 'name': 'done', 'description': 'Reply',
                  'parameters': {'type': 'object', 'properties': {'answer': {'type': 'string'}}}}]
        with patch.dict(os.environ, env), patch('evals.tau.context.ChatProvider', return_value=provider):
            self.assertEqual(count_tokens(history, tools), (2, 32768))
        return captured[0]

    def test_qwen35_continued_history_normalizes_only_tokenizer_payload(self):
        history = self.history()
        original = deepcopy(history)
        payload = self.capture('qwen3.5-9b', history)
        call = payload['messages'][2]['tool_calls'][0]
        self.assertEqual(call['function']['arguments'], {'answer': 'Please confirm.'})
        self.assertEqual(payload['model'], 'qwen3.5-9b')
        self.assertEqual(payload['messages'][3]['tool_call_id'], 'done-1')
        self.assertEqual(payload['messages'][4]['content'], 'Please confirm.')
        self.assertIn('Yes, please continue.', payload['messages'][5]['content'])
        self.assertEqual(history, original)

    def test_qwen4_continued_history_keeps_json_string_arguments(self):
        history = self.history()
        original = deepcopy(history)
        payload = self.capture('qwen4', history)
        self.assertEqual(payload['messages'][2]['tool_calls'][0]['function']['arguments'], history[2]['arguments'])
        self.assertEqual(payload['model'], 'qwen4')
        self.assertEqual(history, original)

    def test_qwen35_keeps_nested_argument_values(self):
        history = self.history()
        expected = {'passengers': [{'name': 'A'}], 'confirmed': True, 'count': 2}
        history[2]['arguments'] = json.dumps(expected)
        payload = self.capture('qwen3.5-9b', history)
        self.assertEqual(payload['messages'][2]['tool_calls'][0]['function']['arguments'], expected)


if __name__ == '__main__':
    unittest.main()
