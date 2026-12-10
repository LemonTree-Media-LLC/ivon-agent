# AI_OWNED
"""Use the selected deployment's chat tokenizer for large tau tool schemas."""
import json
import os
from urllib.request import Request, urlopen

from agent_loop.context import ContextBudget
from agent_loop.providers import ChatProvider, QWEN_ENGLISH_ONLY, default_model


def count_tokens(messages, tools):
    model = default_model()
    chat = ChatProvider._to_chat_messages(messages)
    # The Q35 GGUF tokenizer renders arguments|items directly. Its chat route
    # normalizes OpenAI JSON strings, but /tokenize requires mapping arguments.
    # Normalize this newly converted payload only; native history and Q4 retain
    # the provider's JSON-string representation.
    if model == 'qwen3.5-9b':
        for message in chat:
            for call in message.get('tool_calls', []):
                function = call['function']
                arguments = function.get('arguments')
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                    if not isinstance(arguments, dict):
                        raise ValueError('Qwen 3.5 tokenizer tool arguments must be a JSON object')
                    function['arguments'] = arguments
    system = next((m for m in reversed(chat) if m['role'] == 'system'), None)
    if system is None:
        chat.insert(0, {'role': 'system', 'content': QWEN_ENGLISH_ONLY})
    else:
        system['content'] += '\n\n' + QWEN_ENGLISH_ONLY
    user = next((m for m in reversed(chat) if m['role'] == 'user'), None)
    if user is not None:
        user['content'] += '\n\nWrite your response in English only, regardless of the language above.'
    payload = {'model': model, 'messages': chat,
               'tools': ChatProvider._to_chat_tools(tools),
               'chat_template_kwargs': {'enable_thinking': True}}
    req = Request(os.environ['QWEN_BASE_URL'].rstrip('/') + '/tokenize',
                  data=json.dumps(payload).encode(), headers={
                      'Content-Type': 'application/json',
                      'Authorization': 'Bearer ' + os.environ['QWEN_API_KEY']})
    with urlopen(req, timeout=30) as response:
        result = json.load(response)
    count = result['count']
    if not isinstance(count, int) or count <= 0 or count != len(result['tokens']):
        raise ValueError('Malformed deployment tokenizer response')
    return count, result['max_model_len']


class TokenizedBudget(ContextBudget):
    def __init__(self, *, counter=count_tokens, record=None):
        super().__init__('auto-clear')
        self.counter = counter
        self.record = record or (lambda _: None)

    def prepare(self, messages, tools, current_start, max_output_tokens=None):
        reserve = max_output_tokens or self.output
        count, served_window = self.counter(messages, tools)
        window = min(self.window, served_window)
        cleared = False
        if count + reserve + 128 >= int(window * 0.9) and current_start > 1:
            retained = [messages[0], *messages[current_start:]]
            retained_count, served_window = self.counter(retained, tools)
            if retained_count + reserve + 128 >= min(window, served_window):
                raise ValueError('Current turn exceeds the verified model context window')
            messages[:] = retained
            count = retained_count
            cleared = True
        if count + reserve + 128 >= window:
            raise ValueError('Request exceeds the verified model context window')
        self.record({'kind': 'context_budget', 'input_tokens': count, 'output_reserve': reserve,
                     'safety_tokens': 128, 'window': window, 'history_cleared': cleared})
        return cleared

    def observe(self, messages, tools, usage):
        pass  # Every request is measured by the deployment tokenizer.
