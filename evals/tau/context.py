# AI_OWNED
"""Use the selected deployment's chat tokenizer for large tau tool schemas."""
from agent_loop.context import ContextBudget
from agent_loop.providers import ChatProvider, default_model


def count_tokens(messages, tools):
    provider = ChatProvider("qwen")
    try:
        return provider.count_qwen_tokens(messages, default_model("qwen"), tools, thinking=True)
    finally:
        provider.client.close()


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
