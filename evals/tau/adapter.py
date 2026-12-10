# AI_OWNED
"""Bridge the native synchronous loop to tau's externally executed tools.

native loop -> queue -> tau orchestrator -> queue -> native tool result

Only domain schemas and policy reach the agent. The factory deliberately ignores
tau's task argument, which includes hidden goals and reference actions.
"""
from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import dataclass, field
from functools import partial
from typing import Callable

from agent_loop.context import ContextBudget
from agent_loop.loop import agent_loop
from agent_loop.tools import Tool, ToolResult
from tau2.agent.base_agent import HalfDuplexAgent
from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall, ToolMessage, UserMessage


class BridgeStopped(BaseException):
    """Cancellation must bypass the native registry's recoverable tool errors."""


@dataclass
class State:
    history: list = field(default_factory=list)
    outgoing: queue.Queue = field(default_factory=queue.Queue)
    incoming: queue.Queue = field(default_factory=queue.Queue)
    cancelled: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    pending_id: str | None = None
    current_call: dict | None = None


class NativeLoopAgent(HalfDuplexAgent[State]):
    def __init__(self, tools, domain_policy, *, max_steps=60, output_tokens=2048,
                 wait_seconds=540, record: Callable[[dict], None] | None = None, budget=None):
        super().__init__(tools=tools, domain_policy=domain_policy)
        self.max_steps = max_steps
        self.output_tokens = output_tokens
        self.wait_seconds = wait_seconds
        self.record = record or (lambda _: None)
        self.state = None
        self.budget = budget or ContextBudget("auto-clear")
        self.system_prompt = (
            "You are a customer service agent. Help the user and follow the policy below. "
            "Each turn must call a tool. To send a message or question to the user, call "
            "done with the complete message in answer, by itself. This ends only your "
            "current speaking turn; the user can reply and the conversation continues. "
            "Use domain tools to obtain facts and perform actions. Never invent tool results. "
            "Scenario dates specified in the policy take precedence over the host date.\n"
            f"<policy>\n{domain_policy}\n</policy>"
        )

    def get_init_state(self, message_history=None):
        history = [{"role": "system", "content": self.system_prompt}]
        for message in message_history or []:
            if isinstance(message, (UserMessage, AssistantMessage)):
                if message.content:
                    history.append({"role": message.role, "content": message.content})
                for call in message.tool_calls or []:
                    history.append({"type": "function_call", "call_id": call.id,
                                    "name": call.name, "arguments": json.dumps(call.arguments)})
            elif isinstance(message, ToolMessage) and message.requestor == "assistant":
                history.append({"type": "function_call_output", "call_id": message.id,
                                "output": message.content or ""})
            else:
                raise ValueError("Unsupported initial agent history")
        self.state = State(history=history)
        return self.state

    def _event(self, state, event):
        if state.cancelled.is_set():
            raise BridgeStopped()
        if event["type"] == "tool_use":
            state.current_call = event
        self.record({"kind": "native_event", "event": event})

    def _proxy(self, state, name, /, **arguments):
        if state.cancelled.is_set():
            raise BridgeStopped()
        event = state.current_call
        if event is None or event["name"] != name:
            raise RuntimeError("Native tool event does not match execution")
        call = ToolCall(id=event["id"], name=name, arguments=arguments)
        state.outgoing.put(("tool", call))
        result = state.incoming.get(timeout=self.wait_seconds)
        if result is None or state.cancelled.is_set():
            raise BridgeStopped()
        if result.id != call.id:
            raise RuntimeError("Tool result ID mismatch")
        return ToolResult(ok=not result.error, output=result.content or "")

    def _run(self, state, prompt):
        try:
            native_tools = []
            for tool in self.tools:
                schema = tool.openai_schema["function"]
                name = schema["name"]
                execute = partial(self._proxy, state, name)
                native_tools.append(Tool(name, schema["description"], schema["parameters"], execute))
            run = agent_loop(prompt=prompt, runtime=None, builtins=False,
                             extra_tools=native_tools, system_prompt=self.system_prompt,
                             history=state.history, max_steps=self.max_steps,
                             max_output_tokens=self.output_tokens, thinking=True,
                             context_budget=self.budget, verbose=False,
                             on_event=lambda event: self._event(state, event))
            state.history = run.messages
            self.record({"kind": "native_turn", "stop_reason": run.stop_reason,
                         "steps": run.steps, "messages": run.messages,
                         "history_cleared": run.history_cleared})
            if not run.ok:
                state.outgoing.put(("error", RuntimeError(f"Native loop {run.stop_reason}: {run.error}")))
            else:
                state.outgoing.put(("answer", run.answer))
        except BridgeStopped:
            pass
        except BaseException as exc:
            state.outgoing.put(("error", exc))

    def generate_next_message(self, message, state):
        started = time.monotonic()
        self.record({"kind": "visible_input", "message": message.model_dump(mode="json")})
        if state.cancelled.is_set():
            raise RuntimeError("Agent is stopped")
        if isinstance(message, MultiToolMessage):
            if len(message.tool_messages) != 1:
                raise ValueError("Native loop dispatches domain tools sequentially")
            message = message.tool_messages[0]
        if isinstance(message, ToolMessage):
            if message.id != state.pending_id or message.requestor != "assistant":
                raise ValueError("Unexpected tool response")
            state.pending_id = None
            state.incoming.put(message)
        elif isinstance(message, UserMessage):
            if message.is_audio or message.tool_calls:
                raise ValueError("This adapter accepts text user messages only")
            if state.thread is not None:
                state.thread.join(timeout=1)
                if state.thread.is_alive():
                    raise RuntimeError("Previous native turn is still active")
            state.thread = threading.Thread(target=self._run, args=(state, message.content or ""), daemon=True)
            state.thread.start()
        else:
            raise ValueError("Unsupported agent input")
        try:
            kind, payload = state.outgoing.get(timeout=self.wait_seconds)
        except queue.Empty as exc:
            self.stop(state=state)
            raise TimeoutError("Native loop response deadline exceeded") from exc
        elapsed = time.monotonic() - started
        if kind == "error":
            raise RuntimeError(str(payload)) from payload
        if kind == "tool":
            state.pending_id = payload.id
            return AssistantMessage(role="assistant", tool_calls=[payload], generation_time_seconds=elapsed), state
        return AssistantMessage.text(payload, generation_time_seconds=elapsed), state

    def stop(self, message=None, state=None):
        state = state or self.state
        if state is None:
            return
        state.cancelled.set()
        state.incoming.put(None)
        if state.thread is not None:
            state.thread.join(timeout=1)

    def set_seed(self, seed):
        # Provider sampling is pinned by QWEN_SEED in the isolated task process.
        self.record({"kind": "seed", "tau_seed": seed})


def factory(*, tools, domain_policy, llm=None, llm_args=None, **unused):
    return NativeLoopAgent(tools, domain_policy, **(llm_args or {}))
