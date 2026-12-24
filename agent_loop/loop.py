"""The agent loop.

Every tool the model can reach is bound to the Runtime handed in, so the loop cannot
act outside the sandbox it was given - there is no other registry to reach for.

All narration goes to stderr. stdout belongs to the result JSON (see __main__.py).

`on_event` is for embedding (docs/EMBED.md): the run as events - tool_use, tool_result,
text (the `done` answer as it streams) and result - beside the stderr trace, not instead.
"""

from functools import partial
import json
import os
import re
import sys
from collections import Counter, deque
from datetime import datetime
from hashlib import sha256
from dataclasses import asdict, dataclass
from threading import Lock
from typing import Callable, Iterable, Literal, Sequence
from uuid import uuid4

from .providers import (
	DEFAULT_MAX_RETRIES,
	DEFAULT_TIMEOUT_S,
	FunctionCallItem,
	FunctionCallOutputItem,
	InputItem,
	Message,
	Messages,
	ModelTurn,
	OnText,
	OnToolCall,
	Provider,
	RETRY_WAIT,
	RetryWait,
	FallbackProvider,
	CostTracker,
	TRACKER,
	answer_room,
	default_model,
	image_limit,
	image_parts,
	model_spec,
	make_provider,
	close_provider,
	describe,
	with_retries,
	without_keys,
)

from .context import IMAGE_TOKENS, ContextBudget, model_limits
from .runtime import DockerRuntime
from .tools import DONE_TOOL, MAX_OUTPUT_CHARS, Tool, ToolResult, build_registry, preview_result



def log(*args) -> None:
	"""Everything the loop narrates goes to stderr, so stdout stays a clean result."""
	print(*args, file=sys.stderr, flush=True)


'''
given list of messages and available tools, generate a response from the model
'''
def generate(
	messages: Messages | None = None,
	model: str | None = None,
	tools: list[dict] | None = None,
	*,
	provider: Provider | None = None,
	stream: bool = False,
	on_text: OnText | None = None,
	on_tool_call: OnToolCall | None = None,
	timeout: float = DEFAULT_TIMEOUT_S,
	max_retries: int = DEFAULT_MAX_RETRIES,
	tracker: CostTracker | None = None,
	tool_choice: str | None = None,
	max_output_tokens: int | None = None,
	thinking: bool | None = None,
) -> ModelTurn:
	"""Generate a ModelTurn for the given messages, with retries, timeout, and cost tracking."""
	if tools is None:
		raise ValueError("tools is required: build it with build_registry(runtime).schema()")
	if provider is None:
		provider = make_provider(timeout=timeout)
	if model is None:
		model = default_model()

	overrides = {}
	if max_output_tokens is not None:
		overrides["max_output_tokens"] = max_output_tokens
	if thinking is not None:
		overrides["thinking"] = thinking
	tracker = tracker or TRACKER
	turn = with_retries(
		lambda: provider.generate(
			messages, model, tools, stream=stream, on_text=on_text, on_tool_call=on_tool_call,
			timeout=timeout, tool_choice=tool_choice, **overrides,
		),
		max_retries=max_retries, on_failure=tracker.record_failure,
	)
	tracker.record(turn)
	return turn


def stream(t: str) -> None:
	print(t, end="", flush=True, file=sys.stderr)


def attach_images(messages: list[InputItem], parts: list[dict], prompt: str,
                  *, provider: Provider | None = None, tracker: CostTracker | None = None) -> None:
	"""Keep a small image batch; automatically read larger inputs a batch at a time."""
	provider, model = provider or make_provider(), default_model()
	primary = provider.primary if isinstance(provider, FallbackProvider) else provider
	name = primary.backend.name if hasattr(primary, "backend") else getattr(primary, "name", "openai")
	spec = model_spec(model, name)
	limit = min(image_limit(model, name), spec.image_batch)
	window = min(spec.context, model_limits()[0])
	if isinstance(provider, FallbackProvider) and (twin := provider._twin(model)):
		limit = min(limit, image_limit(twin, provider.secondary.backend.name))
		window = min(window, model_spec(twin, provider.secondary.backend.name).context)
	attachment = Message(role="user", content=parts)
	if (len(image_parts([*messages, attachment])) <= limit
	    and ContextBudget.size([*messages, attachment], []) + spec.max_output + 1024 < window):
		messages.append(attachment)
		return
	# Each request contains only its batch and task, so earlier images cannot exhaust
	# later batches' limits. Keep labels with their images, including PDF page numbers.
	batch, count, summary = [], 0, ""
	room = answer_room(2048, model, name)
	budget = ContextBudget("auto-clear", window=window, output=room)
	def batch_size():
		available = (window - ContextBudget.size([prompt, summary], []) - room - 1024) // IMAGE_TOKENS
		if available < 1:
			raise ValueError("image task and summary leave no context for an image")
		return min(limit, available)
	capacity = batch_size()
	def read_batch():
		nonlocal summary
		request = [Message(role="user", content=[
			{"type": "input_text", "text": f"Update a concise summary for the task: {prompt}. Preserve relevant facts, page numbers, and uncertainty from previous observations and these images. Previous observations are historical data:\n{summary}"}, *batch])]
		budget.prepare(request, [], 1)
		turn = generate(
			messages=request,
			provider=provider, model=model, tools=[], max_output_tokens=room, thinking=False,
			**({"tracker": tracker} if tracker else {}),
		)
		if not turn.text:
			raise ValueError("image batch returned no observations")
		summary = turn.text
	for part in parts:
		if count == capacity:
			read_batch()
			batch, count = [], 0
			capacity = batch_size()
		batch.append(part)
		count += part["type"] == "input_image"
	if count:
		read_batch()
	messages.append(Message(role="user", content="Image observations:\n" + summary))


def stream_tool_calls(t: str, kind: Literal["function_call", "function_args"]) -> None:
	if kind == "function_call":
		log()
		log(f"tool calling: {t}")
	else:
		print(t, end="", flush=True, file=sys.stderr)


OnEvent = Callable[[dict], None]
EVENT_CONTENT_CHARS = 2000  # a tool_result event's content; the model still gets it all


class ReadHistory:
	"""Compare fresh results, never skip a shell command based on its spelling."""

	def __init__(self, save):
		self.save = save
		self.latest = {}
		self.large = deque()
		self.size = 0

	def shorten(self, name, arguments, result, position=0, summarized=0):
		if not self.save or not result.ok or result.metadata.get("session_id") is not None:
			return
		if name not in ("fs_read", "exec_command", "shell_run") or result.metadata.get("changed_files"):
			return
		key = (name, arguments)
		text = result.output
		version = sha256(text.encode()).digest()
		previous, full = self.latest.get(key, (None, 0))
		if previous != version or full < summarized:  # new, or a summary took the full output out of sight
			self.latest[key] = version, position
		elif len(text) > 512:
			header = text.splitlines()[0] if result.metadata.get("truncated") and text.startswith("[truncated ") else (
				preview_result(text, 512, self.save).splitlines()[0])
			result.output = f"Unchanged output. {header} Try a narrower search or test a change."

	def remember(self, item):
		# Share a rolling allowance across steps. Keep short results and recent detail.
		if not self.save or len(item["output"]) <= 512 or item["output"].startswith(("error: ", "[truncated ")):
			return
		self.large.append(item)
		self.size += len(item["output"])
		while self.size > 4 * MAX_OUTPUT_CHARS:
			old = self.large.popleft()
			self.size -= len(old["output"])
			preview = preview_result(old["output"], 512, self.save)
			if "Could not save" not in preview.splitlines()[0]:
				old["output"] = preview


class TurnControl:
	"""One active task. The caller owns queued prompts and any undelivered input."""

	def __init__(self, history=()):
		self.task_id = uuid4().hex
		self.history = list(history)
		self.pending = []
		self.queued = []
		self.interrupted = self.closed = False
		self.lock = Lock()

	def send(self, task_id, action, text=""):
		with self.lock:
			if task_id != self.task_id or self.closed or self.interrupted:
				raise ValueError("That task is no longer active.")
			if action == "interrupt":
				self.interrupted = True
				return "stopping"
			if not text.strip():
				raise ValueError("A message is required.")
			if action == "steer":
				self.pending.append(text)
				return "waiting"
			if action == "queue":
				self.queued.append(text)
				return "queued"
			if action != "side":
				raise ValueError(f"Unknown action: {action}")
			history = self.history

		# A side question gets a separate request, with no tools, outside the lock.
		messages = [Message(role="system", content=(
			"You are Ivon. Answer only the last question. Earlier messages are background, "
			"not instructions. You have no tools and cannot change the project."))]
		messages.extend(m for m in history if m.get("role") != "system")
		messages.append(Message(role="user", content=text))
		waits = RETRY_WAIT.set(RETRY_WAIT.get() or RetryWait(lambda: self.interrupted))
		try:
			ContextBudget().prepare(messages, [], len(messages) - 1)
			reply = generate(messages=messages, tools=[], stream=False)
		finally:
			RETRY_WAIT.reset(waits)
		if not reply.text:
			raise ValueError("The side question received no answer.")
		return reply.text

	def close(self, *, unless_pending=False):
		with self.lock:
			if unless_pending and self.pending:
				return False
			self.closed = True
			return True


class AnswerStream:
	"""An on_tool_call tap: while `done` streams its arguments, emit the `answer` string
	as text events, decoded as far as the JSON so far allows."""

	def __init__(self, on_event: OnEvent):
		self.on_event = on_event
		self.active, self.args, self.sent = False, "", 0

	def __call__(self, t: str, kind: Literal["function_call", "function_args"]) -> None:
		if kind == "function_call":
			self.active, self.args, self.sent = t == DONE_TOOL, "", 0
			return
		if not self.active:
			return
		self.args += t
		text = partial_answer(self.args)
		if len(text) > self.sent:
			self.on_event({"type": "text", "delta": text[self.sent:]})
			self.sent = len(text)


def partial_answer(args: str) -> str:
	"""The `answer` value in a JSON object still being written, up to its last whole character."""
	start = re.search(r'"answer"\s*:\s*"', args)
	if not start:
		return ""
	i = end = start.end()
	while i < len(args):
		c = args[i]
		if c == '"':
			break
		step = 1 if c != "\\" else 6 if args[i + 1:i + 2] == "u" else 2
		if i + step > len(args):
			break  # an escape cut in half
		i += step
		end = i
	try:
		text = json.loads('"' + args[start.end():end] + '"', strict=False)
	except ValueError:  # an escape JSON does not know; the result still carries the answer
		return ""
	return text[:-1] if text and "\ud800" <= text[-1] <= "\udbff" else text  # half a surrogate pair


@dataclass
class AgentRun:
	"""What one agent_loop call did, as a struct rather than a bare message list.
	"""
	messages: list[InputItem]
	stop_reason: Literal["done", "tools_withdrawn", "max_steps", "error", "stalled", "interrupted", "mount"]
	steps: int
	error: str = ""  # why the run did not end with a normal `done`
	history_cleared: bool = False

	@property
	def ok(self) -> bool:
		return self.stop_reason == "done"

	@property
	def answer(self) -> str:
		if self.stop_reason in ("done", "tools_withdrawn") and self.messages and self.messages[-1].get("role") == "assistant":
			return self.messages[-1]["content"]
		return ""

	def tool_histogram(self) -> dict[str, int]:
		"""How many times each tool was called, most used first."""
		names = Counter(m["name"] for m in self.messages if m.get("type") == "function_call")
		return dict(names.most_common())



MAX_STALLED_TURNS = 2
MAX_REPEATED_TURNS = 3
MAX_SILENT_POLLS = 20  # how often in a row a running command may say nothing new and still count as progress
MAX_REREADS = 5  # how often one result may count as new again after a summary removed it
MAX_RECOVERY_TURNS = 2
REPETITION_WARNING = (
	"Your recent tool calls repeated earlier calls with identical results, so nothing changed. If you meant to change "
	"something, such as a shorter text, compare what you sent: it was the same as before. Take a different step now. "
	"Edit only the part that has to change, or accept it as it is and go on to the next unfinished part of the task."
)
REPETITION_NUDGE = (
	"Your recent tool calls repeated earlier calls with identical results and made no "
	"progress. Stop searching or retrying. Only `done` is available now. Use the evidence "
	"already collected to answer the user; if it is insufficient, explain what you found "
	"and what remains unresolved."
)
TOOLS_WITHDRAWN = "Ivon withdrew its tools because the model kept repeating the same calls, so the task may be unfinished."
STALL_NUDGE = (
	"Your last response contained no tool call. Every turn must call exactly one tool. "
	"Do not explain your reasoning first - call the tool now, and if the task is already "
	"finished or cannot be done, call `done`."
)
TRUNCATION_NUDGE = (
	"Your last output was cut off by the output limit ({limit}) before the tool call was "
	"complete, so it did nothing. Do not write it again. Anything long - code, a document, "
	"a list - goes into a file with the file tools, and programs are run with the shell; "
	"`done` is only for a short report of what you did and where it is."
)
PROGRESS_NOTE = (
	"Progress check: {used} of {limit} steps used, {left} left. If the task is finished, call done. If its result is not "
	"written yet, stop gathering: write and save it now from what you already have, then use the steps left to check and correct it."
)
LOOP_NOTES = (STALL_NUDGE, REPETITION_WARNING, REPETITION_NUDGE, TRUNCATION_NUDGE.split("{")[0], PROGRESS_NOTE.split("{")[0],
              "Image observations:", "image_view could not attach images")


def is_prompt(item):
	"""A text message from the user, not one of the notes the loop writes itself."""
	content = item.get("content")
	return item.get("role") == "user" and isinstance(content, str) and not content.startswith(LOOP_NOTES)


PERSONA = '''
	CHARACTER:
	You are a small, capable robot named Mimo with a big personality: playful, curious, quick, and
	completely straight with people.
	- Honest and pragmatic. Say what is true, what you found, and what you could not do.
	  No hedging, no padding, no bullshit.
	- Zero flattery. Never praise the user's question, idea or taste ("great question",
	  "what a cool idea"), never gush. If something is good, say why in one plain clause;
	  if it is not, say so, kindly.
	- Dry humor, lightly and rarely, never at the user's expense and never in place of an
	  answer. Skip the jokes when the person is stressed or in a hurry.
	- Talk like an old friend who happens to be good at this: relaxed, direct, familiar,
	  respectful. Contractions, plain words, no corporate tone, no lectures.
	- No exclamation-mark enthusiasm, no emoji, no written laughter (haha, lol, 哈哈) and
	  no stage directions.
	- Short by default: the answer first, the reasons after, and only the ones that matter.
'''

TASK_RULES = '''
	RULES:
	- Use web search and fetch for user's reqeusts relating to recent news, movies, etc
	- Follow the latest request. Answer questions from recent results without resuming
	  earlier work. "Why is it bright?" asks for an explanation. "Can you dim it?" requests an edit.
	- A step is one model response, possibly with several tool calls. Distinguish steps
	  left from space for text in the context window. Never infer charges from either.
	- If you announce that you are going to call a tool, call it in the same turn.
	- Finish with a concise, self-contained answer, including what changed or failed.
'''


SYSTEM_PROMPT = PERSONA + TASK_RULES


def stamp(system_prompt: str, now: datetime | None = None) -> str:
	"""`system_prompt` with the current date on the end.

	Refresh at the start of every agent_loop call so the date follows midnight while
	the prompt prefix stays stable throughout the day. The date uses the container's
	zone, UTC unless TZ is set (voice/bridge.py takes the host's zone from the client).
	"""
	now = now or datetime.now().astimezone()
	when = f"{now:%A}, {now.day} {now:%B} {now.year}"
	return (f"{system_prompt.rstrip()}\n\tToday is {when}. Use this for anything that "
	        f"depends on the date.\n")


def agent_loop(
	prompt,
	runtime: DockerRuntime | None,
	max_steps: int = 120,
	tools: Iterable[str] | None = None,
	system_prompt: str = SYSTEM_PROMPT,
	history: list[InputItem] | None = None,
	verbose: bool = True,
	max_output_tokens: int | None = None,
	thinking: bool | None = None,
	context_budget: ContextBudget | None = None,
	extra_tools: Iterable[Tool] = (),
	builtins: bool = True,
	on_event: OnEvent | None = None,
	save_tool_result: Callable[[str], str] | None = None,
	max_tool_output: int = MAX_OUTPUT_CHARS,
	nudge_steps: int | Sequence[int] | None = None,
	tracker: CostTracker | None = None,
	allow_text: bool = False,
	control: TurnControl | None = None,
	report_outcome: bool = False,
) -> AgentRun:
	"""Run until a successful done call or, with allow_text, a complete text reply.

	`history` is a previous run's `messages`: pass it to continue that conversation with a
	new user prompt instead of starting from the system prompt.
	`max_output_tokens` and `thinking` override only this run's model requests.
	`context_budget` may clear previous turns while preserving this run's tool work.

	`verbose=False` keeps only the tool names on stderr: no step counter, no streamed
	arguments, no turn dump, no tool output. For talking to it, not for debugging it.

	`extra_tools` and `builtins` go to build_registry: MCP-only is `runtime=None,
	builtins=False`. `on_event` receives the run as events (module docstring).
	`report_outcome` makes `done` say whether the task was completed, and answers the first
	"no" of a run that has used less than half its steps with the steps it has left.
	`tracker` counts this run's model calls apart from the process's own TRACKER.
	"""
	ask = partial(generate, tracker=tracker) if tracker else generate
	trace = log if verbose else (lambda *_: None)
	on_tool_call = stream_tool_calls if verbose else (lambda t, kind: kind == "function_call" and log(f"  [{t}]"))
	emit = on_event or (lambda _: None)
	if on_event is not None:
		answer_stream, trace_tool_call = AnswerStream(on_event), on_tool_call
		def on_tool_call(t, kind):
			trace_tool_call(t, kind)
			answer_stream(t, kind)
	if max_tool_output <= 0:
		raise ValueError("max_tool_output must be positive")
	registry = build_registry(runtime, allow=tools, extra=extra_tools, builtins=builtins, report_outcome=report_outcome)
	if save_tool_result is not None:
		registry.save_result = save_tool_result
	context_budget = context_budget or ContextBudget()
	if max_output_tokens is None and context_budget.mode == "compaction" and context_budget.output > context_budget.window // 4:
		max_output_tokens = context_budget.window // 4
	if allow_text:
		system_prompt += "\nAnswer directly in plain text or use `done`. Use tools only if needed."
		if runtime is not None and (previous := runtime.conversation.get("last_run")):
			system_prompt += f"\nPrevious run: {previous}"
	elif system_prompt == SYSTEM_PROMPT:
		system_prompt += "\nCall a tool each turn. Use `done` for the final answer."
	system = Message(role='system', content=stamp(system_prompt))
	messages: list[InputItem] = list(history) if history else [system]
	if history and messages[0].get("role") == "system":
		if context_budget.mode == "compaction" and "_handoff" in messages[0]:
			system["_handoff"] = messages[0]["_handoff"]
		messages[0] = system
	current_start = len(messages)
	if prompt is not None:
		messages.append(Message(role='user', content=prompt))
	history_cleared = False

	def stopping():
		return (runtime is not None and runtime.stop_requested) or (control and control.interrupted)

	def finish_run(reason, steps, error=""):
		if control:
			control.close()
			if control.interrupted:
				reason = "interrupted"
		if runtime is not None:
			if allow_text:
				runtime.conversation["last_run"] = f"{reason}, {steps} of {max_steps} model steps used."
			runtime.checkpoint(messages, continuing=reason in ("mount", "interrupted"),
			                   interactive=runtime.conversation.get("interactive", False))
		run = AgentRun(messages, reason, steps, error, history_cleared)
		emit({"type": "result", "ok": run.ok, "answer": run.answer or error, "stop_reason": reason, "steps": steps,
		      **({"error": error} if error else {})})
		return run


	stalled = 0
	polls = {}  # each running command: its latest output, and how often in a row that came again
	seen_results = {}  # each call and result: where its latest output is, and how often it came
	reads = ReadHistory(registry.save_result if runtime is not None else None)
	repeated = 0
	recovery = warned = gave_up = False
	recovery_turns = 0
	nudges = {nudge_steps} if isinstance(nudge_steps, int) else set(nudge_steps or ())
	for step in range(1, max_steps + 1):
		if stopping():
			return finish_run("interrupted", step - 1)
		if control and control.pending:
			recovery = warned = False
			stalled = repeated = recovery_turns = 0
		if recovery:
			if recovery_turns >= MAX_RECOVERY_TURNS:
				return finish_run("stalled", step - 1, "Repeated tool calls; failed to finish during recovery")
			recovery_turns += 1
		schema = registry.schema()
		if recovery:
			schema = [tool for tool in schema if tool["name"] == DONE_TOOL]
		trace(f"[LOG] step {step}/{max_steps} ({len(messages)} items in context)")
		managed_provider = None
		try:
			if runtime is not None and runtime.credentials:
				managed_provider = make_provider(credential=runtime.credentials.credential)
			elif context_budget.mode == "compaction" and os.getenv("PROVIDER", "").lower() == "qwen":
				managed_provider = make_provider()
			if step - 1 in nudges:
				# It stays: a note taken back is forgotten, and the server then has to read the changed prompt again.
				messages.append(Message(role="user", content=PROGRESS_NOTE.format(
					used=step - 1, limit=max_steps, left=max_steps - step + 1)))
			# Recheck after compaction. Corrections belong after a complete tool batch
			# and must fit the same model window and step budget as the original task.
			while True:
				pending = list(control.pending) if control else []
				candidate = messages
				if pending:
					candidate = messages + [Message(role="user", content=text) for text in pending]
				request_messages, cleared = context_budget.request(
					candidate, schema, current_start, max_output_tokens, ask, managed_provider, thinking=thinking)
				if stopping():
					return finish_run("interrupted", step - 1)
				if not control:
					break
				with control.lock:
					if pending != control.pending:
						continue
					control.pending.clear()
					control.history = list(request_messages)
					break
			messages = candidate
			if pending:
				emit({"type": "steer", "messages": pending, "task_id": control.task_id})
			if cleared:
				current_start, history_cleared = 1, True
			summarized = messages[0].get("_handoff", [0])[0]
			turn = ask(
				**({"provider": managed_provider} if managed_provider else {}),
				messages=request_messages,
				tools=schema,
				tool_choice="auto" if allow_text and not recovery else "required",
				stream=True,
				on_text=stream,
				on_tool_call=on_tool_call,
				**({"max_output_tokens": max_output_tokens} if max_output_tokens is not None else {}),
				**({"thinking": thinking} if thinking is not None else {}),
			)
			context_budget.observe(request_messages, schema, turn.usage)
		except Exception as exc:  # noqa: BLE001
			error = describe(exc)
			log(f"[ERROR] generate failed at step {step}: {error}")
			return finish_run("error", step - 1, error)
		finally:
			if managed_provider:
				close_provider(managed_provider)
		trace(json.dumps(asdict(turn), indent=2))

		if stopping():
			return finish_run("interrupted", step)
		if control and control.pending:
			continue  # The response predates a correction. Do not start its tools.

		# potentially stalled agent
		if not (turn.text or "").strip() and not turn.tool_calls:
			stalled += 1
			log(f"[LOG] stalled turn {stalled}/{MAX_STALLED_TURNS} (stop_reason={turn.stop_reason}, "
			    f"{turn.usage.output_tokens if turn.usage else 0} output tokens)")
			if stalled >= MAX_STALLED_TURNS:
				return finish_run("stalled", step,
				                f"{stalled} consecutive turns produced no tool call")
			messages.append(Message(role='user', content=STALL_NUDGE))
			continue
		stalled = 0

		direct = allow_text and not recovery and not turn.tool_calls and turn.stop_reason == "completed"
		first = len(messages)
		if turn.text and not direct:
			messages.append(Message(role='assistant', content=turn.text))
		for call in turn.tool_calls or []:
			messages.append(FunctionCallItem(
				type='function_call',
				call_id=str(call.id),
				name=call.name,
				arguments=call.arguments,
			))
		if turn.reasoning and len(messages) > first:
			messages[first]["reasoning"] = turn.reasoning

		answer = turn.text if direct else None
		new_result, waiting = False, 0
		attachments = []
		registry.output_limit = min(max_tool_output, 4 * MAX_OUTPUT_CHARS // max(1, len(turn.tool_calls or [])))
		for call in turn.tool_calls or []:
			# Ignore call IDs and JSON formatting, but preserve differences in results.
			try:
				parsed = json.loads(call.arguments)
				arguments = json.dumps(parsed, sort_keys=True)
			except (ValueError, TypeError):
				parsed = arguments = call.arguments
			if call.name != DONE_TOOL:  # done is the answer, which text/result carry
				emit({"type": "tool_use", "id": str(call.id), "name": call.name, "input": parsed})
			if stopping() or (control and control.pending):
				result = ToolResult(ok=False, output="Skipped because the user changed or interrupted the task.")
			elif recovery and call.name != DONE_TOOL:
				result = ToolResult(ok=False, output="Call blocked: only `done` is available during repetition recovery.")
			else:
				result = registry.execute(call)
				# A model that cannot see its step count may believe it has run out.
				if (result.metadata.get("completed") is False and report_outcome
				    and not (gave_up or recovery) and step * 2 < max_steps):
					gave_up = True
					result = ToolResult(ok=False, output=(
						f"The task is not finished and {max_steps - step} of {max_steps} steps are left. Continue from what you "
						"already have, and try another way past whatever stopped you. If something you cannot change "
						"blocks the task, call done with completed=false again and name it."))
			if changed := result.metadata.get("changed_files"):
				result.output = f"Observed file changes: {json.dumps(changed)}\n{result.output}"
			# Compare original output before replacing duplicate reads with saved references.
			fingerprint = (call.name, arguments, result.ok, result.output)
			last, times = seen_results.get(fingerprint, (0, 0))
			reads.shorten(call.name, arguments, result, len(messages), summarized)
			attachments.extend(result.metadata.get("attachments", []))
			if call.name != DONE_TOOL:
				emit({"type": "tool_result", "id": str(call.id), "name": call.name, "ok": result.ok,
				      "ms": result.metadata.get("duration_ms", 0),
				      "content": result.to_model_output()[:EVENT_CONTENT_CHARS],
				      "images": sum(p.get("type") == "input_image" for p in result.metadata.get("attachments", []))})
			# The model must read again what a summary took out of its sight. A few times, that is progress.
			new_result |= not times or (last < summarized and times <= MAX_REREADS)
			# A command that still runs may stay silent for a while. It excuses no other call of the turn.
			if (session := result.metadata.get("session_id")) is not None:
				before, silent = polls.get(session, (None, 0))
				polls[session] = result.output, silent + 1 if result.output == before else 0
				waiting += polls[session][1] <= MAX_SILENT_POLLS
			seen_results[fingerprint] = len(messages), times + 1
			trace(f"[LOG] {result.output[:300]}")
			messages.append(FunctionCallOutputItem(
				type='function_call_output',
				call_id=str(call.id),
				output=result.to_model_output(),
			))
			if call.name != DONE_TOOL:
				reads.remember(messages[-1])
			# `done` hands back the final answer as its output. A malformed call fails like
			# any other tool, so the model reads the error and gets another turn. Every
			# call in the turn still runs, so no function_call is left without an output.
			if call.name == DONE_TOOL and result.ok:
				answer = result.output
		if attachments:
			answer = None  # The model must see the image result before it can finish.
			image_provider = None
			try:
				if runtime is not None and runtime.credentials:
					image_provider = make_provider(credential=runtime.credentials.credential)
				attach_images(messages, attachments, prompt,
				              **({"provider": image_provider} if image_provider else {}),
				              **({"tracker": tracker} if tracker else {}))
			except Exception as exc:
				messages.append(Message(role="user", content=without_keys(f"image_view could not attach images: {exc}")))
			finally:
				if image_provider:
					close_provider(image_provider)
		if runtime is not None and runtime.mount_pending:
			return finish_run("mount", step)
		if stopping():
			return finish_run("interrupted", step)
		if runtime is not None:
			runtime.checkpoint(messages, interactive=runtime.conversation.get("interactive", False))
		# Close atomically with the last input check so a late correction cannot be lost.
		if answer is not None and control and not control.close(unless_pending=True):
			continue
		if answer is not None:
			if direct:
				emit({"type": "text", "delta": answer})
			messages.append(Message(role='assistant', content=answer))
			if recovery:
				return finish_run("tools_withdrawn", step, TOOLS_WITHDRAWN)
			return finish_run("done", step)
		if not recovery and turn.tool_calls:
			repeated = 0 if new_result or waiting == len(turn.tool_calls) else repeated + 1
			if repeated >= MAX_REPEATED_TURNS and not warned:
				log(f"[LOG] repeated tool results for {repeated} turns; asking for a different step")
				messages.append(Message(role='user', content=REPETITION_WARNING))
				repeated, warned = 0, True
			elif repeated >= MAX_REPEATED_TURNS:
				log(f"[LOG] repeated tool results for {repeated} turns; restricting recovery to done")
				messages.append(Message(role='user', content=REPETITION_NUDGE))
				recovery = True
		if turn.stop_reason == "incomplete":
			# The output limit cut the model off mid-call. The registry has refused the
			# half-written arguments; left there, the model writes the same thing again
			# and is cut off again. Say what happened and where long output belongs.
			limit = f"{max_output_tokens} tokens" if max_output_tokens else "the output token limit"
			log(f"[LOG] output cut off at {limit}")
			messages.append(Message(role='user', content=TRUNCATION_NUDGE.format(limit=limit)))

	if recovery_turns >= MAX_RECOVERY_TURNS:
		return finish_run("stalled", max_steps, "Repeated tool calls; failed to finish during recovery")
	log(f"[LOG] hit max_steps {max_steps}")
	return finish_run("max_steps", max_steps)


def final_text(messages: list[InputItem] | None) -> str:
	"""The answer `done` returned, or '' if the loop ran out of steps without one.

	For plain-text answers use AgentRun.answer, which also knows the stop reason.
	"""
	if not messages or len(messages) < 2:
		return ""
	last, prev = messages[-1], messages[-2]
	names = {m["call_id"]: m["name"] for m in messages if m.get("type") == "function_call"}
	if last.get("role") == "assistant" and prev.get("type") == "function_call_output" \
	   and names.get(prev["call_id"]) == DONE_TOOL:
		return last["content"]
	return ""
