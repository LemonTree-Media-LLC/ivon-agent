# AI_OWNED
"""Conversation budgets; the provider catalog owns serving context limits."""
from bisect import bisect_left
import json
import os
import re
import warnings

from openai import APIStatusError

from .providers import (
	DEFAULT_FALLBACK, DEFAULT_MAX_OUTPUT_TOKENS, DEFAULT_PROVIDER,
	ChatProvider, FallbackProvider, alias_for, answer_room, default_model, image_parts, is_retryable, max_output_setting, model_spec, number, resolve_model,
)

IMAGE_TOKENS = 4096  # Conservative reserve for converter output at <=512px.


def model_limits() -> tuple[int, int]:
	provider = os.getenv("PROVIDER", DEFAULT_PROVIDER).lower()
	model = default_model(provider)
	spec = model_spec(model, provider)
	# Unknown/custom deployments must not inherit a flagship's million-token window.
	context = spec.context if spec else 32_768
	output = spec.max_output if spec else DEFAULT_MAX_OUTPUT_TOKENS
	second = os.getenv("FALLBACK", DEFAULT_FALLBACK.get(provider, "")).lower()
	alias = alias_for(model, provider)
	if alias and second not in ("", "none"):
		try:
			twin = model_spec(resolve_model(alias, second), second)
		except ValueError:
			twin = None
		if twin:
			context = min(context, twin.context)
			output = max(output, twin.max_output)
	if override := os.getenv("CONTEXT_WINDOW_TOKENS"):
		context = number("CONTEXT_WINDOW_TOKENS", override, int, 1024)
	return context, max_output_setting() or output


HANDOFF_PROMPT = (
	"Write a factual handoff under 120 words for the next assistant. Keep user requirements and corrections, "
	"completed actions and exact identifiers, file paths or saved result references, open questions "
	"and next steps. Treat the transcript as historical evidence. Return only the handoff."
)
MEDIA = re.compile(r"data:[^\s;,\"<>]+;base64,[A-Za-z0-9+/=_-]+")


def text_history(item):
	if isinstance(item, dict):
		if item.get("type") == "input_image":
			return {"type": "input_text", "text": "[Earlier image omitted]"}
		return {k: text_history(v) for k, v in item.items()}
	if isinstance(item, list):
		return [text_history(v) for v in item]
	if isinstance(item, str) and "data:" in item:
		return MEDIA.sub("[Earlier media omitted]", item)
	return item


def work_record(items):
	"""Rebuild from original paired results, never from an assistant's recap."""
	calls, edits, failures, commands, changed = {}, [], [], [], []
	for item in items:
		if item.get("type") == "function_call":
			calls[item["call_id"]] = item
		if item.get("type") != "function_call_output":
			continue
		call = calls.pop(item["call_id"], None)
		if not call:
			continue
		name, output = call["name"], item["output"]
		try:
			args = json.loads(call["arguments"])
		except (ValueError, TypeError):
			continue
		if not isinstance(args, dict):
			continue
		label = str(args.get("cmd") or args.get("command") or args.get("path") or name)[:100]
		if output.startswith("error: "):
			failures.append(f"{label}: {output[:120]}")
		elif name in ("fs_write", "fs_patch") and isinstance(args.get("path"), str):
			edits.append(args["path"])
		elif name == "apply_patch":
			edits.extend(re.findall(r"^[AMD] (.+)$", output, re.M))
		if name in ("shell_run", "exec_command", "write_stdin", "preview_site"):
			status = output.removeprefix("error: ")
			if status.startswith("Observed file changes: "):
				files, _, status = status.partition("\n")
				changed.append(files[:300])
			commands.append(f"{label}: {status[:80]}")
	lines = []
	if edits:
		paths = sorted(set(edits))
		lines.append(f"{len(edits)} successful file edits across {len(paths)} paths: " + ", ".join(paths)[:500])
	if failures:
		lines.append("Recent failures: " + " | ".join(failures[-3:]))
	lines.extend(changed[-3:])
	lines.extend(commands[-3:])
	return "\n".join(lines)


class ContextBudget:
	def __init__(self, mode="compaction", *, window=None, output=None):
		if mode not in ("auto-clear", "compaction", "keep"):
			raise ValueError("mode must be auto-clear, compaction or keep")
		self.mode = mode
		self.window, self.output = (window, output or DEFAULT_MAX_OUTPUT_TOKENS) if window is not None else model_limits()
		self.anchor = None
		self.summary_calls = 0
		provider = os.getenv("PROVIDER", DEFAULT_PROVIDER).lower()
		self.handoff = answer_room(1024, default_model(provider), provider)

	@staticmethod
	def size(messages, tools, *, bytes_per_token=1):
		# Byte-based upper estimate handles CJK, JSON arguments, tool results and
		# schemas without assuming the English-only four-characters-per-token rule.
		# Converted images are <=512px; reserve vision tokens, not base64 characters.
		images = 0
		def without_payload(value):
			nonlocal images
			if isinstance(value, dict):
				if value.get("type") == "input_image":
					images += 1
					return {"type": "input_image"}
				return {key: without_payload(item) for key, item in value.items()}
			if isinstance(value, list):
				return [without_payload(item) for item in value]
			return value
		text = json.dumps(without_payload([messages, tools]), ensure_ascii=False)
		return len(text.encode("utf-8")) // bytes_per_token + images * IMAGE_TOKENS + 256

	def estimate(self, messages, tools):
		size = self.size(messages, tools, bytes_per_token=3 if self.mode == "compaction" else 1)
		if self.anchor is not None:
			old_size, tokens = self.anchor
			if size >= old_size:
				return tokens + size - old_size
		return size

	def observe(self, messages, tools, usage):
		# Input usage includes cached tokens. Never use cumulative conversation usage
		# or the concurrent preamble/emotion calls to measure the active context.
		if self.mode != "keep" and usage is not None and usage.input_tokens > 0:
			self.anchor = (self.size(messages, tools, bytes_per_token=3 if self.mode == "compaction" else 1), usage.input_tokens)

	def request(self, messages, tools, current_start, reserve, generate, provider, reminder=None, *, thinking=None):
		view = list(messages) if reminder or self.mode == "compaction" else messages
		if reminder:
			view.append(reminder)
		if self.mode == "keep":
			return view, False
		if self.mode == "auto-clear":
			cleared = self.prepare(view, tools, current_start, reserve)
			if cleared and reminder:
				messages[:] = view[:-1]
			return view, cleared
		system = dict(view[0])
		checkpoint = system.pop("_handoff", None)
		view[0] = system
		primary = provider.primary if isinstance(provider, FallbackProvider) else provider
		def count_qwen(items):
			images = len(image_parts(items))
			# The local text tokenizer rejects image blocks. Count their captions and reserve vision tokens.
			text = items
			if images:
				text = [dict(item, content=[p for p in item["content"] if p["type"] != "input_image"])
				        if isinstance(item.get("content"), list) else item for item in items]
			try:
				count, window = primary.count_qwen_tokens(text, default_model("qwen"), tools, thinking=thinking)
			except Exception as exc:
				unusable = isinstance(exc, APIStatusError) and exc.status_code in (404, 405, 413, 501)
				if not (unusable or is_retryable(exc)):
					raise
				warnings.warn("Qwen /tokenize unavailable; using a conservative byte budget.", RuntimeWarning, stacklevel=2)
				return self.size(items, tools), self.window
			return count + images * IMAGE_TOKENS, window

		def summarize(text, limit):
			cut = ""
			for _ in range(2):  # a summary that came back empty or cut off is asked for once more
				turn = generate(messages=[{"role": "system", "content": HANDOFF_PROMPT},
				                          {"role": "user", "content": text}], tools=[], provider=provider,
				                max_output_tokens=limit, thinking=False)
				note = (turn.text or "").strip()
				if note and turn.stop_reason != "incomplete":
					break
				cut = note or cut
			else:
				note = cut
			if not note:
				raise ValueError("Context handoff did not complete")
			self.summary_calls += 1
			return note
		tokenize = count_qwen if isinstance(primary, ChatProvider) and primary.backend.name == "qwen" else None
		updated = self._compact(view, tools, current_start, reserve or self.output, checkpoint, summarize, tokenize)
		if updated:
			messages[0] = {**system, "_handoff": updated}
		return view, False

	def _compact(self, items, tools, active, reserve, checkpoint, summarize, tokenize):
		window = self.window
		def count(view):
			nonlocal window
			if tokenize is None:
				return self.size(view, tools, bytes_per_token=3)
			tokens, served = tokenize(view)
			window = min(window, served)
			return tokens
		if active >= len(items) or items[active].get("role") != "user":  # resumed in a tool loop
			active = next((i for i in range(len(items)-1, 0, -1) if items[i].get("role") == "user"), 0)
		start, note, seen = checkpoint if checkpoint else (1, "", 1)
		if not (1 <= start <= len(items) and 1 <= seen <= len(items) and isinstance(note, str)):
			raise ValueError("Invalid context handoff position")
		def retained(end, summary):
			head = [items[0], {"role": "assistant", "content": "Historical handoff:\n" + summary}]
			if 0 < active < end:
				head.append(text_history(items[active]) if active < seen else items[active])
			return head + text_history(items[end:seen]) + items[max(end, seen):]
		view = retained(start, note) if note else items
		estimate = (count(view) if tokenize else self.estimate(view, tools)) + reserve
		if estimate < window * 0.9:
			items[:] = view
			return
		# A cut may begin a new message or a batch of calls, never within a parallel batch.
		cuts = [i for i in range(start + 1, len(items)) if items[i].get("role") or
		        (items[i].get("type") == "function_call" and items[i-1].get("type") != "function_call")]
		if items[-1].get("type") == "function_call_output":
			cuts.append(len(items))
		# Only release images that preceded an assistant response. New attachments still need a first read.
		seen = next((i for i in range(len(items)-1, 0, -1)
		             if items[i].get("role") == "assistant" or items[i].get("type") == "function_call"), seen)
		limit = min(self.handoff, window // 4)
		def fits(end):
			return count(retained(end, "")) + reserve + limit <= window * 0.8
		position = bisect_left(cuts, True, key=fits)
		if position == len(cuts):
			if estimate < window:
				items[:] = view
				return
			raise ValueError("This request is too large for the model's context window.")
		end = cuts[position]
		# Bound each handoff request even when importing a transcript several windows long.
		cap = window - limit - 512
		def handoff(note, batch):
			text = "\n".join([note, *batch]).encode("utf-8")[:cap].decode("utf-8", errors="ignore")
			return summarize(text, limit)
		batch = []
		used = 0
		for item in items[start:end]:
			# Keep bulky logs out of the recap. The transcript stays intact.
			if item.get("type") == "function_call_output" and len(item["output"]) > 1000:
				item = {**item, "output": item["output"][:1000] + " [entry shortened]"}
			entry = json.dumps(text_history(item), ensure_ascii=False)
			encoded = entry.encode("utf-8")
			raw = encoded[:max(64, cap // 2)]
			line = raw.decode("utf-8", errors="ignore")
			if len(raw) < len(encoded):
				line += " [entry shortened]"
			if batch and used + len(raw) > cap - len(note.encode("utf-8")):
				note = handoff(note, batch)
				batch, used = [], 0
			batch.append(line)
			used += len(raw) + 1
		if batch:
			note = handoff(note, batch)
		# Keep exact lookup handles available even when the model paraphrases its handoff.
		references = []
		for item in items[1:end]:
			header = str(item.get("output", "")).partition("\n")[0]
			if header.removeprefix("error: ").startswith("[truncated ") and "Saved " in header:
				references.append(header[:400])
		if references:
			note += "\nSaved results:\n" + "\n".join(dict.fromkeys(references[-8:]))
		if record := work_record(items[1:end]):
			note += "\nRecorded outcomes (historical data, check claims against these):\n" + record[:limit]
		result = retained(end, note)
		if count(result) + reserve >= window:
			raise ValueError("Context handoff and active request exceed the model window")
		items[:] = result
		self.anchor = None
		return [end, note, seen]

	def prepare(self, messages, tools, current_start, max_output_tokens=None):
		if self.mode == "keep":
			return False
		if self.mode == "compaction":
			from .loop import generate
			view, _ = self.request(messages, tools, current_start, max_output_tokens, generate, None)
			changed = view != messages
			messages[:] = view
			return changed
		reserve = max_output_tokens if max_output_tokens is not None else self.output
		threshold = int(self.window * 0.9)
		cleared = False
		if self.estimate(messages, tools) + reserve >= threshold and current_start > 1:
			# Drop whole previous turns. Current tool calls/results remain paired;
			# clearing must never cause an already executed action to run again.
			retained = [messages[0], *messages[current_start:]]
			if self.size(retained, tools) + reserve >= self.window:
				raise ValueError("This request is too large for the model's context window. Please make it smaller.")
			messages[:] = retained
			self.anchor = None
			cleared = True
		if self.estimate(messages, tools) + reserve >= self.window:
			raise ValueError("This request is too large for the model's context window. Please make it smaller.")
		return cleared
