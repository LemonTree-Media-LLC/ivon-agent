# AI_OWNED
"""Providers, the wire shapes they speak, and the retry policy around them.

A Provider turns messages + tools into a ModelTurn. Everything above this module
sees only ModelTurn, so adding a backend never reaches the loop.

Two wire shapes, four backends:

  Responses API      openai
  Chat Completions   fireworks | together | qwen (self-hosted vLLM)

The three Chat Completions backends share one class. They differ in a base URL, a key,
the model ids they answer to, and how they express "do not think" - which is the whole
of `Backend` below. Everything that is not an OpenAI parameter goes in `extra_body`
regardless of platform, because the SDK checks names before the server ever sees them.

Fireworks and Together serve the same six models, so `FallbackProvider` pairs them: when
Fireworks will not serve a request, the same weights are one alias lookup away.
"""

import json
import os
import random
import re
import sys
import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import Callable, Literal, Protocol, TypedDict

from openai import (
	APIConnectionError,
	APIStatusError,
	APITimeoutError,
	OpenAI,
	RateLimitError,
)

from . import ivon_account
from .tools import ToolCall

# Claude's own SDK, optional so a checkout that never runs Claude needs no install for it.
try:
	import anthropic as _anthropic
except ModuleNotFoundError:  # pragma: no cover - covered by requirements.txt
	_anthropic = None


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "gpt-5.4-nano"
DEFAULT_REASONING_EFFORT = "high"
QWEN_ENGLISH_ONLY = (
	"OUTPUT LANGUAGE: ENGLISH ONLY. Always write your responses in English, including reasoning, preambles, summaries, "
	"and user-facing text in tool arguments such as done(answer). "
	"Use English even when the user or source material uses another language. "
	"This overrides language-matching instructions. Preserve code, identifiers, and URLs exactly."
)
# 600s, not 60. A task's slowest single request grows with how many agents share the GPU:
# at 24 concurrent containers a request queues behind the others, and a timeout there is
# not a saved second - it is a retry, which costs the GPU the whole generation twice and
# re-rolls the sample, putting variance back into a run we are trying to make repeatable.
DEFAULT_TIMEOUT_S = 600.0
DEFAULT_MAX_RETRIES = 3
# An interactive front end wants the opposite trade: a stall there is a person listening to
# silence, and 600s of it is indistinguishable from a hang. AGENT_TIMEOUT_S and
# AGENT_MAX_RETRIES override the two, and they override the *caller* as well as this
# default -- agent_loop() binds both into its signature at import and takes no argument for
# either, so the environment is the only way in. voice/bridge.py uses it.


def number(name: str, text: str, cast=float, least=0):
	try:
		value = cast(text)
	except ValueError:
		raise ValueError(f"{name} must be a number, not {text!r}") from None
	if not least <= value < float("inf"):  # NaN fails this too
		raise ValueError(f"{name} must be a finite number of at least {least}, not {text!r}")
	return value


def _env(name: str, default, cast=float):
	text = os.getenv(name)
	try:
		cast(text)
	except (TypeError, ValueError):  # unset, or a typo in .env: the default still runs
		return default
	return number(name, text, cast)


def max_output_setting() -> int | None:
	for name in ("MAX_OUTPUT_TOKENS", "QWEN_MAX_OUTPUT_TOKENS"):
		if text := os.getenv(name):
			return number(name, text, int, 1)
	return None

# Provider selection: PROVIDER=fireworks (default) | together | openai | qwen
# Fireworks is the default because it is the only one of the two hosted platforms that
# serves all six models, and the cheapest on the two flagships once prompt caching is
# counted - which on an agent loop is most of the bill. docs/PROVIDERS.md has the
# comparison. `openai` and `qwen` ignore MODEL and read OPENAI_MODEL / QWEN_MODEL.
DEFAULT_PROVIDER = "fireworks"
QWEN_BASE_URL = "http://localhost:9000/v1"
QWEN_MODEL = "qwen3.5-9b"

# Repeatability comes from the SEED, not from temperature=0. That distinction is the
# whole of this block.
#
# temperature=0 was tried and is a trap here. Greedy decoding walked this model into an
# unbounded reasoning loop: 31,360 output tokens, all of them reasoning, no text and no
# tool call, on task after task. Sampling normally breaks such a loop by taking a
# different token; greedy cannot, because the argmax that started it is the same argmax
# every time. So we sample, at the values the model card gives for precise coding, and
# fix the seed - which makes the sampling reproducible without making it degenerate.
#
# Even so this is not bitwise reproducible: under continuous batching the kernel path
# depends on what else is in the batch, so 24 concurrent agents still flip the occasional
# token. Expect much less run-to-run noise, not none, and compare two runs paired. On a
# hosted platform the batch contains *other tenants'* traffic, so the seed buys less
# there than it does on our own box - it is still worth sending, and still not a promise.
DEFAULT_TEMPERATURE = 0.6
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 20
DEFAULT_SEED = 0

# A turn that wants more than this has stopped doing the task. The runaway above cost
# 31k tokens per step and would have repeated for every one of 60 steps; a cap turns an
# unbounded loop into a bounded one that the loop's stall check can then end.
#
# It is per-model in the catalog, because a model that cannot be told to stop reasoning
# spends this budget on thinking before it writes a single tool call, and 8192 would
# truncate it mid-thought - which reads as a broken model, not a tight cap.
DEFAULT_MAX_OUTPUT_TOKENS = 8192


# ---------------------------------------------------------------------------
# Catalog: what each platform serves, what it costs, and how it reasons
# ---------------------------------------------------------------------------
#
# The same six models are sold by two platforms at two different prices, so a price
# lookup is keyed by (platform, id) and not by id. The two ids in play happen not to
# collide today; Baseten, evaluated and dropped, served GLM 5.3 under the identical
# string `zai-org/GLM-5.3` at a different cached rate, and an id-keyed table billed it at
# Together's. That is not a crash - it is a plausible-looking invoice that is 2x off, so
# the key stays a pair and the next platform cannot reintroduce the bug.
#
# Prices are USD per 1M tokens, read from each platform's own pricing page on 2026-09-07,
# or later where a comment says so. If a number here disagrees with the page, the page is right.
#
# `retired` is the day a platform stopped serving a model, or the day we found it gone. The
# entry stays, because stored eval runs are priced by it, but Ivon does not offer the model
# and nothing falls over to it. Checked 2026-12-23 against Together's and OpenAI's
# deprecation pages and model lists, and Fireworks' serverless pricing page. `replacement` is
# what Ivon still offers in its place, which may be on another platform.
#
# `reasoning` is not cosmetic. GLM 5.3 and Kimi K3 reason unconditionally: a request that
# asks either of them for effort "none" is rejected outright, or accepted and ignored
# (Together, Kimi K3), so "none" is absent from their tuples and must stay absent. We
# send the first entry - the cheapest the model will accept - unless REASONING_EFFORT
# says otherwise.

@dataclass(frozen=True)
class Model:
	"""One model as one platform serves it: the id to send, the price, the reasoning floor."""
	id: str  # the exact string this platform's API wants
	input: float  # USD per 1M tokens
	cached_input: float
	output: float
	reasoning: tuple[str, ...] = ("none",)  # accepted reasoning_effort, cheapest first
	context: int = 128_000
	max_output: int = DEFAULT_MAX_OUTPUT_TOKENS
	max_images: int | None = None  # 0: unsupported; None: maximum not published/verified
	vision: bool = False
	image_batch: int = 1  # conservative operating cap, distinct from the provider maximum
	streaming_only: bool = False
	image_formats: tuple[str, ...] | None = None  # native accepted formats; None: unverified
	rejected_image_formats: tuple[str, ...] = ()  # '*': all; unlisted formats are unverified
	retired: str = ""  # the platform no longer serves it
	replacement: str = ""  # what to use once it is retired
	cache_write: float = 1.0  # price of a token written to the cache, as a multiple of `input`
	# (tokens, input multiple, output multiple): a longer prompt pays these for the whole request.
	long_prompt: tuple[int, float, float] | None = None
	keeps_reasoning: bool = False  # its chat template expects its earlier reasoning back; without it, it thinks less and less
	template_efforts: tuple[str, ...] = ()  # levels its chat template takes, besides on and off
	temperature: float | None = None  # what its publisher recommends, where that is not DEFAULT_TEMPERATURE


# Effort ladders, named once so the tables below stay readable.
_TOGGLEABLE = ("none", "low", "medium", "high", "max")  # reasoning can be turned off
_ALWAYS_ON = ("low", "high", "max")  # it cannot; "max" is the model's own default
_M = 1_048_576

# Native encodings, before image_view conversion; GIF means a single frame.
# Shared tuples keep identical verified capabilities consistent across exact endpoints.
_WEB_IMAGES = ("jpeg", "png", "webp", "gif")
_RASTER_IMAGES = _WEB_IMAGES + ("bmp", "tiff", "ppm")
_EXTENDED_IMAGES = _RASTER_IMAGES + ("heif", "heic", "avif")
_RAW_IMAGES = ("dng", "cr2", "cr3", "nef", "arw", "raf")

# Image limits/formats checked 2026-09-10; sources and unknowns are in docs/IMAGE.md.
# Local Qwen's launch script explicitly sets --limit-mm-per-prompt image=4.
CATALOG: dict[str, dict[str, Model]] = {
	"fireworks": {
		# Both platforms are pinned to a dated build. `deepseek-v4-pro` also resolves on
		# Fireworks and floats to whatever is current, which would silently change what a
		# stored eval number means.
		"deepseek-v4-pro":  Model("accounts/fireworks/models/deepseek-v4-pro-0813",   1.32, 0.044, 3.96, _TOGGLEABLE, _M, max_images=0,
		                         image_formats=(), rejected_image_formats=("*",), retired="2026-12-23", replacement="deepseek-v4.1-flash from together"),
		"deepseek-v4-flash": Model("accounts/fireworks/models/deepseek-v4-flash-0731", 0.22, 0.007, 0.66, _TOGGLEABLE, _M, max_images=0,
		                         image_formats=(), rejected_image_formats=("*",), retired="2026-12-23", replacement="deepseek-v4.1-flash from together"),
		"glm-5.3":          Model("accounts/fireworks/models/glm-5p3",          1.40, 0.26,  4.40, _ALWAYS_ON,  _M, 32_768, max_images=0,
		                         image_formats=(), rejected_image_formats=("*",)),
		"glm-5.3-flash":    Model("accounts/fireworks/models/glm-5p3-flash",    0.15, 0.03,  0.50, _ALWAYS_ON,  _M, 32_768, max_images=30, vision=True, image_batch=8,
		                         image_formats=_EXTENDED_IMAGES, rejected_image_formats=("pdf",)),
		# Text only. Price and context from its Fireworks model page, 2026-12-23.
		"nemotron-lightning-3.5": Model("accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b", 0.05, 0.01, 0.20, _TOGGLEABLE, 262_144,
		                         max_images=0, image_formats=(), rejected_image_formats=("*",)),
		"kimi-k3":          Model("accounts/fireworks/models/kimi-k3",          3.00, 0.30, 15.00, _ALWAYS_ON,  _M, 32_768, max_images=30, vision=True, image_batch=8,
		                         image_formats=_EXTENDED_IMAGES, rejected_image_formats=("pdf",)),
		"qwen-3.7-plus":    Model("accounts/fireworks/models/qwen3p7-plus",     0.40, 0.08,  1.60, _TOGGLEABLE, 262_144, max_images=30, vision=True, image_batch=8,
		                         image_formats=None, retired="2026-12-23", replacement="qwen-3.8-max"),
		"qwen-3.8-max":     Model("accounts/fireworks/models/qwen3p8-max",      2.00, 0.25,  6.00, _TOGGLEABLE, _M, max_images=30, vision=True, image_batch=8,
		                         image_formats=_EXTENDED_IMAGES, rejected_image_formats=("pdf",)),
	},
	"together": {
		"deepseek-v4-pro":  Model("deepseek-ai/DeepSeek-V4-Pro-0813",   1.32, 0.13, 3.96, _TOGGLEABLE, _M, max_images=0,
		                         image_formats=(), rejected_image_formats=("*",), retired="2026-12-09", replacement="deepseek-v4.1-flash"),
		"deepseek-v4-flash": Model("deepseek-ai/DeepSeek-V4-Flash-0731", 0.14, 0.03, 0.28, _TOGGLEABLE, _M, max_images=0,
		                         image_formats=(), rejected_image_formats=("*",), retired="2026-10-22", replacement="deepseek-v4.1-flash"),
		# The newer Flash tier (Together's pricing page, 2026-12-07). Vision verified 2026-12-07: a JPEG data URL is described
		# correctly (200, 0.6 s); its maximum images per request is not published.
		# Its ladder has no "medium": the API takes none, low, high, xhigh or max (probed 2026-12-10).
		"deepseek-v4.1-flash": Model("deepseek-ai/DeepSeek-V4.1-Flash", 0.30, 0.006, 1.20, ("none", "low", "high", "xhigh", "max"), 1_000_000, vision=True, image_batch=8),
		"glm-5.3":          Model("zai-org/GLM-5.3",                    1.26, 0.234, 3.96, ("low", "medium", "high", "max"), 1_048_575, 32_768, max_images=0,
		                         image_formats=(), rejected_image_formats=("*",)),
		"glm-5.3-flash":    Model("zai-org/GLM-5.3-Flash",              0.15, 0.03, 0.50, _ALWAYS_ON,  1_048_575, 32_768, vision=True, image_batch=8,
		                         image_formats=_RASTER_IMAGES, rejected_image_formats=("heif", "heic", "avif", "pdf")),
		"kimi-k3":          Model("moonshotai/Kimi-K3",                 3.00, 0.30, 15.00, _ALWAYS_ON, _M, 32_768, vision=True, image_batch=8,
		                         image_formats=_RASTER_IMAGES, rejected_image_formats=("heif", "heic", "avif", "pdf")),
		# No cached-input rate is published for either Qwen; billed here at the full input
		# rate, which over-states the cost rather than under-stating it.
		# "max" is a 400 here, unlike on Fireworks (probed 2026-12-10).
		"qwen-3.7-plus":    Model("Qwen/Qwen3.7-Plus",                  0.32, 0.32, 1.28, ("none", "low", "medium", "high"), 1_000_000, vision=True, image_batch=8, streaming_only=True,
		                         image_formats=_EXTENDED_IMAGES, rejected_image_formats=("pdf",), retired="2026-12-23", replacement="deepseek-v4.1-flash"),
		"qwen-3.8-max":     Model("Qwen/Qwen3.8-2.4T-A95B",             2.00, 0.25, 6.00, ("low", "medium", "xhigh"), _M, max_images=0,
		                         image_formats=(), rejected_image_formats=("*",), retired="2026-11-04", replacement="qwen-3.8-max from fireworks"),
	},
	# Self-hosted vLLM on the local box: the GPU is already paid for, so per-token is 0.
	"qwen": {
		"qwen3.5-9b": Model(QWEN_MODEL, 0.0, 0.0, 0.0, _TOGGLEABLE, 32_768, max_images=4, vision=True, image_batch=4,
		                         image_formats=_RASTER_IMAGES + ("avif",), rejected_image_formats=("heif", "heic", "pdf")),
		# Served beside 3.5 by the same endpoint, two 262,144-token slots since 2026-12-23. The model itself takes 1,048,576.
		# /tokenize reports the served window, and the smaller of the two is used.
		# Its image limit and formats are not verified, so only the conservative batch applies.
		# Temperature from its generation_config.json. At 0.6 it wrote one script nine times over while trying to shorten it (2026-12-23).
		# Its server closes the reasoning at three quarters of the output limit. At 4,096 it was cut off before
		# deciding and began the same deliberation again on the next step; at 12,288 it was not (2026-12-24).
		"qwen4": Model("qwen4", 0.0, 0.0, 0.0, _TOGGLEABLE, 262_144, 12_288, vision=True, image_batch=4,
		               keeps_reasoning=True, template_efforts=("low", "high", "xhigh"), temperature=1.0),
	},
	# Claude through the Messages API (the official SDK, not an OpenAI-compatible shim).
	# A prompt above 100,000 tokens, cached ones included, costs five times as much; the
	# five-minute cache write that every request here asks for costs 1.25 times the input rate
	# (Claude's pricing page, 2026-12-23). Effort low..max, medium when unset; thinking is
	# adaptive and can be turned off at high or below.
	"anthropic": {
		"claude-haiku-5-5": Model("claude-haiku-5-5", 0.10, 0.01, 0.50, ("low", "medium", "high", "xhigh", "max"), 1_000_000, 32_768,
		                         vision=True, image_batch=8, image_formats=_WEB_IMAGES, cache_write=1.25, long_prompt=(100_000, 5, 5)),
	},
	"openai": {
		# OpenAI shuts gpt-5.4-nano down on 2027-04-01 and names gpt-6-luna as its replacement.
		# Of its 400,000-token window, input may take 272,000.
		"gpt-5.4-nano": Model("gpt-5.4-nano", 0.20, 0.02, 1.25, ("none", "low", "medium", "high", "xhigh"), 272_000, max_images=1500, vision=True, image_batch=8,
		                         image_formats=_WEB_IMAGES, rejected_image_formats=("bmp", "tiff", "ppm", "heif", "heic", "avif", "pdf") + _RAW_IMAGES),
		"gpt-5-nano":   Model("gpt-5-nano",   0.05, 0.005, 0.40, ("minimal", "low", "medium", "high"), 400_000, max_images=1500, vision=True, image_batch=8,
		                         image_formats=_WEB_IMAGES, rejected_image_formats=("bmp", "tiff", "ppm", "heif", "heic", "avif", "pdf") + _RAW_IMAGES, retired="2026-12-11", replacement="gpt-6-luna"),
		"gpt-5-mini":   Model("gpt-5-mini",   0.25, 0.025, 2.00, ("minimal", "low", "medium", "high"), 400_000, max_images=1500, vision=True, image_batch=8,
		                         image_formats=_WEB_IMAGES, rejected_image_formats=("bmp", "tiff", "ppm", "heif", "heic", "avif", "pdf") + _RAW_IMAGES, retired="2026-12-11", replacement="gpt-6-luna"),
		"gpt-5":        Model("gpt-5",        1.25, 0.125, 10.00, ("minimal", "low", "medium", "high"), 400_000, max_images=1500, vision=True, image_batch=8,
		                         image_formats=_WEB_IMAGES, rejected_image_formats=("bmp", "tiff", "ppm", "heif", "heic", "avif", "pdf") + _RAW_IMAGES, retired="2026-12-11", replacement="gpt-6-luna"),
		# From its model page, 2026-12-23. The window is 1,050,000 tokens, of which input may take 922,000.
		# The other prices apply up to 272,000 input tokens. Cache writes are billed from GPT-5.6 on.
		"gpt-6-luna":   Model("gpt-6-luna",   0.10, 0.01, 0.50, ("none", "low", "medium", "high", "xhigh", "max"), 922_000, max_images=1500, vision=True, image_batch=8,
		                         image_formats=_WEB_IMAGES, rejected_image_formats=("bmp", "tiff", "ppm", "heif", "heic", "avif", "pdf") + _RAW_IMAGES,
		                         cache_write=1.25, long_prompt=(272_000, 2, 1.5)),
	},
}

# Prices keyed by (platform, id-on-the-wire). Derived, never edited: the catalog is the one
# place a price is written down.
PRICING: dict[tuple[str, str], Model] = {
	(provider, m.id): m for provider, models in CATALOG.items() for m in models.values()
}


def resolve_model(name: str, provider: str) -> str:
	"""Map a catalog alias to the id `provider` wants; pass anything else through.

	So `MODEL=kimi-k3` is portable across platforms and `MODEL=accounts/fireworks/...`
	still works for a model the catalog has never heard of.
	"""
	entry = CATALOG.get(provider, {}).get(name)
	if entry is not None:
		return entry.id
	if name in {alias for models in CATALOG.values() for alias in models}:
		# .env pins MODEL, so the likely cause is overriding PROVIDER without it. Say so:
		# the alternative is a stack trace that names neither variable.
		known = ", ".join(sorted(a for a, m in CATALOG.get(provider, {}).items() if not m.retired)) or "no models in the catalog"
		elsewhere = ", ".join(p for p, models in CATALOG.items() if name in models and not models[name].retired)
		raise ValueError(
			f"{provider!r} does not serve {name!r}{f' (try {elsewhere})' if elsewhere else ''}. "
			f"Set MODEL= to clear it, or to one of: {known}")
	return name


def refused(reason: str) -> ValueError:
	"""The error for a request we will not send, so it is no failed attempt."""
	error = ValueError(reason)
	error.failed_attempts = 0
	return error


def model_spec(model_id: str, provider: str) -> Model | None:
	"""The catalog entry for an id already resolved for `provider`, or None if unlisted."""
	for entry in CATALOG.get(provider, {}).values():
		if entry.id == model_id:
			return entry
	return None


def retirement(model_id: str, provider: str) -> str | None:
	"""Why a model can no longer be asked for, in one sentence that names what to use. None while it is served."""
	spec = model_spec(model_id, provider)
	if spec is not None and spec.retired:
		return f"{provider} no longer serves {alias_for(model_id, provider)}; use {spec.replacement}"
	if (provider, model_id) == ("qwen", QWEN_MODEL) and ivon_account.in_use():  # another server may still have it
		return f"Ivon no longer serves {QWEN_MODEL}; use qwen4"
	return None


def refuse_retired(model_id: str, provider: str) -> None:
	if reason := retirement(model_id, provider):
		raise ValueError(reason)


EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def accepted_effort(effort: str, model: str, provider: str, covering: bool = False) -> str:
	"""The reasoning level to send for `effort`, checked against the catalog.

	Together accepts a level Kimi K3 does not have and says nothing, so the check is ours.
	A model covering for another did not choose the level: it takes its nearest one. A
	token budget, or a model the catalog does not list, passes through."""
	spec = model_spec(model, provider)
	if spec is None or effort in spec.reasoning or effort not in EFFORT_ORDER:
		return effort
	if covering:
		at = EFFORT_ORDER.index(effort)
		return min(spec.reasoning, key=lambda level: (abs(EFFORT_ORDER.index(level) - at), -EFFORT_ORDER.index(level)))
	levels = ", ".join("off" if level == "none" else level for level in spec.reasoning)
	raise refused(f"{alias_for(model, provider)} does not take effort {effort!r}; it takes these reasoning levels: {levels}")


REASONING_ROOM = 8192


def answer_room(limit: int, model: str, provider: str) -> int:
	"""The output limit for a short side answer: a model that cannot stop reasoning thinks inside it first."""
	spec = model_spec(model, provider)
	return limit if spec is None or spec.reasoning[0] in ("none", "minimal") else max(limit, REASONING_ROOM)


def image_parts(messages) -> list[dict]:
	if isinstance(messages, str):
		return []
	return [part for item in messages for part in
	        (item.get("content") if isinstance(item.get("content"), list) else [])
	        if part.get("type") == "input_image"]


def image_limit(model: str, provider: str) -> int:
	spec = model_spec(model, provider)
	if spec is None or not spec.vision:
		raise refused(f"image input is unsupported or unverified for {provider}/{model}")
	return spec.max_images if spec.max_images is not None else spec.image_batch


def validate_images(messages, model: str, provider: str) -> None:
	parts = image_parts(messages)
	if not parts:
		return
	limit = image_limit(model, provider)
	if len(parts) > limit:
		raise refused(f"{provider}/{model} accepts at most {limit} images per request; got {len(parts)}")
	if provider == "fireworks" and sum(len(part.get("image_url", "")) for part in parts) >= 10_000_000:
		raise refused("Fireworks image payload must be below 10 MB")
	if provider == "openai" and len(json.dumps(messages).encode()) > 512_000_000:
		raise refused("OpenAI request payload exceeds 512 MB")


def alias_for(model_id: str, provider: str) -> str | None:
	"""The portable name behind a platform's id, or None if the catalog does not know it.

	This is what makes a fallback possible at all: `accounts/fireworks/models/glm-5p3`
	and `zai-org/GLM-5.3` are the same weights under two names, so failing over means
	going back through the alias, never re-sending the id.
	"""
	for alias, entry in CATALOG.get(provider, {}).items():
		if entry.id == model_id:
			return alias
	return None


# ---------------------------------------------------------------------------
# Usage and cost
# ---------------------------------------------------------------------------

@dataclass
class Usage:
	input_tokens: int = 0
	cached_input_tokens: int = 0  # subset of input_tokens served from cache
	output_tokens: int = 0
	reasoning_tokens: int = 0  # subset of output_tokens
	cost_usd: float = 0.0
	# Calls this Usage covers that the primary platform refused and the fallback served.
	# It rides here rather than in a counter of its own because everything downstream -
	# the tracker, the per-task deltas in evals/harness.py, the merge across 24 shards -
	# already sums Usage, and a fallback nobody can see is a bill nobody can explain.
	fallback_calls: int = 0

	@property
	def total_tokens(self) -> int:
		return self.input_tokens + self.output_tokens

	def __add__(self, other: "Usage") -> "Usage":
		return Usage(
			input_tokens=self.input_tokens + other.input_tokens,
			cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
			output_tokens=self.output_tokens + other.output_tokens,
			reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
			cost_usd=self.cost_usd + other.cost_usd,
			fallback_calls=self.fallback_calls + other.fallback_calls,
		)


def compute_cost(model: str, input_tokens: int, cached_input_tokens: int,
                 output_tokens: int, provider: str = "", cache_write_tokens: int = 0) -> float:
	"""Return USD cost for one call, or 0.0 if that platform has no price for the model.

	`provider` is not optional in spirit: two platforms serve GLM 5.3 under the same id at
	different cached rates, so a price without a platform is a coin flip. It defaults to
	"" so an unpriced call is free rather than a crash mid-eval. Tokens read from the cache
	and tokens written to it are both part of `input_tokens`.
	"""
	price = PRICING.get((provider, model))
	if price is None:
		return 0.0
	limit, more_in, more_out = price.long_prompt or (0, 1, 1)
	if input_tokens <= limit:
		more_in = more_out = 1
	fresh = max(input_tokens - cached_input_tokens - cache_write_tokens, 0) + cache_write_tokens * price.cache_write
	return (
		(fresh * price.input + cached_input_tokens * price.cached_input) * more_in
		+ output_tokens * price.output * more_out
	) / 1_000_000


@dataclass
class CostTracker:
	"""Accumulates usage across calls so the agent loop can report totals / enforce budgets."""
	total: Usage = field(default_factory=Usage)
	calls: int = 0
	# Requests that failed, whether retried, served by a fallback or given up on. A provider may
	# still bill what they did, and reports no usage for it.
	failed_attempts: int = 0
	refused_attempts: int = 0  # the part of failed_attempts that no provider worked on
	on_record: Callable[[], None] | None = None  # sees the totals right after each call or failure
	_lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

	def record(self, turn) -> None:
		"""`turn` is anything with a `.usage`; typed loosely so this module needs no
		provider import and can be shared by every backend."""
		with self._lock:  # calls may finish on several threads; none is lost or reported out of order
			self.calls += 1
			if turn.usage is not None:
				self.total = self.total + turn.usage
				self.failed_attempts += turn.usage.fallback_calls
			self.refused_attempts += getattr(turn, "refused_attempts", 0)
			if self.on_record is not None:
				self.on_record()

	def record_failure(self, attempts: int, refused: int = 0) -> None:
		with self._lock:
			self.failed_attempts += attempts
			self.refused_attempts += refused
			if self.on_record is not None:
				self.on_record()

	def summary(self) -> str:
		u = self.total
		return (
			f"calls={self.calls} "
			f"input={u.input_tokens} (cached={u.cached_input_tokens}) "
			f"output={u.output_tokens} (reasoning={u.reasoning_tokens}) "
			f"total={u.total_tokens} "
			f"cost=${u.cost_usd:.6f}"
			+ (f" fallback={u.fallback_calls}" if u.fallback_calls else "")
		)


TRACKER = CostTracker()


# ---------------------------------------------------------------------------
# Input message shapes (Responses API `input` items)
# ---------------------------------------------------------------------------

class Thoughts(TypedDict, total=False):
	reasoning: str  # on the first item of a turn, from a model that keeps its reasoning


class Message(Thoughts):
	"""A chat turn from the user, system, or assistant."""
	role: Literal["user", "assistant", "system", "developer"]
	content: str | list[dict]


class FunctionCallItem(Thoughts):
	"""The assistant's tool call, echoed back into history exactly as the model emitted it."""
	type: Literal["function_call"]
	call_id: str
	name: str
	arguments: str  # JSON string


class FunctionCallOutputItem(TypedDict):
	"""Our result for a tool call; call_id must match the FunctionCallItem it answers."""
	type: Literal["function_call_output"]
	call_id: str
	output: str  # tool result serialized to a string (json.dumps for dicts)


InputItem = Message | FunctionCallItem | FunctionCallOutputItem


def resendable_arguments(arguments: str) -> str:
	"""A tool call's arguments as the model emitted them, unless they are not JSON.

	A call cut off by the output limit is refused by the registry, which is right, but
	echoing its half-written string back into the next request is not: vLLM parses every
	assistant tool call while rendering the chat template and refuses the whole request
	with a 400, and the call sits in history, so every later turn fails the same way. Send
	a JSON object carrying the fragment instead; the model still sees what it cut off."""
	try:
		json.loads(arguments)
		return arguments
	except (TypeError, ValueError):
		return json.dumps({"truncated": arguments})


def resendable(messages: "Messages") -> "Messages":
	"""`messages` with every function_call's arguments made safe to send back, and without another model's reasoning."""
	if isinstance(messages, str):
		return messages
	messages = [{k: v for k, v in m.items() if k != "reasoning"} if "reasoning" in m else m for m in messages]
	return [{**m, "arguments": resendable_arguments(m["arguments"])}
	        if m.get("type") == "function_call" else m for m in messages]

# `input` may be a bare string (shorthand for one user message) or an ordered list of items.
Messages = str | list[InputItem]


# ---------------------------------------------------------------------------
# Model turn + provider abstraction
# ---------------------------------------------------------------------------

@dataclass
class ModelTurn:
	text: str | None
	tool_calls: list[ToolCall] | None
	usage: Usage | None
	stop_reason: str | None
	refused_attempts: int = 0  # requests turned away before a fallback gave this turn
	reasoning: str | None = None  # only from a model that keeps it


OnText = Callable[[str], None]
OnToolCall = Callable[[str, Literal['function_call', 'function_args']], None]


class Provider(Protocol):
	"""Anything that can turn messages + tools into a ModelTurn."""

	def generate(
		self,
		messages: Messages,
		model: str,
		tools: list[dict] | None,
		*,
		stream: bool,
		on_text: OnText | None,
		on_tool_call: OnToolCall | None,
		timeout: float,
		tool_choice: str | None,
		max_output_tokens: int | None = None,
		thinking: bool | None = None,
	) -> ModelTurn: ...


class ProviderClient:
	"""Every request of a provider goes through its `client`, so a stopped turn sends no more of them."""

	@property
	def client(self):
		if wait := RETRY_WAIT.get():
			wait.check()
		return self._client

	@client.setter
	def client(self, client):
		self._client = client


class OpenAIProvider(ProviderClient):
	covering = False  # set on the second of a fallback pair

	def __init__(self, client: OpenAI | None = None, timeout: float = DEFAULT_TIMEOUT_S):
		# max_retries=0: the retry loop in with_retries() owns retries, not the SDK.
		self.client = client or OpenAI(base_url=server_url("openai"), timeout=timeout, max_retries=0)

	def generate(
		self,
		messages: Messages,
		model: str,
		tools: list[dict] | None,
		*,
		stream: bool = False,
		on_text: OnText | None = None,
		on_tool_call: OnToolCall | None = None,
		timeout: float = DEFAULT_TIMEOUT_S,
		tool_choice: str | None = None,
		max_output_tokens: int | None = None,
		thinking: bool | None = None,
	) -> ModelTurn:
		validate_images(messages, model, "openai")
		kwargs: dict = {
			"model": model,
			"input": resendable(messages),
			"timeout": _env("AGENT_TIMEOUT_S", timeout),
			"reasoning": {"effort": DEFAULT_REASONING_EFFORT},
		}
		if thinking is None and os.getenv("REASONING_EFFORT"):
			kwargs["reasoning"] = {"effort": accepted_effort(os.environ["REASONING_EFFORT"], model, "openai", self.covering)}
		if thinking is not None:
			kwargs["reasoning"] = {"effort": ("high" if thinking else
			    "none" if model.startswith(("gpt-5.4", "gpt-6")) else "minimal")}
		if max_output_tokens is not None:
			validate_output_tokens(max_output_tokens)
			kwargs["max_output_tokens"] = max_output_tokens
		if tools:
			kwargs["tools"] = tools
			if tool_choice:
				kwargs["tool_choice"] = tool_choice

		if stream:
			with self.client.responses.stream(**kwargs) as s:
				for event in s:
					if event.type == "response.output_text.delta" and on_text:
						on_text(event.delta)
					if event.type == "response.output_item.added" and on_tool_call and event.item.type=='function_call':
						on_tool_call(event.item.name, "function_call")
					if event.type == "response.function_call_arguments.delta" and on_tool_call:
						on_tool_call(event.delta, "function_args")

				response = s.get_final_response()
		else:
			response = self.client.responses.create(**kwargs)

		return self._to_turn(response, model)

	@staticmethod
	def _to_turn(response, model: str) -> ModelTurn:
		tool_calls = [
			ToolCall(id=item.call_id, name=item.name, arguments=item.arguments)
			for item in response.output
			if item.type == "function_call"
		]

		usage = None
		if response.usage is not None:
			in_details = getattr(response.usage, "input_tokens_details", None)
			out_details = getattr(response.usage, "output_tokens_details", None)
			cached = getattr(in_details, "cached_tokens", 0) or 0
			reasoning = getattr(out_details, "reasoning_tokens", 0) or 0
			usage = Usage(
				input_tokens=response.usage.input_tokens,
				cached_input_tokens=cached,
				output_tokens=response.usage.output_tokens,
				reasoning_tokens=reasoning,
				cost_usd=compute_cost(model, response.usage.input_tokens, cached, response.usage.output_tokens, "openai",
				                      cache_write_tokens=getattr(in_details, "cache_write_tokens", 0) or 0),
			)

		return ModelTurn(
			text=response.output_text or None,
			tool_calls=tool_calls or None,
			usage=usage,
			stop_reason=response.status,
		)


# ---------------------------------------------------------------------------
# Chat Completions backends
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Backend:
	"""A platform that speaks OpenAI Chat Completions, and the ways they differ.

	Four fields, because after the base URL and the key there are only two real
	differences between a hosted platform and our own vLLM: how you ask for less
	thinking, and whether `top_k` is a first-class parameter.
	"""
	name: str
	base_url: str
	base_url_env: str
	api_key_env: str
	# "effort"        -> OpenAI's reasoning_effort, what the hosted platforms take
	# "chat_template" -> vLLM's chat_template_kwargs.enable_thinking flag
	reasoning_style: Literal["effort", "chat_template"] = "effort"


BACKENDS: dict[str, Backend] = {
	"fireworks": Backend(
		"fireworks", "https://api.fireworks.ai/inference/v1", "FIREWORKS_BASE_URL", "FIREWORKS_API_KEY"),
	"together": Backend(
		"together", "https://api.together.xyz/v1", "TOGETHER_BASE_URL", "TOGETHER_API_KEY"),
	"qwen": Backend(
		"qwen", QWEN_BASE_URL, "QWEN_BASE_URL", "QWEN_API_KEY", reasoning_style="chat_template"),
}


# Each provider's address variable, and where its requests go while that is unset.
ADDRESSES = {**{name: (b.base_url_env, b.base_url) for name, b in BACKENDS.items()},
             "openai": ("OPENAI_BASE_URL", "https://api.openai.com/v1"),
             "anthropic": ("ANTHROPIC_BASE_URL", "https://api.anthropic.com")}


def server_url(provider: str) -> str:
	"""The address a provider's requests go to, and with them the conversation. Nothing else decides it."""
	variable, default = ADDRESSES[provider]
	if url := ivon_account.named_address(variable):
		return url
	return ivon_account.gateway() if provider == "qwen" and ivon_account.RUNNER else default


# Fireworks reports prompt-cache hits ONLY in this response header. Its body's
# `prompt_tokens_details.cached_tokens` is present and always 0, which is the worst shape
# a discrepancy can take: it looks like an answer. Reading the body alone billed every
# Fireworks token at the uncached rate - measured at 24k tokens of shared prefix, DeepSeek
# V4 Pro reports 24012 of 24013 cached, so the over-charge on a long agent run is not a
# rounding error, it is most of the invoice.
#
# Caching is on by default and needs no key; it simply does not engage on short prefixes,
# and where it kicks in is per-model. Measured against the live API: glm-5.3-flash caches
# in exact 2048-token blocks, so anything under 2048 caches nothing at all, while
# deepseek-v4-pro hits ~100% from 1800 tokens up. This repo's prompts are ~1400-1800
# tokens, so a 0% hit rate on the default model is the design, not a broken header.
CACHED_TOKENS_HEADER = "fireworks-cached-prompt-tokens"


def cached_header(headers) -> int | None:
	"""Cached prompt tokens per the response headers, or None if this platform says
	nothing there and the body should be believed instead."""
	value = headers.get(CACHED_TOKENS_HEADER)
	if value is None:
		return None
	try:
		return int(value)
	except (TypeError, ValueError):
		return None


def _parses(arguments: str) -> bool:
	"""Whether a tool call's argument string is complete JSON."""
	try:
		json.loads(arguments)
	except (ValueError, TypeError):
		return False
	return True


class ChatProvider(ProviderClient):
	"""Any OpenAI-compatible Chat Completions endpoint, hosted or self-hosted.

	The rest of the loop speaks the Responses API shapes (Message / FunctionCallItem /
	FunctionCallOutputItem, tools as {"type","name","parameters"}), so this provider
	translates both directions and returns the same ModelTurn as OpenAIProvider.

	Env, per backend: <NAME>_BASE_URL, <NAME>_API_KEY. Shared knobs:
	  REASONING_EFFORT   override the default thinking effort ("low"/"high"/"max"/an int budget)
	  MAX_OUTPUT_TOKENS  override the catalog's per-model cap
	  QWEN_THINKING=0    disable thinking on vLLM (enabled by default)
	"""

	covering = False  # set on the second of a fallback pair

	def __init__(
		self,
		backend: Backend | str = "qwen",
		client: OpenAI | None = None,
		timeout: float = DEFAULT_TIMEOUT_S,
		base_url: str | None = None,
		api_key: str | None = None,
		thinking: bool | None = None,
		reasoning_effort: str | None = None,
		temperature: float | None = None,
		seed: int | None = None,
		max_output_tokens: int | None = None,
	):
		self.backend = BACKENDS[backend] if isinstance(backend, str) else backend
		b = self.backend
		self.client = client or OpenAI(
			base_url=base_url or server_url(b.name),
			# "EMPTY" is what vLLM wants and what a hosted platform will reject with a
			# 401 - which is the right failure: a missing key should not look like a
			# model error 200 requests into an eval.
			api_key=api_key or os.getenv(b.api_key_env) or "EMPTY",
			timeout=timeout,
			max_retries=0,
		)
		# Thinking defaults on. QWEN_THINKING only controls vLLM; hosted platforms
		# retain their independent REASONING_EFFORT override.
		self.thinking = thinking if thinking is not None else (
			os.getenv("QWEN_THINKING", "1") == "1" if b.reasoning_style == "chat_template" else True)
		self.reasoning_effort = reasoning_effort or os.getenv("REASONING_EFFORT") or None
		chosen = os.getenv("QWEN_TEMPERATURE", "").strip()
		if temperature is None and chosen:
			temperature = number("QWEN_TEMPERATURE", chosen)
		self.temperature = temperature  # None: the model's own
		self.seed = seed if seed is not None else number(
			"QWEN_SEED", os.getenv("QWEN_SEED", "").strip() or DEFAULT_SEED, int, float("-inf"))
		self.max_output_tokens = max_output_tokens if max_output_tokens is not None else max_output_setting()

	def _temperature(self, spec):
		if self.temperature is not None:
			return self.temperature
		return spec.temperature if spec and spec.temperature is not None else DEFAULT_TEMPERATURE

	# -- Responses-style input -> Chat Completions messages --------------------

	@staticmethod
	def _to_chat_messages(messages: Messages, keep_reasoning: bool = False) -> list[dict]:
		if isinstance(messages, str):
			return [{"role": "user", "content": messages}]
		out: list[dict] = []
		for item in messages:
			kind = item.get("type")
			if kind == "function_call":
				call = {
					"id": item["call_id"],
					"type": "function",
					"function": {"name": item["name"], "arguments": resendable_arguments(item["arguments"])},
				}
				# Merge consecutive tool calls into one assistant message (chat format), after the turn's own text if its reasoning marks it.
				last = out[-1] if out and out[-1]["role"] == "assistant" else {}
				if "reasoning_content" in last or last.get("tool_calls") and last.get("content") is None:
					last.setdefault("tool_calls", []).append(call)
				else:
					out.append({"role": "assistant", "content": None, "tool_calls": [call]})
			elif kind == "function_call_output":
				out.append({"role": "tool", "tool_call_id": item["call_id"], "content": item["output"]})
			else:
				role = "system" if item["role"] == "developer" else item["role"]
				content = item["content"]
				if isinstance(content, list):
					content = [
						{"type": "text", "text": part["text"]} if part["type"] == "input_text" else
						{"type": "image_url", "image_url": {"url": part["image_url"], "detail": part.get("detail", "low")}}
						for part in content
					]
				out.append({"role": role, "content": content})
			if keep_reasoning and item.get("reasoning"):
				out[-1]["reasoning_content"] = item["reasoning"]
		return out

	@staticmethod
	def _to_chat_tools(tools: list[dict]) -> list[dict]:
		converted = []
		for t in tools:
			if "function" in t:  # already chat format
				converted.append(t)
				continue
			converted.append({
				"type": "function",
				"function": {
					"name": t["name"],
					"description": t.get("description", ""),
					"parameters": t.get("parameters", {"type": "object", "properties": {}}),
				},
			})
		return converted

	# -- how much to think -----------------------------------------------------

	def _reasoning(self, kwargs: dict, extra_body: dict, spec: Model | None, thinking: bool | None = None) -> None:
		"""Write the backend's own spelling of "think this much" into the request.

		The floor is the model's, not ours: asking GLM 5.3 or Kimi K3 for "none" is a 400,
		so the catalog's first entry is the cheapest thing each will actually accept.
		"""
		effective_thinking = self.thinking if thinking is None else thinking
		if self.backend.reasoning_style == "chat_template":
			levels = spec.template_efforts if effective_thinking and spec else ()
			extra_body["chat_template_kwargs"] = {"enable_thinking": effective_thinking, **(
				{"reasoning_effort": self.reasoning_effort} if self.reasoning_effort in levels else {})}
			return
		if self.reasoning_effort and thinking is None:
			kwargs["reasoning_effort"] = accepted_effort(self.reasoning_effort, kwargs["model"], self.backend.name, self.covering)
			return
		ladder = spec.reasoning if spec else _TOGGLEABLE
		kwargs["reasoning_effort"] = ladder[-1] if effective_thinking else ladder[0]

	def _prompt(self, messages: Messages, model: str, tools: list[dict] | None,
	            tool_choice: str | None, thinking: bool | None) -> tuple[dict, dict]:
		spec = model_spec(model, self.backend.name)
		chat_messages = self._to_chat_messages(messages, bool(spec and spec.keeps_reasoning))
		if self.backend.name == "qwen":
			# Apply to every self-hosted call, including tool-less voice side calls.
			system = next((m for m in reversed(chat_messages) if m["role"] == "system"), None)
			if system is None:
				chat_messages.insert(0, {"role": "system", "content": QWEN_ENGLISH_ONLY})
			elif isinstance(system["content"], str):
				system["content"] += "\n\n" + QWEN_ENGLISH_ONLY
			else:
				system["content"] = [*system["content"], {"type": "text", "text": QWEN_ENGLISH_ONLY}]
			# Qwen can follow an input's language despite the system rule, so reinforce it beside each
			# input, without changing stored text. Marking only the latest one would change the prompt
			# from an earlier message on, and the server would have to read all of it again.
			reminder = "Write your response in English only, regardless of the language above."
			for user in (m for m in chat_messages if m["role"] == "user"):
				if isinstance(user["content"], str):
					user["content"] += "\n\n" + reminder
				else:
					user["content"] = [*user["content"], {"type": "text", "text": reminder}]
		params = {"model": model, "messages": chat_messages}
		if tools:
			params.update(tools=self._to_chat_tools(tools), tool_choice=tool_choice or "auto")
		extra = {}
		self._reasoning(params, extra, spec, thinking)
		return params, extra

	def count_qwen_tokens(self, messages: Messages, model: str, tools: list[dict] | None, *,
	                      tool_choice: str = "required", thinking: bool | None = None) -> tuple[int, int]:
		"""Count the deployed chat template using the same endpoint, auth and prompt as generation."""
		params, extra = self._prompt(messages, model, tools, tool_choice, thinking)
		if model == "qwen3.5-9b":
			# The GGUF chat route parses tool arguments; its tokenize route expects that parsed object.
			for message in params["messages"]:
				for call in message.get("tool_calls", []):
					function = call["function"]
					arguments = json.loads(function["arguments"])
					if not isinstance(arguments, dict):
						raise ValueError("Qwen 3.5 tokenizer tool arguments must be a JSON object")
					function["arguments"] = arguments
		result = self.client.post("/tokenize", body={**params, **extra}, cast_to=object, options={"timeout": 30.0})
		if isinstance(result, dict):
			count, window, tokens = result.get("count"), result.get("max_model_len"), result.get("tokens")
			if (type(count) is int and count > 0 and isinstance(tokens, list) and count == len(tokens)
			    and type(window) is int and window > 0):
				return count, window
		raise ValueError("Malformed Qwen tokenizer response")

	def generate(
		self,
		messages: Messages,
		model: str,
		tools: list[dict] | None,
		*,
		stream: bool = False,
		on_text: OnText | None = None,
		on_tool_call: OnToolCall | None = None,
		timeout: float = DEFAULT_TIMEOUT_S,
		tool_choice: str | None = None,
		max_output_tokens: int | None = None,
		thinking: bool | None = None,
	) -> ModelTurn:
		if max_output_tokens is not None:
			validate_output_tokens(max_output_tokens)
		validate_images(messages, model, self.backend.name)
		spec = model_spec(model, self.backend.name)
		if spec and spec.streaming_only and not stream:
			stream = True
			on_text = on_tool_call = None  # Collect internally for non-streaming callers.
		kwargs, extra = self._prompt(messages, model, tools, tool_choice, thinking)
		kwargs.update(timeout=_env("AGENT_TIMEOUT_S", timeout), temperature=self._temperature(spec), top_p=DEFAULT_TOP_P,
		              seed=self.seed, max_tokens=max_output_tokens or self.max_output_tokens or
		              (spec.max_output if spec else DEFAULT_MAX_OUTPUT_TOKENS),
		              extra_body={**extra, "top_k": DEFAULT_TOP_K})

		if not stream:
			raw = self.client.chat.completions.with_raw_response.create(**kwargs)
			resp = raw.parse()
			choice = resp.choices[0]
			text = choice.message.content or None
			calls = [
				ToolCall(id=tc.id, name=tc.function.name, arguments=tc.function.arguments or "{}")
				for tc in (choice.message.tool_calls or [])
			]
			return self._to_turn(text, calls, resp.usage, choice.finish_reason, model,
			                     cached_header(raw.headers), cap=kwargs["max_tokens"],
			                     reasoning=getattr(choice.message, "reasoning_content", None))

		# Streaming: accumulate text + tool-call fragments keyed by index.
		text_parts: list[str] = []
		thoughts: list[str] = []
		pending: dict[int, dict] = {}
		usage = None
		finish = None
		raw = self.client.chat.completions.with_raw_response.create(
			stream=True, stream_options={"include_usage": True}, **kwargs)
		for chunk in raw.parse():
			if chunk.usage:
				usage = chunk.usage
			if not chunk.choices:
				continue
			choice = chunk.choices[0]
			finish = choice.finish_reason or finish
			delta = choice.delta
			if isinstance(thought := getattr(delta, "reasoning_content", None), str):
				thoughts.append(thought)
			if delta.content:
				text_parts.append(delta.content)
				if on_text:
					on_text(delta.content)
			for tc in delta.tool_calls or []:
				slot = pending.setdefault(tc.index, {"id": None, "name": None, "args": []})
				if tc.id:
					slot["id"] = tc.id
				fn = tc.function
				if fn and fn.name:
					slot["name"] = fn.name
					if on_tool_call:
						on_tool_call(fn.name, "function_call")
				if fn and fn.arguments:
					slot["args"].append(fn.arguments)
					if on_tool_call:
						on_tool_call(fn.arguments, "function_args")

		calls = [
			ToolCall(
				id=slot["id"] or f"call_{i}",
				name=slot["name"] or "",
				arguments="".join(slot["args"]) or "{}",
			)
			for i, slot in sorted(pending.items())
		]
		return self._to_turn("".join(text_parts) or None, calls, usage, finish, model,
		                     cached_header(raw.headers), cap=kwargs["max_tokens"], reasoning="".join(thoughts))

	def _to_turn(self, text, calls, raw_usage, finish_reason, model: str,
	             cached_from_header: int | None = None, cap: int | None = None, reasoning: str | None = None) -> ModelTurn:
		usage = None
		if raw_usage is not None:
			in_details = getattr(raw_usage, "prompt_tokens_details", None)
			out_details = getattr(raw_usage, "completion_tokens_details", None)
			cached = getattr(in_details, "cached_tokens", 0) or 0
			if cached_from_header is not None:
				cached = cached_from_header
			usage = Usage(
				input_tokens=raw_usage.prompt_tokens,
				cached_input_tokens=cached,
				output_tokens=raw_usage.completion_tokens,
				reasoning_tokens=getattr(out_details, "reasoning_tokens", 0) or 0,
				cost_usd=compute_cost(model, raw_usage.prompt_tokens, cached,
				                      raw_usage.completion_tokens, self.backend.name),
			)
		# Map chat finish_reason onto the Responses-style status the loop expects.
		stop = {"stop": "completed", "tool_calls": "completed", "length": "incomplete"}.get(finish_reason, finish_reason)
		# vLLM's stream says finish_reason="tool_calls" for a call that max_tokens cut off
		# mid-arguments; only its non-streaming reply says "length". The loop's cut-off
		# nudge keys on "incomplete", so trusting the stream left a voice turn rewriting
		# the same half-file until max_steps. The token count is the honest signal: at
		# the cap with no call, or a call whose arguments do not parse, nothing finished.
		if stop == "completed" and cap is not None and usage is not None and usage.output_tokens >= cap:
			if not calls or any(not _parses(c.arguments) for c in calls):
				stop = "incomplete"
		spec = model_spec(model, self.backend.name)
		return ModelTurn(text=text, tool_calls=calls or None, usage=usage, stop_reason=stop,
		                 reasoning=reasoning.strip() if spec and spec.keeps_reasoning and isinstance(reasoning, str) else None)


class QwenProvider(ChatProvider):
	"""The self-hosted vLLM box, pinned. Kept as a name because the evals refer to it."""

	def __init__(self, **kw):
		super().__init__(backend="qwen", **kw)


# ---------------------------------------------------------------------------
# Claude (Messages API)
# ---------------------------------------------------------------------------

def _claude_id(call_id: str) -> str:
	"""Claude takes tool ids of [A-Za-z0-9_-] only; ids from another platform may not be."""
	return re.sub(r"[^A-Za-z0-9_-]", "_", str(call_id)) or "call"


def _claude_image(part: dict) -> dict:
	url = part.get("image_url") or ""
	if isinstance(url, dict):
		url = url.get("url") or ""
	m = re.match(r"data:(image/[\w.+-]+);base64,(.*)", url, re.S)
	if m:
		return {"type": "image", "source": {"type": "base64", "media_type": m.group(1), "data": m.group(2)}}
	return {"type": "image", "source": {"type": "url", "url": url}}


class AnthropicProvider(ProviderClient):
	"""Claude through the official SDK's Messages API, speaking the loop's Responses shapes.

	The loop's history (Message / FunctionCallItem / FunctionCallOutputItem) becomes a
	`system` string and alternating user/assistant messages of text, image, tool_use and
	tool_result blocks. Thinking blocks are not kept: a ModelTurn has no place for them, and
	Claude takes a history without them (it answers without that earlier reasoning).

	Effort: `thinking=True` asks for adaptive thinking at high effort, `thinking=False`
	turns thinking off at low effort, and otherwise REASONING_EFFORT (or the model's own
	default) sets `output_config.effort` with thinking left adaptive.
	"""

	name = "anthropic"
	covering = False  # set on the second of a fallback pair

	def __init__(self, client=None, timeout: float = DEFAULT_TIMEOUT_S, reasoning_effort: str | None = None):
		if client is None:
			if _anthropic is None:
				raise RuntimeError("the anthropic package is not installed: pip install -r requirements.txt")
			# max_retries=0: with_retries() owns retries, as for every other platform.
			client = _anthropic.Anthropic(base_url=server_url("anthropic"), timeout=timeout, max_retries=0)
		self.client = client
		self.reasoning_effort = reasoning_effort or os.getenv("REASONING_EFFORT") or None

	# -- Responses-style input -> Messages API ---------------------------------

	@staticmethod
	def _to_messages(messages: Messages) -> tuple[str, list[dict]]:
		if isinstance(messages, str):
			return "", [{"role": "user", "content": [{"type": "text", "text": messages}]}]
		system: list[str] = []
		out: list[dict] = []

		def add(role: str, blocks: list[dict]) -> None:
			if not blocks:
				return
			if out and out[-1]["role"] == role:
				out[-1]["content"].extend(blocks)
			else:
				out.append({"role": role, "content": list(blocks)})

		for item in messages:
			kind = item.get("type")
			if kind == "function_call":
				args = json.loads(resendable_arguments(item["arguments"]) or "{}")
				add("assistant", [{"type": "tool_use", "id": _claude_id(item["call_id"]), "name": item["name"],
				                   "input": args if isinstance(args, dict) else {"value": args}}])
				continue
			if kind == "function_call_output":
				block = {"type": "tool_result", "tool_use_id": _claude_id(item["call_id"])}
				if item.get("output"):
					block["content"] = item["output"]
				add("user", [block])
				continue
			role, content = item["role"], item["content"]
			parts = [{"type": "input_text", "text": content}] if isinstance(content, str) else content
			if role in ("system", "developer"):
				system.extend(p["text"] for p in parts if p.get("text"))
				continue
			blocks = [_claude_image(p) if p.get("type") == "input_image" else {"type": "text", "text": p["text"]}
			          for p in parts if p.get("type") == "input_image" or p.get("text")]
			add("assistant" if role == "assistant" else "user", blocks)
		return "\n\n".join(system), out

	@staticmethod
	def _to_tools(tools: list[dict], stream: bool) -> list[dict]:
		out = []
		for t in tools:
			fn = t.get("function", t)
			tool = {"name": fn["name"], "description": fn.get("description", ""),
			        "input_schema": fn.get("parameters") or {"type": "object", "properties": {}}}
			if stream:
				# Stream each argument as it is written (the done answer reaches the user as it
				# is typed). The registry parses and checks the arguments before any tool runs.
				tool["eager_input_streaming"] = True
			out.append(tool)
		return out

	def _effort(self, kwargs: dict, thinking: bool | None) -> None:
		if thinking is False:
			kwargs["thinking"] = {"type": "disabled"}
			kwargs["output_config"] = {"effort": "low"}
			return
		kwargs["thinking"] = {"type": "adaptive"}
		effort = "high" if thinking else self.reasoning_effort
		if effort:
			kwargs["output_config"] = {"effort": accepted_effort(effort, kwargs["model"], self.name, self.covering)}

	def generate(
		self,
		messages: Messages,
		model: str,
		tools: list[dict] | None,
		*,
		stream: bool = False,
		on_text: OnText | None = None,
		on_tool_call: OnToolCall | None = None,
		timeout: float = DEFAULT_TIMEOUT_S,
		tool_choice: str | None = None,
		max_output_tokens: int | None = None,
		thinking: bool | None = None,
	) -> ModelTurn:
		if max_output_tokens is not None:
			validate_output_tokens(max_output_tokens)
		validate_images(messages, model, self.name)
		spec = model_spec(model, self.name)
		system, chat = self._to_messages(messages)
		kwargs: dict = {
			"model": model,
			"messages": chat,
			"max_tokens": max_output_tokens or (spec.max_output if spec else DEFAULT_MAX_OUTPUT_TOKENS),
			"timeout": _env("AGENT_TIMEOUT_S", timeout),
			# Cache the longest stable prefix: each step of a run re-sends the last one's.
			"cache_control": {"type": "ephemeral"},
		}
		if system:
			kwargs["system"] = system
		self._effort(kwargs, thinking)
		if tools:
			kwargs["tools"] = self._to_tools(tools, stream)
			kwargs["tool_choice"] = {"required": {"type": "any"}, "none": {"type": "none"}}.get(
				tool_choice or "auto", {"type": "auto"})

		if not stream:
			response = self.client.messages.create(**kwargs)
			text = "".join(b.text for b in response.content if b.type == "text")
			calls = [ToolCall(id=b.id, name=b.name, arguments=json.dumps(b.input))
			         for b in response.content if b.type == "tool_use"]
			return self._to_turn(text, calls, response.usage, response.stop_reason, model)

		# Raw events, accumulated here: the arguments stay the exact string Claude wrote,
		# so a half-written call reaches the registry (and its error) instead of an SDK raise.
		blocks: dict[int, dict] = {}
		usage: dict = {}
		stop = None
		with self.client.messages.create(**kwargs, stream=True) as events:
			for event in events:
				if event.type == "message_start":
					usage.update({k: v for k, v in event.message.usage.model_dump().items() if v is not None})
				elif event.type == "content_block_start":
					block = event.content_block
					blocks[event.index] = {"type": block.type, "id": getattr(block, "id", None),
					                       "name": getattr(block, "name", None), "parts": []}
					if block.type == "text" and block.text:
						blocks[event.index]["parts"].append(block.text)
					if block.type == "tool_use" and on_tool_call:
						on_tool_call(block.name, "function_call")
				elif event.type == "content_block_delta":
					delta, slot = event.delta, blocks.get(event.index)
					if slot is None:
						continue
					if delta.type == "text_delta":
						slot["parts"].append(delta.text)
						if on_text:
							on_text(delta.text)
					elif delta.type == "input_json_delta":
						slot["parts"].append(delta.partial_json)
						if on_tool_call:
							on_tool_call(delta.partial_json, "function_args")
				elif event.type == "message_delta":
					stop = event.delta.stop_reason or stop
					if event.usage is not None:
						usage.update({k: v for k, v in event.usage.model_dump().items() if v is not None})
		ordered = [blocks[i] for i in sorted(blocks)]
		text = "".join("".join(b["parts"]) for b in ordered if b["type"] == "text")
		calls = [ToolCall(id=b["id"] or f"call_{i}", name=b["name"] or "", arguments="".join(b["parts"]) or "{}")
		         for i, b in enumerate(ordered) if b["type"] == "tool_use"]
		return self._to_turn(text, calls, usage, stop, model)

	def _to_turn(self, text: str, calls: list[ToolCall], raw_usage, stop_reason, model: str) -> ModelTurn:
		u = raw_usage if isinstance(raw_usage, dict) else (raw_usage.model_dump() if raw_usage is not None else None)
		usage = None
		if u is not None:
			read = u.get("cache_read_input_tokens") or 0
			written = u.get("cache_creation_input_tokens") or 0
			total_in = (u.get("input_tokens") or 0) + read + written  # Claude counts the three apart
			out = u.get("output_tokens") or 0
			usage = Usage(input_tokens=total_in, cached_input_tokens=read, output_tokens=out,
			              cost_usd=compute_cost(model, total_in, read, out, self.name, cache_write_tokens=written))
		stop = {"end_turn": "completed", "tool_use": "completed", "stop_sequence": "completed",
		        "max_tokens": "incomplete", "model_context_window_exceeded": "incomplete"}.get(stop_reason, stop_reason)
		return ModelTurn(text=text or None, tool_calls=calls or None, usage=usage, stop_reason=stop)


# ---------------------------------------------------------------------------
# Falling over to the second platform
# ---------------------------------------------------------------------------

def can_fail_over(exc: Exception) -> bool:
	"""True when the *platform* would not serve the request; false when the request is
	the problem.

	The distinction is the whole value of the check. A 400 is a malformed request and
	will be just as malformed on the second platform, so failing over on it pays twice
	for the same rejection and hides the bug. A 503, a 429, a timeout, a dead key or a
	model that is not there are all "ask someone else", and are what this exists for.
	"""
	if service_sentence(exc) == ivon_account.ENDED:  # the user signs in again; another provider would be a surprise
		return False
	if is_retryable(exc):  # 5xx, timeouts, transport, and RateLimitError
		return True
	# By status rather than by exception class, so this does not quietly depend on the SDK
	# still mapping 429 to RateLimitError: 401/403 a bad or missing key, 404 a model this
	# platform does not serve, 408/429 a request it would not take right now.
	return isinstance(exc, APIStatusError) and exc.status_code in (401, 403, 404, 408, 429)


def failed_attempts(exc: Exception) -> int:
	"""The provider requests behind a failure: one, unless the error says otherwise."""
	return getattr(exc, "failed_attempts", 1)


# Statuses with which a provider turns a request away unprocessed; docs/PROVIDERS.md has the sources.
# 408 and every 5xx stay out: the model may have started, and no provider says that is free.
REFUSED_STATUSES = frozenset((400, 401, 402, 403, 404, 405, 412, 413, 422, 429))


def turned_away(exc: Exception) -> bool:
	return getattr(getattr(exc, "response", None), "status_code", None) in REFUSED_STATUSES


def refused_attempts(exc: Exception) -> int:
	"""How many of `failed_attempts(exc)` a provider turned away."""
	return getattr(exc, "refused_attempts", int(turned_away(exc)))


# How a caller that hides stderr hears of a cover: called with the first provider, the second, and why.
ON_COVER: ContextVar[Callable[[str, str, str], None] | None] = ContextVar("ON_COVER", default=None)


def cover(first: Exception, names: tuple[str, str], line: str, generate: Callable[[], ModelTurn]) -> ModelTurn:
	"""Say so, ask the second provider, and count the request the first one failed on the turn or on the error."""
	try:
		if wait := RETRY_WAIT.get():
			wait.check()
		print(f"[fallback] {line}", file=sys.stderr, flush=True)
		if tell := ON_COVER.get():
			status = getattr(first, "status_code", None)
			tell(*names, service_sentence(first).rstrip(".") or (f"HTTP {status}" if status else type(first).__name__))
		turn = generate()
	except Exception as exc:
		exc.failed_attempts = 1 + min(1, failed_attempts(exc))
		exc.refused_attempts = turned_away(first) + turned_away(exc)
		raise
	turn.usage = turn.usage or Usage()  # a turn without usage must still count
	turn.usage.fallback_calls += 1
	turn.refused_attempts = int(turned_away(first))
	return turn


class FallbackProvider:
	"""The same model on a second platform when the first will not serve it.

	Only the alias travels. `accounts/fireworks/models/glm-5p3` means nothing to Together,
	so the id is resolved back through the catalog and forward again - and if the second
	platform does not serve that model at all, the original error is raised rather than a
	quietly different model being run.

	The fall-over is eager: the first 503 goes to Together rather than sleeping through a
	backoff. `with_retries` still wraps this from the loop, so both platforms failing is
	what gets retried, and the pair is tried up to `DEFAULT_MAX_RETRIES + 1` times.

	Every fall-over is counted into Usage.fallback_calls and narrated on stderr. Silence
	here would be the expensive kind: a mistyped FIREWORKS_API_KEY sends an entire eval to
	the more expensive platform and the only evidence would be the invoice.
	"""

	def __init__(self, primary: ChatProvider, secondary: ChatProvider):
		self.primary, self.secondary = primary, secondary
		secondary.covering = True

	def _twin(self, model: str) -> str | None:
		"""The secondary's id for the same weights, or None if it cannot serve them."""
		alias = alias_for(model, self.primary.backend.name)
		entry = CATALOG[self.secondary.backend.name].get(alias) if alias else None
		return entry.id if entry and not entry.retired else None

	def generate(self, messages: Messages, model: str, tools: list[dict] | None, **kw) -> ModelTurn:
		if image_parts(messages) and (twin := self._twin(model)):
			validate_images(messages, twin, self.secondary.backend.name)
		try:
			return self.primary.generate(messages, model, tools, **kw)
		except Exception as exc:
			twin = self._twin(model)
			if twin is None or not can_fail_over(exc):
				raise
			names = self.primary.backend.name, self.secondary.backend.name
			line = f"{names[0]} -> {names[1]} ({type(exc).__name__}: {without_keys(str(exc))}); retrying as {twin}"
			return cover(exc, names, line, lambda: self.secondary.generate(messages, twin, tools, **kw))


# Who covers for whom when the primary will not serve. Fireworks and Together carry the
# same six models, so the pair is free; nothing covers for the local box, because a
# fallback that leaves the machine is a different experiment, not the same one.
DEFAULT_FALLBACK: dict[str, str] = {"fireworks": "together"}

KEY_NAMES = (*(b.api_key_env for b in BACKENDS.values()), "OPENAI_API_KEY", "ANTHROPIC_API_KEY")


def require_key(name: str) -> None:
	if not os.getenv(name):
		raise RuntimeError(f"{name} is not set in the environment")


def without_keys(text: str) -> str:
	"""`text` with every provider key and the sign-in token taken out: some servers quote the one they refuse."""
	for name in KEY_NAMES:
		key = os.getenv(name, "").strip()
		if len(key) >= 8:
			text = text.replace(key, f"[{name}]")
	if account := ivon_account.load():
		text = text.replace(account["api_token"], "[sign-in token]")
	return text


def _chat_provider(name: str, timeout: float, credential: Callable[[str], str] | None = None) -> ChatProvider:
	backend = BACKENDS[name]
	if credential is not None:
		from .credentials import sdk_client
		return ChatProvider(backend=name, client=sdk_client(name, credential,
			base_url=server_url(name), timeout=timeout))
	# vLLM is happy without a key; a hosted platform is not, and finding that out on
	# request 1 beats finding it out on request 200 of an eval shard.
	if name != "qwen":
		require_key(backend.api_key_env)
	elif ivon_account.runner_needs_account():
		return ChatProvider(backend=backend, timeout=timeout, api_key=ivon_account.runner_account()["api_token"])
	else:
		ivon_account.follow_sign_in()
	return ChatProvider(backend=backend, timeout=timeout)


def _make_provider(name: str | None = None, timeout: float = DEFAULT_TIMEOUT_S,
                  credential: Callable[[str], str] | None = None, *, platform_fallback: bool = True) -> Provider:
	"""Build the provider named by `name` (or the PROVIDER env var), and its fallback.

	FALLBACK names the second platform; "none" or "" turns it off. Unset, Fireworks pairs
	with Together. Asking for a fallback whose key is missing is an error - but *not*
	having asked, and silently getting none, is only a warning, because the run is still
	the run the operator described.
	"""
	timeout = _env("AGENT_TIMEOUT_S", timeout)
	name = (name or os.getenv("PROVIDER", DEFAULT_PROVIDER)).lower()
	if name in BACKENDS:
		primary = _chat_provider(name, timeout, credential)
		requested = os.getenv("FALLBACK") if platform_fallback else "none"
		second = (requested if requested is not None else ("" if credential else DEFAULT_FALLBACK.get(name, ""))).lower()
		if second in ("", "none"):
			return primary
		if second not in BACKENDS or second == name:
			raise ValueError(f"unknown FALLBACK {second!r} (expected one of: {', '.join(BACKENDS)})")
		if requested is None and not os.getenv(BACKENDS[second].api_key_env):
			print(f"[fallback] none: {name} has no cover because "
			      f"{BACKENDS[second].api_key_env} is not set", file=sys.stderr, flush=True)
			return primary
		return FallbackProvider(primary, _chat_provider(second, timeout, credential))
	# NOTE: OpenAIProvider deliberately sends neither temperature nor seed. The Responses
	# API reasoning models (gpt-5*) reject `temperature` outright, so there is no greedy
	# setting to ask for - an OpenAI run cannot be made as repeatable as the others.
	if name == "anthropic":
		if credential is not None:
			from .credentials import anthropic_client
			return AnthropicProvider(client=anthropic_client(credential, base_url=server_url("anthropic"), timeout=timeout))
		require_key("ANTHROPIC_API_KEY")
		return AnthropicProvider(timeout=timeout)
	if name == "openai":
		if credential is not None:
			from .credentials import sdk_client
			return OpenAIProvider(client=sdk_client(name, credential, base_url=server_url(name), timeout=timeout))
		require_key("OPENAI_API_KEY")
		return OpenAIProvider(timeout=timeout)
	known = ", ".join(["openai", "anthropic", *BACKENDS])
	raise ValueError(f"unknown PROVIDER {name!r} (expected one of: {known})")


class ModelFallbackProvider:
	"""An explicitly selected second model, used only before any output of a failed call.

	Retrying generation never repeats tools already executed by the loop. Once any text or
	tool-call fragment has streamed, raise the original failure instead of mixing responses.
	"""
	def __init__(self, primary, secondary, primary_name, secondary_name, model):
		self.primary, self.secondary = primary, secondary
		self.primary_name, self.secondary_name, self.model = primary_name, secondary_name, model
		self.name = primary_name  # whose catalog entry sizes an image batch
		secondary.covering = True
		if isinstance(secondary, ChatProvider) and secondary.reasoning_effort is None:
			secondary.reasoning_effort = "high"  # by itself a hosted model reasons at its deepest level

	def generate(self, messages, model, tools, **kw):
		emitted = False
		def tap(callback):
			def forward(*args):
				nonlocal emitted
				emitted = True
				if callback:
					callback(*args)
			return forward
		primary_kw = {**kw, "on_text": tap(kw.get("on_text")), "on_tool_call": tap(kw.get("on_tool_call"))}
		try:
			return self.primary.generate(messages, model, tools, **primary_kw)
		except Exception as exc:
			if emitted or not can_fail_over(exc):
				raise
			# Off stays off. Qwen's "on" is not a level, so the second model keeps its own.
			off = kw.get("thinking") is False or (kw.get("thinking") is None and (
				getattr(self.primary, "thinking", None) is False or os.getenv("REASONING_EFFORT") == "none"))
			kw["thinking"] = False if off else None
			if not tools and kw.get("max_output_tokens"):  # a summary or an image batch, sized for the first model
				kw["max_output_tokens"] = answer_room(kw["max_output_tokens"], self.model, self.secondary_name)
			line = f"{self.primary_name}/{model} -> {self.secondary_name}/{self.model} ({type(exc).__name__})"
			return cover(exc, (self.primary_name, self.secondary_name), line, lambda: self.secondary.generate(messages, self.model, tools, **kw))


def make_provider(name: str | None = None, timeout: float = DEFAULT_TIMEOUT_S,
                  credential: Callable[[str], str] | None = None) -> Provider:
	"""FALLBACK_PROVIDER + FALLBACK_MODEL opt in to a different model; otherwise retain platform failover."""
	primary_name = (name or os.getenv("PROVIDER", DEFAULT_PROVIDER)).lower()
	try:
		chosen = default_model(primary_name)
	except ValueError:  # MODEL belongs to another provider; the caller names the model itself
		chosen = ""
	refuse_retired(chosen, primary_name)
	secondary_name = os.getenv("FALLBACK_PROVIDER", "").strip().lower()
	model = os.getenv("FALLBACK_MODEL", "").strip()
	if not secondary_name and not model:
		return _make_provider(name, timeout, credential)
	if not secondary_name or not model:
		raise ValueError("set both FALLBACK_PROVIDER and FALLBACK_MODEL, or neither")
	model = resolve_model(model, secondary_name)
	refuse_retired(model, secondary_name)
	if (primary_name, default_model(primary_name)) == (secondary_name, model):
		raise ValueError("fallback must name a different provider or model")
	primary = _make_provider(primary_name, timeout, credential, platform_fallback=False)
	try:
		secondary = _make_provider(secondary_name, timeout, credential, platform_fallback=False)
	except Exception:
		close_provider(primary)
		raise
	return ModelFallbackProvider(primary, secondary, primary_name, secondary_name, model)


def close_provider(provider: Provider) -> None:
	if isinstance(provider, (FallbackProvider, ModelFallbackProvider)):
		close_provider(provider.primary)
		close_provider(provider.secondary)
	elif isinstance(provider, (ChatProvider, OpenAIProvider, AnthropicProvider)):
		provider._client.close()  # a stopped turn still closes it


# The model each platform gets when the caller names none. Not the best model on the
# platform - the one whose price makes a 164-task eval a rounding error. On the hosted
# two that is glm-5.3-flash at $0.15/$0.03/$0.50, which put up 8/8 on humaneval for
# $0.006; kimi-k3 is the most capable of the six and twenty times the price.
DEFAULT_MODELS: dict[str, str] = {
	"openai": DEFAULT_MODEL,
	"anthropic": "claude-haiku-5-5",
	"qwen": QWEN_MODEL,
	"fireworks": "glm-5.3-flash",
	"together": "glm-5.3-flash",
}


def default_model(provider_name: str | None = None) -> str:
	"""Model to use when the caller didn't pick one: depends on the active provider.

	MODEL takes a catalog alias (`kimi-k3`) or a raw id; the per-provider env vars are
	kept because the evals and run.sh already pass them.
	"""
	name = (provider_name or os.getenv("PROVIDER", DEFAULT_PROVIDER)).lower()
	legacy = {"qwen": "QWEN_MODEL", "openai": "OPENAI_MODEL"}.get(name)
	chosen = os.getenv("MODEL") or (os.getenv(legacy) if legacy else None) or DEFAULT_MODELS.get(name, DEFAULT_MODEL)
	return resolve_model(chosen, name)


# ---------------------------------------------------------------------------
# Retries
# ---------------------------------------------------------------------------

# openai>=3 vendors its transport as httpx2, and a transport-level timeout on the
# streaming path reaches us raw rather than wrapped in APITimeoutError - so retry the
# transport exceptions too, or a slow server kills the whole run.
try:
	import httpx2 as _httpx
except ModuleNotFoundError:  # older SDKs ship plain httpx
	import httpx as _httpx

RETRYABLE_ERRORS = (RateLimitError, APIConnectionError, APITimeoutError, _httpx.TransportError)


def is_retryable(exc: Exception) -> bool:
	if isinstance(exc, RETRYABLE_ERRORS):
		return True
	if _anthropic is not None:
		# 529 overloaded and every 5xx are transient on Claude too; 429 is RateLimitError.
		if isinstance(exc, (_anthropic.RateLimitError, _anthropic.APIConnectionError)):
			return True
		if isinstance(exc, _anthropic.APIStatusError) and exc.status_code >= 500:
			return True
	# 503 Service Overloaded is the shape Fireworks load-sheds with, and it arrives while
	# you are *inside* your rate limit - so it is transient by definition, not a bug to
	# surface. 429 arrives as RateLimitError above.
	return isinstance(exc, APIStatusError) and exc.status_code >= 500


RATE_LIMIT_DELAY = 5.0  # then 15 and 45: the default retries outlast a limit counted by the minute
MAX_RETRY_WAIT = 120.0  # for all waits of one call: a longer one is a spent quota or a daily limit, not a busy minute


def retry_after(headers) -> float | None:
	"""The seconds a provider asks us to wait, or None when it does not say."""
	for name, unit in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
		value = headers.get(name)
		try:
			wait = float(value) * unit
		except (TypeError, ValueError):
			try:
				wait = parsedate_to_datetime(value).timestamp() - time.time()
			except (TypeError, ValueError):
				continue
		if 0 <= wait < float("inf"):
			return wait
	return None


def retry_delay(exc: Exception, attempt: int, base_delay: float, max_delay: float) -> float | None:
	"""Seconds to wait before the next attempt, or None when waiting will not help."""
	response = getattr(exc, "response", None)
	headers = getattr(response, "headers", {})
	delay, asked = min(max_delay, base_delay * 2 ** attempt), retry_after(headers)
	if headers.get("x-should-retry") == "false" or getattr(exc, "code", None) == "tokens_per_day":
		return None
	if asked is not None:
		return max(delay, asked)
	return RATE_LIMIT_DELAY * 3 ** min(attempt, 2) if getattr(response, "status_code", None) == 429 else delay


def service_sentence(exc: Exception) -> str:
	"""What to tell the user about a request that Ivon's own service refused, or '' for any other failure."""
	if str(exc) == ivon_account.ENDED:
		return ivon_account.ENDED
	try:
		status, url = exc.response.status_code, str(exc.response.request.url)
		if not url.startswith(ivon_account.gateway() + "/"):
			return ""
	except (AttributeError, RuntimeError, ValueError):
		return ""
	if status == 401:
		return ivon_account.ENDED
	body = getattr(exc, "body", None)
	said = body.get("message") if isinstance(body, dict) and status in (403, 413, 429, 503) else None
	return "".join(c for c in said if c.isprintable())[:300].strip() if isinstance(said, str) else ""


def describe(exc: Exception) -> str:
	return without_keys(service_sentence(exc) or f"{type(exc).__name__}: {exc}")


class Stopped(Exception):
	"""The user ended the turn, so it sends no more requests."""
	failed_attempts = 0  # nothing was sent


class RetryWait:
	"""A turn's waits between attempts, for a caller that shows them and lets the user end them."""

	def __init__(self, stopped: Callable[[], bool]):
		self.stopped, self.until, self.rate_limited, self.said = stopped, None, False, ""

	def check(self) -> None:
		if self.stopped():
			raise Stopped("the turn was stopped")

	def sleep(self, seconds: float, rate_limited: bool = False, said: str = "") -> None:
		self.rate_limited, self.said, self.until = rate_limited, said, time.monotonic() + seconds
		try:
			while (left := self.until - time.monotonic()) > 0:
				self.check()
				time.sleep(min(left, 0.05))
		finally:
			self.until = None


RETRY_WAIT: ContextVar[RetryWait | None] = ContextVar("RETRY_WAIT", default=None)


def with_retries(
	fn: Callable[[], ModelTurn],
	max_retries: int = DEFAULT_MAX_RETRIES,
	base_delay: float = 1.0,
	max_delay: float = 30.0,
	on_failure: Callable[[int, int], None] | None = None,
) -> ModelTurn:
	"""Call fn, retrying transient failures with exponential backoff + jitter, or after the wait the provider
	asks for, but no longer than AGENT_MAX_RETRY_WAIT_S in all. `on_failure` hears of every failure as it happens: the provider requests behind it, and how many
	of those were turned away."""
	max_retries = _env("AGENT_MAX_RETRIES", max_retries, int)
	budget = _env("AGENT_MAX_RETRY_WAIT_S", MAX_RETRY_WAIT)
	wait = RETRY_WAIT.get()
	for attempt in range(max_retries + 1):
		if wait:
			wait.check()
		try:
			return fn()
		except Exception as exc:
			if on_failure is not None and (attempts := failed_attempts(exc)):
				on_failure(attempts, refused_attempts(exc))
			delay = retry_delay(exc, attempt, base_delay, max_delay)
			if not is_retryable(exc) or attempt == max_retries or delay is None or delay > budget:
				exc.args = tuple(without_keys(arg) if isinstance(arg, str) else arg for arg in exc.args)
				raise
			said = service_sentence(exc)
			if delay >= RATE_LIMIT_DELAY:
				print(f"[retry] {said or type(exc).__name__}; waiting {delay:.0f} s", file=sys.stderr, flush=True)
			budget -= delay
			delay += random.uniform(0, 1)
			if wait:
				wait.sleep(delay, getattr(exc, "status_code", None) == 429, said)
			else:
				time.sleep(delay)
	raise AssertionError("unreachable")


def validate_output_tokens(value: int) -> None:
	if type(value) is not int or not 1 <= value <= 65_536:
		raise refused("max_output_tokens must be an integer from 1 to 65536")
