# AI_OWNED
"""Ivon's Python adaptations of OpenAI Codex TUI components (Apache-2.0), ported from Rust and changed by
LemonTree Media LLC.
Upstream revision, modifications, copyright and license are in licenses/codex/.

Everything here is pure: text in, styled lines out. A line is a list of (style, text)
spans in prompt_toolkit's style language; ivon_terminal.py does the drawing and the keys.
"""
import difflib
import json
import os
import re
import unicodedata

from .providers import BACKENDS, CATALOG, DEFAULT_MODELS, alias_for, retirement
from .ivon_account import API_URL, named_server

COMMANDS = {
    "/model": "choose the model and reasoning effort",
    "/status": "show the session configuration and token usage",
    "/btw": "ask a separate read-only question",
    "/side": "ask a separate read-only question",
    "/diff": "show git diff, including untracked files",
    "/new": "start a new chat in this session",
    "/settings": "choose the model and reasoning effort",
    "/help": "show keyboard shortcuts",
    "/logout": "sign out of your Ivon account and exit",
    "/quit": "exit Ivon",
    "/exit": "exit Ivon",
}
# Shown by the popup. Aliases still run when typed in full.
HIDDEN_COMMANDS = ("/settings", "/exit", "/side")
# Refused while a turn is running, like Codex's available_during_task.
IDLE_COMMANDS = ("/model", "/settings", "/new")
MAX_POPUP_ROWS = 8
OUTPUT_PREVIEW_LINES = 3
DIFF_PREVIEW_LINES = 40

DIM, BOLD, CYAN, GREEN, RED, MAGENTA = "class:dim", "bold", "class:accent", "ansigreen", "ansired", "ansimagenta"


def matching_commands(draft: str) -> list[str]:
    """Codex command_popup: exact matches first, followed by case-insensitive prefixes."""
    if not draft.startswith("/") or any(c.isspace() for c in draft):
        return []
    prefix = draft.lower()
    matches = [name for name in COMMANDS if name.startswith(prefix) and (name not in HIDDEN_COMMANDS or name == prefix)]
    return sorted(matches, key=lambda name: name != prefix)[:MAX_POPUP_ROWS]


def elapsed_compact(seconds: int) -> str:
    minutes, seconds = divmod(seconds, 60)
    if not minutes:
        return f"{seconds}s"
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02}m {seconds:02}s"
    return f"{minutes}m {seconds:02}s"


def compact_tokens(value: int) -> str:
    """Port of Codex status/helpers.rs, including promotion at rounding boundaries."""
    if value < 1000:
        return str(max(value, 0))
    for threshold, divisor, suffix in ((999_500_000_000, 10**12, "T"), (999_500_000, 10**9, "B"),
                                        (999_500, 10**6, "M"), (1000, 1000, "K")):
        if value >= threshold:
            scaled = value / divisor
            decimals = 2 if scaled < 10 else 1 if scaled < 100 else 0
            number = f"{scaled:.{decimals}f}"
            return (number.rstrip("0").rstrip(".") if "." in number else number) + suffix


# ---------------------------------------------------------------------------
# Provider, model and reasoning choices
# ---------------------------------------------------------------------------

# What the terminal offers, first provider first: Qwen 4 to everyone, and every model a hosted
# provider still serves to whoever has that provider's key.
SUPPORTED = {"qwen": ("qwen4",), **{provider: tuple(alias for alias, spec in CATALOG[provider].items() if not spec.retired)
                                    for provider in ("together", "fireworks", "anthropic", "openai")}}
# Where Ivon finds Qwen when neither QWEN_BASE_URL nor `ivon config --qwen-base-url` says: the account gateway.
# The catalog's own default is the vLLM port on the serving box, which only the evals reach.
QWEN_URL = API_URL + "/v1"


def offered(provider: str, model: str | None) -> str | None:
    """The catalog alias behind a model's alias or id, when the terminal offers it."""
    return next((alias for alias in SUPPORTED[provider] if model in (alias, CATALOG[provider][alias].id)), None)


def default_choice(provider: str) -> str:
    return offered(provider, DEFAULT_MODELS[provider]) or SUPPORTED[provider][0]


def supported(provider: str | None, model: str | None, env=None) -> tuple[str, str]:
    """The nearest provider and model this machine can use to the ones asked for."""
    if provider not in SUPPORTED or not provider_ready(provider, env):
        provider = next(iter(SUPPORTED))
    return provider, offered(provider, model) or default_choice(provider)


def refusal(provider: str, model: str | None, env=None) -> str | None:
    """Why the terminal cannot run this model, in one sentence that names the fix. None when it can."""
    if provider not in SUPPORTED:
        return f"Unknown provider {provider!r}. Choose one of: {', '.join(SUPPORTED)}."
    if not provider_ready(provider, env):
        return f"{key_name(provider)} is not set. Export it and start Ivon again to use {provider}."
    if provider == "qwen":
        try:
            named_server(env)
        except ValueError as error:
            return f"{error}."
    if model and not offered(provider, model):
        entry = CATALOG[provider].get(model)
        if reason := retirement(entry.id if entry else model, provider):
            return f"{reason}."
        others = [other for other in SUPPORTED if offered(other, model)]
        fix = f"It runs on: {', '.join(others)}." if others else f"Choose one of: {', '.join(SUPPORTED[provider])}."
        return f"{provider} does not offer {model}. {fix}"
    return None


PROVIDER_NOTES = {
    "qwen": "Self-hosted Qwen",
    "fireworks": "Fireworks AI",
    "together": "Together AI",
    "openai": "OpenAI",
    "anthropic": "Anthropic",
}
EFFORTS = {
    "none": ("Off", "Answers without reasoning first"),
    "minimal": ("Minimal", "Fastest responses with little reasoning"),
    "low": ("Low", "Fast responses with lighter reasoning"),
    "medium": ("Medium", "Balances speed and reasoning depth for everyday tasks"),
    "high": ("High", "Greater reasoning depth for complex problems"),
    "xhigh": ("Extra high", "Extra high reasoning depth for complex problems"),
    "max": ("Max", "The deepest reasoning the model offers"),
}


def key_name(provider: str) -> str | None:
    """The environment variable holding the provider's key, or None when it needs none."""
    if provider == "qwen":
        return None
    if provider in BACKENDS:
        return BACKENDS[provider].api_key_env
    return {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}.get(provider)


def provider_ready(provider: str, env=None) -> bool:
    name = key_name(provider)
    return name is None or bool((os.environ if env is None else env).get(name))


def provider_choices(env=None) -> list[dict]:
    """The providers this machine can use: Qwen, and each hosted one whose key is present."""
    source = os.environ if env is None else env
    rows = []
    for provider in SUPPORTED:
        if provider_ready(provider, env):
            note = PROVIDER_NOTES[provider]
            if provider == "qwen":
                note += "  " + source.get(BACKENDS["qwen"].base_url_env, QWEN_URL)
            rows.append({"value": provider, "label": provider, "note": note})
    return rows


def model_choices(provider: str) -> list[dict]:
    rows = []
    for alias in SUPPORTED.get(provider, ()):
        spec = CATALOG[provider][alias]
        window = compact_tokens(spec.context) + " context"
        price = "self-hosted" if not (spec.input or spec.output) else f"${spec.input:.2f} in / ${spec.output:.2f} out per 1M"
        extras = "  images" if spec.vision and spec.max_images != 0 else ""
        rows.append({"value": alias, "label": alias, "note": f"{window}  {price}{extras}",
                     "default": alias == default_choice(provider)})
    return rows


def effort_choices(provider: str, model: str) -> list[str]:
    """Reasoning levels the picker may offer. `model` is a catalog alias or a raw id."""
    if provider in BACKENDS and BACKENDS[provider].reasoning_style == "chat_template":
        return ["none", "high"]  # vLLM's enable_thinking is a switch
    models = CATALOG.get(provider, {})
    spec = models.get(model) or next((m for m in models.values() if m.id == model), None)
    return list(spec.reasoning) if spec else ["none", "low", "medium", "high"]


def effort_label(provider: str, level: str | None) -> str:
    if not level:
        return ""
    if provider in BACKENDS and BACKENDS[provider].reasoning_style == "chat_template":
        return "thinking off" if level == "none" else "thinking on"
    return "off" if level == "none" else level


def model_label(provider: str, model_id: str) -> str:
    return alias_for(model_id, provider) or model_id


def thinking_argument(provider: str, effort: str | None):
    """What agent_loop's `thinking` takes for this choice. None leaves REASONING_EFFORT in charge."""
    if effort == "none":
        return False
    if effort and provider in BACKENDS and BACKENDS[provider].reasoning_style == "chat_template":
        return True
    return None


def explain_error(text: str, provider: str, env=None, interactive: bool = True) -> str:
    """Add the next step to a provider failure the user can fix."""
    env = os.environ if env is None else env
    other = "run /model to choose another provider" if interactive else "pass --provider to use another one"
    if "AuthenticationError" in text or "Error code: 401" in text:
        if provider == "qwen" and env.get("QWEN_BASE_URL", QWEN_URL).rstrip("/") == QWEN_URL:
            return "Your Ivon sign-in is missing or no longer valid. Run ivon login, then try again."
        if name := key_name(provider):
            return f"{provider} did not accept {name}. Check the key, or {other}."
    if "API_KEY is not set" in text:
        name = next(iter(re.findall(r"[A-Z_]+_API_KEY", text)), "the API key")
        return f"{name} is not set. Export it before starting Ivon, or {other}."
    if "Connection error" in text or "APIConnectionError" in text or "ConnectError" in text:
        if provider == "qwen":
            url = env.get(BACKENDS["qwen"].base_url_env, BACKENDS["qwen"].base_url)
            return f"Could not reach Qwen at {url}. Check the network and try again."
        return f"Could not reach {provider}. Check the network and try again."
    if "NotFoundError" in text or "non-serverless" in text or "no deployments" in text:
        choose = "Run /model to choose another model." if interactive else "Pass --model to use another one."
        return f"{provider} does not serve this model for your account. {choose} ({text})"
    return text


# ---------------------------------------------------------------------------
# Width, wrapping
# ---------------------------------------------------------------------------

def char_width(char: str) -> int:
    if unicodedata.combining(char) or unicodedata.category(char) in ("Mn", "Me", "Cf"):
        return 0
    return 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1


def text_width(text: str) -> int:
    return sum(char_width(c) for c in text)


def line_width(line) -> int:
    return sum(text_width(text) for _, text in line)


def clean(text: str) -> str:
    """Model and tool output is terminal text even when it carries control bytes."""
    return "".join(c for c in text.replace("\t", "    ") if c == "\n" or c.isprintable())


def wrap(spans, width: int, first=(), rest=None) -> list[list]:
    """Word-wrap styled spans. `first` and `rest` are the span prefixes of the first and later lines."""
    first = list(first)
    rest = [("", " " * line_width(first))] if rest is None else list(rest)
    room = max(8, width - line_width(first)), max(8, width - line_width(rest))
    words = []  # (style, text, is_space)
    for style, text in spans:
        for piece in re.findall(r"\s+|\S+", text):
            words.append((style, piece, piece.isspace()))
    lines, current, used = [], [], 0
    def flush():
        nonlocal current, used
        while current and current[-1][2]:
            current.pop()
        prefix = first if not lines else rest
        lines.append(prefix + [(style, text) for style, text, _ in current])
        current, used = [], 0
    for style, text, space in words:
        limit = room[0] if not lines else room[1]
        size = text_width(text)
        if used + size <= limit:
            if space and not current and lines:
                continue  # a wrapped line never starts with the space it broke on
            current.append((style, text, space))
            used += size
            continue
        if space:
            flush()
            continue
        if current:
            flush()
            limit = room[1]
        while text_width(text) > limit:  # a word longer than the line
            cut, size = 0, 0
            while cut < len(text) and size + char_width(text[cut]) <= limit:
                size += char_width(text[cut])
                cut += 1
            current.append((style, text[:cut], False))
            flush()
            text, limit = text[cut:], room[1]
        current.append((style, text, False))
        used = text_width(text)
    if current or not lines:
        flush()
    return lines


def truncate(text: str, width: int) -> str:
    if text_width(text) <= width:
        return text
    out, used = "", 0
    for char in text:
        if used + char_width(char) > max(1, width - 1):
            break
        out += char
        used += char_width(char)
    return out + "…"


# ---------------------------------------------------------------------------
# Markdown, a line at a time so an answer can be drawn while it streams
# ---------------------------------------------------------------------------

INLINE = re.compile(
    r"(?P<code>`+)(?P<code_text>.+?)(?P=code)"
    r"|\*\*(?P<bold>[^\s*](?:.*?[^\s])?)\*\*"
    r"|__(?P<bold2>[^\s_](?:.*?[^\s])?)__"
    r"|(?<![\w*])\*(?P<italic>[^\s*](?:[^*]*?[^\s*])?)\*(?![\w*])"
    r"|(?<![\w_])_(?P<italic2>[^\s_](?:[^_]*?[^\s_])?)_(?![\w_])"
    r"|~~(?P<strike>.+?)~~"
    r"|\[(?P<link>[^\]]+)\]\((?P<url>[^)\s]+)\)")


def inline(text: str, base: str = "") -> list:
    spans, position = [], 0
    def join(*styles):
        return " ".join(s for s in styles if s)
    for match in INLINE.finditer(text):
        if match.start() > position:
            spans.append((base, text[position:match.start()]))
        if match["code_text"] is not None:
            spans.append((join(base, CYAN), match["code_text"]))
        elif (inner := match["bold"] or match["bold2"]) is not None:
            spans.extend(inline(inner, join(base, BOLD)))
        elif (inner := match["italic"] or match["italic2"]) is not None:
            spans.extend(inline(inner, join(base, "italic")))
        elif match["strike"] is not None:
            spans.extend(inline(match["strike"], join(base, "strike")))
        else:
            spans.extend(inline(match["link"], base))
            if match["url"] != match["link"]:
                spans.extend([(base, " ("), (join(base, CYAN, "underline"), match["url"]), (base, ")")])
        position = match.end()
    if position < len(text):
        spans.append((base, text[position:]))
    return spans


class Markdown:
    """Render one source line at a time. Code fences are the only state."""

    def __init__(self):
        self.fence = None

    def line(self, source: str, width: int) -> list[list]:
        source = clean(source).rstrip("\n")
        stripped = source.strip()
        opening = re.match(r"^\s{0,3}(`{3,}|~{3,})", source)
        if self.fence:
            if opening and opening[1].startswith(self.fence) and stripped == opening[1]:
                self.fence = None
                return []
            return hard_wrap([(CYAN, source)], width, 4)
        if opening:
            self.fence = opening[1]
            return []
        if not stripped:
            return [[]]
        if heading := re.match(r"^(#{1,6})\s+(.*)$", stripped):
            level = len(heading[1])
            style = "bold underline" if level == 1 else BOLD if level == 2 else "bold italic" if level == 3 else "italic"
            return wrap([(style, heading[1] + " ")] + inline(heading[2], style), width)
        if re.fullmatch(r"(\*\s*){3,}|(-\s*){3,}|(_\s*){3,}", stripped):
            return [[("", "———")]]
        if quote := re.match(r"^\s*>\s?(.*)$", source):
            return wrap(inline(quote[1], GREEN), width, first=[(GREEN, "> ")], rest=[(GREEN, "> ")])
        if item := re.match(r"^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$", source):
            indent = " " * min(len(item[1]), 12)
            marker = "• " if item[2] in "-*+" else item[2] + " "
            body = item[3]
            first = [("", indent), ("" if marker == "• " else "ansibrightblue", marker)]
            if box := re.match(r"^\[([ xX])\]\s+(.*)$", body):
                first = [("", indent), ("", "☐ " if box[1] == " " else "☑ ")]
                body = box[2]
            return wrap(inline(body), width, first=first)
        if stripped.startswith("|") and stripped.endswith("|"):
            if re.fullmatch(r"[|:\-\s]+", stripped):
                return [[(DIM, truncate(stripped, width))]]
            return hard_wrap(inline(stripped), width, 0)
        return wrap(inline(source.lstrip() if len(source) - len(source.lstrip()) < 4 else source), width)


def hard_wrap(spans, width: int, indent: int) -> list[list]:
    """Break exactly at the width, keeping every space. For code and tables."""
    lines, current, used = [], [("", " " * indent)] if indent else [], indent
    for style, text in spans:
        piece = ""
        for char in text:
            size = char_width(char)
            if used + size > max(indent + 8, width):
                current.append((style, piece))
                lines.append(current)
                current, used, piece = ([("", " " * indent)] if indent else []), indent, ""
            piece += char
            used += size
        if piece:
            current.append((style, piece))
    lines.append(current)
    return lines


def markdown(text: str, width: int) -> list[list]:
    renderer, lines = Markdown(), []
    for source in text.split("\n"):
        lines.extend(renderer.line(source, width))
    while lines and not lines[-1]:
        lines.pop()
    return lines


def prefixed(lines, first, rest=None) -> list[list]:
    """Give a block of rendered lines the cell bullet and its hanging indent."""
    rest = [("", " " * line_width(first))] if rest is None else rest
    return [(list(first) if index == 0 else list(rest)) + line if line or index == 0 else [] for index, line in enumerate(lines)]


# ---------------------------------------------------------------------------
# History cells
# ---------------------------------------------------------------------------

def short_path(path: str, home: str | None = None) -> str:
    home = home if home is not None else os.environ.get("HOME", "")
    if home and (path == home or path.startswith(home.rstrip("/") + "/")):
        return "~" + path[len(home.rstrip("/")):]
    return path


def header(version: str, directory: str, width: int) -> list[list]:
    """Codex's session header: the title, then the directory under it."""
    return [[],
            [("", "  "), (CYAN, ">_ "), (BOLD, "Ivon"), (DIM, f" (v{version})")],
            [(DIM, "     " + truncate(directory, max(8, width - 5)))]]


def tips() -> list[list]:
    rows = [[], [(DIM, "  To get started, describe a task or try one of these commands:")], []]
    for name in ("/model", "/status", "/diff", "/new"):
        rows.append([("", "  " + name), (DIM, " - " + COMMANDS[name])])
    return rows


def user_cell(text: str, width: int) -> list[list]:
    """The sent prompt on a shaded band, as Codex draws user messages."""
    style = "class:user"
    body = []
    for source in clean(text).split("\n"):
        body.extend(wrap([(style, source)], width - 1, first=[(style, "  ")]))
    body[0][0] = (style + " bold " + DIM, "› ")
    lines = [[(style, "")]] + body + [[(style, "")]]
    return [line + [(style, " " * max(0, width - line_width(line)))] for line in lines]


def agent_prefix() -> list:
    return [(DIM, "• ")]


def notice(text: str, width: int, style: str = DIM) -> list[list]:
    return wrap(inline(clean(text), style), width, first=[(style, "• ")])


def error_cell(text: str, width: int) -> list[list]:
    return wrap([(RED, clean(text))], width, first=[(RED, "■ ")])


INTERRUPTED = "Conversation interrupted - tell Ivon what to do differently"


def warning_cell(text: str, width: int) -> list[list]:
    return wrap([("class:warning", clean(text))], width, first=[("class:warning", "⚠ ")])


def output_preview(text: str, width: int, limit: int = OUTPUT_PREVIEW_LINES, style: str = DIM) -> list[list]:
    """A tool's output under its cell: the first rows, then the count of the rest."""
    rows = clean(text).split("\n")
    while rows and not rows[-1].strip():
        rows.pop()
    lines = []
    for index, row in enumerate(rows[:limit]):
        lines.append([(DIM, "  └ " if index == 0 else "    "), (style, truncate(row, max(8, width - 4)))])
    if len(rows) > limit:
        lines.append([(DIM, f"    … +{len(rows) - limit} lines")])
    return lines


def shell_output(content: str) -> tuple[str, int | None]:
    """Unpack shell_run's report into what the command printed and its exit code."""
    text = content[7:] if content.startswith("error: ") else content
    code = None
    if match := re.match(r"(?:exit_code: |Process exited with code )(-?\d+|None)\n?(?:Output:\n)?", text):
        code = None if match[1] == "None" else int(match[1])
        text = text[match.end():]
    text = re.sub(r"^stdout:\n", "", text)
    text = re.sub(r"(^|\n)stderr:\n", r"\1", text)
    return text, code


def diff_lines(old: str, new: str, width: int, limit: int = DIFF_PREVIEW_LINES) -> tuple[list[list], int, int]:
    """A unified diff of two strings as Codex colours it: additions green, removals red."""
    rows, added, removed = [], 0, 0
    old_rows, new_rows = old.split("\n"), new.split("\n")
    for row in difflib.unified_diff(old_rows, new_rows, lineterm="", n=3):
        if row.startswith(("---", "+++")):
            continue
        if row.startswith("@@"):
            if rows:
                rows.append([(DIM, "    ⋮")])
            continue
        mark, body = row[:1], truncate(row[1:], max(8, width - 6))
        if mark == "+":
            added += 1
            rows.append([("", "    "), (GREEN, "+" + body)])
        elif mark == "-":
            removed += 1
            rows.append([("", "    "), (RED, "-" + body)])
        else:
            rows.append([("", "    "), (DIM, " " + body)])
    if len(rows) > limit:
        hidden = len(rows) - limit
        rows = rows[:limit] + [[(DIM, f"    … +{hidden} lines")]]
    return rows, added, removed


def patch_lines(text: str, width: int, limit: int = 400) -> list[list]:
    """Colour a git diff for /diff."""
    lines = []
    for row in clean(text).split("\n")[:limit]:
        style = (BOLD if row.startswith(("diff --git", "+++", "---")) else CYAN if row.startswith("@@") else
                 GREEN if row.startswith("+") else RED if row.startswith("-") else "")
        lines.extend(hard_wrap([(style, row)], width, 0))
    extra = len(text.split("\n")) - limit
    if extra > 0:
        lines.append([(DIM, f"… +{extra} lines")])
    return lines


EXPLORING = {"fs_read": "Read", "fs_list": "List", "fs_search": "Search"}


class ToolCell:
    """One tool call, or a run of consecutive file reads, searches and listings."""

    def __init__(self, event: dict):
        self.calls = []
        self.exploring = event["name"] in EXPLORING
        self.add(event)

    def add(self, event: dict) -> None:
        detail = event.get("input")
        self.calls.append({"id": event.get("id"), "name": event["name"],
                           "input": detail if isinstance(detail, dict) else {}, "raw": detail, "result": None})

    def accepts(self, event: dict) -> bool:
        return self.exploring and event["name"] in EXPLORING

    def finish(self, event: dict) -> bool:
        for call in self.calls:
            if call["id"] == event.get("id") and call["result"] is None:
                call["result"] = event
                return True
        return False

    @property
    def done(self) -> bool:
        return all(call["result"] is not None for call in self.calls)

    @property
    def failed(self) -> bool:
        return any(call["result"] is not None and not call["result"].get("ok") for call in self.calls)

    def bullet(self) -> tuple:
        quiet = self.exploring or self.calls[0]["name"] in ("fs_write", "fs_patch")
        return (DIM if not self.done or (quiet and not self.failed) else RED + " bold" if self.failed else GREEN + " bold", "• ")

    def lines(self, width: int, preview: int = OUTPUT_PREVIEW_LINES) -> list[list]:
        if self.exploring:
            return self.explore_lines(width)
        call = self.calls[0]
        name, detail, result = call["name"], call["input"], call["result"]
        content = (result or {}).get("content", "")
        failed = result is not None and not result.get("ok")
        if name in ("shell_run", "exec_command"):
            command = clean(str(detail.get("cmd", detail.get("command", "")))).strip()
            rows = command.split("\n")
            lines = wrap([("", rows[0])], width, first=[self.bullet(), (BOLD, "Running " if result is None else "Ran ")],
                         rest=[(DIM, "  │ ")])
            for row in rows[1:4]:
                lines.extend(wrap([("", row)], width, first=[(DIM, "  │ ")], rest=[(DIM, "  │ ")]))
            if len(rows) > 4:
                lines.append([(DIM, f"  │ … +{len(rows) - 4} lines")])
            if result is not None:
                output, code = shell_output(content)
                rows = output_preview(output, width, preview)
                if not rows:
                    rows = [[(DIM, "  └ (no output)")]]
                if failed and code not in (None, 0):
                    rows.append([(DIM, "    "), (RED, f"exit code {code}")])
                lines.extend(rows)
            return lines
        if name == "apply_patch":
            if failed:
                return [[self.bullet(), (BOLD, "Patch failed")]] + output_preview(content, width, style=RED)
            title = "Applying patch" if result is None else "Applied patch"
            return [[self.bullet(), (BOLD, title)]] + patch_lines(str(detail.get("input", "")), width, limit=12)
        if name == "update_plan" and result and not failed:
            lines = [[self.bullet(), (BOLD, "Plan updated")]]
            markers = {"completed": "✓", "in_progress": "→", "pending": "○"}
            for item in detail["plan"]:
                lines.extend(wrap([("", clean(item["step"]))], width, first=[(DIM, f"  {markers[item['status']]} ")]))
            return lines
        if name in ("fs_write", "fs_patch"):
            path = clean(str(detail.get("path", "")))
            if name == "fs_patch":
                rows, added, removed = diff_lines(str(detail.get("old_string", "")), str(detail.get("new_string", "")), width)
                verb = "Editing " if result is None else "Edited "
            else:
                body = str(detail.get("content", ""))
                rows, added, removed = diff_lines("", body.rstrip("\n"), width, limit=12)
                rows = [row for row in rows if row[-1][1] != "-"]
                removed = 0
                verb = "Writing " if result is None else "Wrote "
            lines = wrap([("", path), ("", " ("), (GREEN, f"+{added}"), ("", " "), (RED, f"-{removed}"), ("", ")")], width,
                         first=[self.bullet(), (BOLD, verb)])
            if failed:
                return lines + output_preview(content, width, style=RED)
            return lines + rows
        if name == "web_search":
            lines = wrap([("", clean(str(detail.get("query", ""))))], width,
                         first=[self.bullet(), (BOLD, "Searching the web " if result is None else "Searched the web ")])
        elif name == "web_fetch":
            lines = wrap([(CYAN, clean(str(detail.get("url", ""))))], width,
                         first=[self.bullet(), (BOLD, "Fetching " if result is None else "Fetched ")])
        elif name in ("image_view", "view_image"):
            lines = wrap([("", truncate(clean(str(detail.get("path", detail.get("source", "")))), 200))], width,
                         first=[self.bullet(), (BOLD, "Viewing image " if result is None else "Viewed image ")])
        else:
            raw = call["raw"]
            arguments = clean(raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False))
            lines = wrap([("", name), (DIM, "(" + truncate(arguments, 300) + ")")], width,
                         first=[self.bullet(), (BOLD, "Calling " if result is None else "Called ")])
            if result is not None and not failed:
                lines.extend(output_preview(content, width))
        if failed:
            lines.extend(output_preview(content, width, style=RED))
        return lines

    def explore_lines(self, width: int) -> list[list]:
        lines = [[self.bullet(), (BOLD, "Explored" if self.done else "Exploring")]]
        rows = []  # (verb, [targets], error); consecutive reads share a row, as in Codex
        for call in self.calls:
            detail, verb = call["input"], EXPLORING[call["name"]]
            target = clean(str(detail.get("path", ".")))
            if call["name"] == "fs_search":
                target = clean(str(detail.get("pattern", ""))) + (f" in {target}" if target not in ("", ".") else "")
            failed = call["result"] is not None and not call["result"].get("ok")
            error = truncate(clean(call["result"].get("content", "")).split("\n")[0], max(8, width - 6)) if failed else ""
            if verb == "Read" and rows and rows[-1][0] == "Read" and not rows[-1][2] and not error:
                if target not in rows[-1][1]:
                    rows[-1][1].append(target)
            else:
                rows.append((verb, [target], error))
        for index, (verb, targets, error) in enumerate(rows):
            prefix = [(DIM, "  └ " if index == 0 else "    "), (CYAN, verb + " ")]
            lines.extend(wrap([("", ", ".join(targets))], width, first=prefix, rest=[("", "      ")]))
            if error:
                lines.append([("", "      "), (RED, error)])
        return lines


def status_card(rows: list[tuple[str, str]], version: str, width: int) -> list[list]:
    """Codex's /status card: aligned label and value pairs under the title."""
    label_width = max(len(label) for label, _ in rows) + 3
    lines = [[("", "  "), (CYAN, ">_ "), (BOLD, "Ivon"), (DIM, f" (v{version})")], []]
    for label, value in rows:
        main, _, detail = value.partition("  (")
        line = [("", "  " + (label + ":").ljust(label_width)), ("", truncate(main, max(8, width - label_width - 2)))]
        if detail:
            line.append((DIM, "  (" + detail))
        lines.append(line)
    return lines


def shimmer(text: str, elapsed: float) -> list:
    """Codex shimmer.rs: a band of brightness sweeping across the text every two seconds."""
    padding, period, band = 10, 2.0, 5.0
    position = (elapsed % period) / period * (len(text) + padding * 2)
    spans = []
    for index, char in enumerate(text):
        distance = abs(index + padding - position)
        style = "bold" if distance < band / 2 else "" if distance < band else DIM
        spans.append((style, char))
    return spans


SHORTCUTS = [
    ("/", "Commands"), ("enter", "Send or steer current task"),
    ("tab", "Queue a follow-up"), ("/btw", "Ask separately"),
    ("!", "Shell command"), ("esc", "Interrupt"),
    ("alt+enter", "New line"), ("ctrl+c", "Clear, interrupt or quit"),
    ("↑ / ↓", "Input history"), ("ctrl+d", "Quit"),
    ("alt+,", "Less reasoning"), ("f2", "Choose model"),
    ("alt+.", "More reasoning"), ("ctrl+l", "Clear terminal"),
]


def shortcut_lines(width: int) -> list[list]:
    keys = max(text_width(key) for key, _ in SHORTCUTS) + 2
    column = keys + max(text_width(text) for _, text in SHORTCUTS) + 4
    per_row = 2 if width >= column * 2 + 2 else 1
    lines = [[(BOLD, "  Keyboard shortcuts")], []]
    for start in range(0, len(SHORTCUTS), per_row):
        line = [("", "  ")]
        for key, text in SHORTCUTS[start:start + per_row]:
            cell = [(CYAN, key.ljust(keys)), ("", text)]
            line.extend(cell + [("", " " * max(1, column - line_width(cell)))])
        lines.append(line)
    return lines + [[], [(DIM, "  ? / esc close")]]
