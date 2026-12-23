# AI_OWNED
"""Ivon terminal, with Python adaptations of OpenAI Codex. See licenses/codex/CHANGES.md.

Like Codex's inline mode, finished cells are printed into the terminal's own scrollback
and only the live part (running tool, streaming line, status, composer, popups) is redrawn.
"""
import argparse
import asyncio
from contextlib import redirect_stderr
import json
import os
import platform
import re
import sys
import time

from . import ivon_display as display
from .ivon_display import COMMANDS, DIM, compact_tokens, elapsed_compact, matching_commands
from .loop import TASK_RULES, TurnControl, agent_loop
from . import ivon_account
from .coding import coding_tools
from .providers import DEFAULT_PROVIDER, TRACKER, default_model, model_spec
from .runtime import DockerRuntime

# The reasoning level chosen for this process. None leaves the provider's default and
# REASONING_EFFORT in charge.
STATE = {"effort": None}
SAVED_CHOICE = "terminal.json"


def active_provider() -> str:
    return os.getenv("PROVIDER", DEFAULT_PROVIDER).lower()


def active_model() -> str:
    """The model's catalog name when it has one, else the id being sent."""
    provider = active_provider()
    try:
        return display.model_label(provider, default_model(provider))
    except ValueError:
        return os.getenv("MODEL", "")


FILE_TOOLS = {"fs_list", "fs_read", "fs_search", "fs_write", "fs_patch", "shell_run"}
SERVER_TOOLS = {"exec_command", "write_stdin", "apply_patch"}


def permissions(runtime):
    if hasattr(runtime, "project_tools"):
        return "Codex sandbox, workspace and scratch writes, no escalation"
    return "Isolated container, no escalation"


def run(runtime, prompt, args, emit=None, control=None):
    history = runtime.conversation.get("messages", [])
    nudge = args.nudge_steps or (max(1, args.max_steps * 3 // 5) if args.max_steps > 1 else None)
    runtime.in_turn = True
    try:
        native_tools = getattr(runtime, "project_tools", None)
        extra = coding_tools(runtime) if native_tools is None else native_tools
        names = {t.name for t in extra}
        if native_tools is None:
            names.update({"web_search", "web_fetch"})
        # Codex's sandbox without network blocks its own command server on Linux, where every call would hang.
        served = native_tools is None or sys.platform != "linux"
        names.difference_update({"image_view"} | (FILE_TOOLS if served else SERVER_TOOLS))
        model = model_spec(default_model(), active_provider())
        if not model or not model.vision:
            names.discard("view_image")
        return agent_loop(prompt, runtime, history=history, allow_text=True, tools=names,
                          builtins=native_tools is None, extra_tools=extra,
                          system_prompt=TASK_RULES + "\nYou are Ivon, a terminal coding agent. "
                          f"OS: {platform.system()}. Shell: {'cmd.exe' if os.name == 'nt' else '/bin/sh'}. "
                          f"Workspace: {runtime.cwd}. Permissions: {permissions(runtime)}. "
                          "Report denied operations and their reason. Never request escalation.",
                          verbose=False, max_steps=args.max_steps, nudge_steps=nudge, control=control,
                          thinking=display.thinking_argument(active_provider(), STATE["effort"]), on_event=emit)
    finally:
        runtime.in_turn = False


def saved_choice() -> dict:
    """The provider, model and reasoning level last chosen in the terminal, from the launcher's config folder."""
    try:
        from ivon.cli import config_dir
        value = json.loads((config_dir() / SAVED_CHOICE).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (ImportError, OSError, ValueError):
        return {}


def save_choice(settings: dict) -> None:
    """Make the choice the default for later launches, where `ivon config` keeps its own."""
    try:
        from ivon.cli import config_dir, write_config
        defaults_file = config_dir() / "settings.json"
        try:
            defaults = json.loads(defaults_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            defaults = {}
        if not isinstance(defaults, dict):
            defaults = {}
        defaults["PROVIDER"] = settings["provider"]
        if settings.get("model"):
            defaults["MODEL"] = settings["model"]
        else:
            defaults.pop("MODEL", None)
        write_config(defaults_file, json.dumps(defaults, indent=2) + "\n")
        write_config(config_dir() / SAVED_CHOICE, json.dumps(settings, indent=2) + "\n")
    except (ImportError, OSError):
        pass  # The container terminal has no launcher config. The session still keeps the choice.


def apply_settings(settings, *, headless=False):
    """Put a session's saved model and reasoning level into effect, within what Ivon offers."""
    settings = settings or {}
    if headless:
        from .providers import DEFAULT_MODELS, resolve_model
        provider = settings.get("provider") or os.getenv("PROVIDER") or "qwen"
        if provider not in DEFAULT_MODELS:
            raise ValueError(f"unknown provider {provider!r}")
        model = resolve_model(settings.get("model") or os.getenv("MODEL") or
                              ("qwen4" if provider == "qwen" else DEFAULT_MODELS[provider]), provider)
    else:
        provider, model = display.supported(settings.get("provider") or os.environ.get("PROVIDER"),
                                            settings.get("model") or os.environ.get("MODEL"))
    os.environ["PROVIDER"], os.environ["MODEL"] = provider, model
    if provider == "qwen" and not os.environ.get("QWEN_BASE_URL"):
        os.environ["QWEN_BASE_URL"] = display.QWEN_URL
    effort = settings.get("effort")
    if effort is None and settings.get("thinking") is False:  # sessions saved before reasoning levels
        effort = "none"
    choices = display.effort_choices(provider, model)
    if effort not in choices:
        # A new session starts from the reasoning level last chosen in the terminal.
        saved = saved_choice()
        effort = saved.get("effort") if (saved.get("provider"), saved.get("model")) == (provider, model) else None
    set_effort(effort if effort in choices else None)


def set_effort(effort) -> None:
    if effort is not None and effort not in display.EFFORTS:
        effort = None
    STATE["effort"] = effort
    if effort and effort != "none":
        os.environ["REASONING_EFFORT"] = effort


def apply_flags(runtime, args) -> None:
    """--effort decides this run's reasoning level. --provider and --model must name an offered model."""
    provider, model, effort = (getattr(args, name, None) for name in ("provider", "model", "effort"))
    if getattr(args, "prompt", None) is not None and (provider or model):
        from .providers import DEFAULT_MODELS
        chosen = provider or active_provider()
        if chosen not in DEFAULT_MODELS:
            raise ValueError(f"unknown provider {chosen!r}")
        chosen_model = model or (active_model() if chosen == active_provider() else
                                "qwen4" if chosen == "qwen" else DEFAULT_MODELS[chosen])
        apply_settings({"provider": chosen, "model": chosen_model}, headless=True)
    if getattr(args, "prompt", None) is None and (provider or model) and display.supported(provider or active_provider(), model or active_model()) != (
            provider or active_provider(), model or active_model()):
        raise ValueError(f"Ivon supports only {display.supported_names()} for now")
    if effort:
        effort = {"off": "none", "on": "high"}.get(effort, effort)
        choices = display.effort_choices(active_provider(), active_model())
        if effort not in choices:
            switch = choices == ["none", "high"]
            names = "off, on" if switch else ", ".join("off" if level == "none" else level for level in choices)
            raise ValueError(f"{active_model()} takes these reasoning levels: {names}")
        set_effort(effort)
        settings = runtime.conversation.get("settings") or {}
        if settings.get("provider"):
            runtime.conversation["settings"] = {**settings, "provider": active_provider(), "model": active_model(), "effort": effort}


def print_run(runtime, args):
    prompt = args.prompt if getattr(args, "prompt", None) is not None else sys.stdin.read()
    if not prompt.strip():
        raise ValueError("empty prompt")
    runtime.conversation["interactive"] = False
    apply_flags(runtime, args)
    def emit(event):
        print(json.dumps(event, ensure_ascii=False), flush=True)
    result = run(runtime, prompt, args, emit if args.output_format == "stream-json" else None)
    failure = "" if result.ok else display.explain_error(
        result.error or result.answer or f"stopped without an answer ({result.stop_reason})", active_provider(), interactive=False)
    if args.output_format == "json":
        print(json.dumps({"ok": result.ok, "answer": result.answer if result.ok else failure,
                          "steps": result.steps, "stop_reason": result.stop_reason}, ensure_ascii=False), flush=True)
    elif args.output_format == "text":
        if result.ok:
            print(result.answer, flush=True)
        else:
            print(f"ivon: {failure}", file=sys.stderr, flush=True)
    return 0 if result.ok else 1


def terminal_background(timeout: float = 1.0):
    """The terminal's background as (r, g, b), asked with OSC 11. None when it does not say.

    A device-attributes request follows the colour request. Every terminal answers that
    one, so a terminal without OSC 11 costs no wait and leaves nothing in the input.
    """
    try:
        import select
        import termios
        import tty
        descriptor = sys.stdin.fileno()
        saved = termios.tcgetattr(descriptor)
    except Exception:  # noqa: BLE001 - no terminal, or a platform without termios
        return None
    try:
        tty.setcbreak(descriptor)
        sys.stdout.write("\x1b]11;?\x1b\\\x1b[c")
        sys.stdout.flush()
        data, deadline = b"", time.monotonic() + timeout
        while not re.search(rb"\x1b\[\?[\d;]*c", data):
            ready, _, _ = select.select([descriptor], [], [], max(0.0, deadline - time.monotonic()))
            if not ready:
                break
            data += os.read(descriptor, 256)
        match = re.search(rb"rgb:([0-9a-fA-F]{1,4})/([0-9a-fA-F]{1,4})/([0-9a-fA-F]{1,4})", data)
        if not match:
            return None
        return tuple(int(part, 16) * 255 // (16 ** len(part) - 1) for part in match.groups())
    except Exception:  # noqa: BLE001
        return None
    finally:
        termios.tcsetattr(descriptor, termios.TCSANOW, saved)


def palette(background) -> dict:
    """Codex's colours for this terminal: fills blended from its background, and the accent."""
    dim = "dim"
    if background is None:
        return {"dim": dim, "user": "", "composer": "", "accent": "ansicyan", "selected": "reverse bold",
                "placeholder": dim, "warning": "bold"}
    red, green, blue = background
    dark = 0.299 * red + 0.587 * green + 0.114 * blue <= 128
    def fill(amount):
        target = 255 if dark else 0
        return "bg:#" + "".join(f"{round(c + (target - c) * amount):02x}" for c in background)
    return {"dim": dim, "user": fill(0.16 if dark else 0.03), "composer": fill(0.12 if dark else 0.04),
            "accent": "#63a8f8" if dark else "#1c64c8",
            "selected": ("bg:#63a8f8" if dark else "bg:#a4cdfb") + " fg:#00002e bold",
            "placeholder": dim, "warning": "ansiyellow bold" if dark else "bold"}


def terminal(runtime, args, *, keyboard=None, screen=None):
    """Run the interactive session. `keyboard` and `screen` replace the terminal in tests."""
    from prompt_toolkit.application import Application, run_in_terminal
    from prompt_toolkit.application.current import set_app
    from prompt_toolkit.buffer import Buffer
    from prompt_toolkit.document import Document
    from prompt_toolkit.filters import Condition
    from prompt_toolkit.formatted_text import FormattedText
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import ConditionalContainer, HSplit, Layout, VSplit, Window
    from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
    from prompt_toolkit.layout.dimension import Dimension
    from prompt_toolkit.layout.processors import AfterInput, ConditionalProcessor
    from prompt_toolkit.output import create_output
    from prompt_toolkit.renderer import print_formatted_text as draw
    from prompt_toolkit.styles import Attrs, Style

    runtime.conversation["interactive"] = True
    apply_flags(runtime, args)
    native = hasattr(runtime, "project_tools")
    location = str(runtime.cwd) if native else os.getenv("IVON_PROJECT_NAME") or "/work"
    output = screen or create_output()
    colours = palette(None if keyboard is not None else terminal_background())
    if "dim" not in Attrs._fields:  # prompt_toolkit before the dim attribute
        colours.update(dim="ansibrightblack", placeholder="ansibrightblack")
    style = Style.from_dict(colours)
    app = None
    busy = False
    busy_label = "Working"
    started = 0.0
    queue = []
    control = None
    user_interrupted = False
    shortcuts = False
    selected = 0
    hidden_popup = False
    picker = None
    quit_armed = 0.0
    live_cell = None  # the tool cell still running, or a run of file reads still growing
    answer = None  # the streaming answer: markdown state, unfinished line, whether anything was printed
    printed_answer = False
    history = runtime.conversation.get("messages", [])
    prompts = [m["content"] for m in history if m.get("role") == "user" and isinstance(m.get("content"), str)]
    previous = len(prompts)
    history_draft = ""

    def columns():
        return max(24, output.get_size().columns - 1)

    def fragments(lines):
        parts = []
        for line in lines:
            parts.extend(line)
            parts.append(("", "\n"))
        return FormattedText(parts)

    def emit(lines, gap=True):
        """Print finished lines above the live area, into the terminal's scrollback."""
        lines = ([[]] if gap else []) + list(lines)
        if not lines:
            return
        text = fragments(lines)
        if app is not None and app.is_running:
            with set_app(app):
                run_in_terminal(lambda: draw(output, text, style))
        else:
            draw(output, text, style)
            output.flush()

    def settings_now():
        saved = runtime.conversation.get("settings") or {}
        return {"provider": active_provider(), "model": saved.get("model") or os.getenv("MODEL", ""), "effort": STATE["effort"]}

    def effort_text():
        return display.effort_label(active_provider(), STATE["effort"])

    def usage():
        return TRACKER.total.input_tokens + TRACKER.total.output_tokens

    def step_effort(delta):
        """Alt+, and Alt+. move one reasoning level, as in Codex."""
        provider, model = active_provider(), active_model()
        levels = display.effort_choices(provider, model)
        current = STATE["effort"] if STATE["effort"] in levels else ("high" if "high" in levels else levels[-1])
        index = levels.index(current) + delta
        if not 0 <= index < len(levels):
            edge = "lowest" if delta < 0 else "highest"
            emit(display.notice(f"Reasoning is already at the {edge} level ({display.effort_label(provider, current)}).", columns()))
            return
        change_model(provider, model, levels[index], announce=False)

    # ----- cells -------------------------------------------------------------

    def commit_cell():
        nonlocal live_cell
        if live_cell is not None:
            emit(live_cell.lines(columns()))
            live_cell = None

    def commit_answer(final=False):
        """Print the answer's finished lines. `final` also prints the line still being written."""
        nonlocal printed_answer
        if answer is None:
            return
        rows = answer["pending"].split("\n")
        answer["pending"] = "" if final else rows.pop()
        if final and rows and not rows[-1]:
            rows.pop()
        lines = []
        for row in rows:
            lines.extend(answer["markdown"].line(row, columns() - 2))
        if not answer["started"]:
            while lines and not lines[0]:
                lines.pop(0)
        if not lines:
            return
        prefix = display.agent_prefix() if not answer["started"] else [("", "  ")]
        emit(display.prefixed(lines, prefix, [("", "  ")]), gap=not answer["started"])
        answer["started"] = printed_answer = True

    def on_event(event):
        nonlocal live_cell, answer, printed_answer
        kind = event["type"]
        if kind == "steer":
            commit_cell()
            answer, printed_answer = None, False
            for text in event["messages"]:
                emit(display.user_cell(text, columns() + 1))
        elif kind == "tool_use":
            commit_answer(final=True)
            answer = None
            if live_cell is not None and live_cell.accepts(event):
                live_cell.add(event)
            else:
                commit_cell()
                live_cell = display.ToolCell(event)
        elif kind == "tool_result":
            if live_cell is not None and live_cell.finish(event) and not live_cell.exploring:
                commit_cell()
        elif kind == "text":
            commit_cell()
            if answer is None:
                answer = {"markdown": display.Markdown(), "pending": "", "started": False}
            answer["pending"] += event["delta"]
            if "\n" in answer["pending"]:
                commit_answer()
        app.invalidate()

    def live_text():
        lines = []
        if live_cell is not None:
            lines = [[]] + live_cell.lines(columns())[-12:]
        elif answer is not None and answer["pending"]:
            prefix = display.agent_prefix() if not answer["started"] else [("", "  ")]
            body = display.wrap(display.inline(display.clean(answer["pending"])), columns() - 2)[-6:]
            lines = ([] if answer["started"] else [[]]) + display.prefixed(body, prefix, [("", "  ")])
        return fragments(lines)[:-1] if lines else []

    def status_text():
        elapsed = time.monotonic() - started
        line = [(DIM, "• ")] + display.shimmer(busy_label, elapsed) + [
            (DIM, f" ({elapsed_compact(int(elapsed))} • "), ("", "esc"), (DIM, " to interrupt)")]
        lines = [[], line]
        if control and control.pending:
            lines.append([(DIM, "  Waiting to steer the current task")])
        if queue:
            lines.extend([[], [(DIM, "• Queued follow-up inputs")]])
            for item in queue[:3]:
                lines.append([(DIM, "  ↳ "), (DIM + " italic", display.truncate(item.split("\n")[0], columns() - 4))])
            if len(queue) > 3:
                lines.append([(DIM, f"    … +{len(queue) - 3} more")])
        return fragments(lines)[:-1]

    # ----- popups ------------------------------------------------------------

    def choices():
        return [] if picker or hidden_popup else matching_commands(composer.text)

    def command_rows():
        names = choices()
        width = max(len(name) for name in names) + 2
        lines = []
        for index, name in enumerate(names):
            mark = index == selected
            lines.append([("class:selected" if mark else "", f"{'›' if mark else ' '} {name:<{width}}"),
                          ("class:selected" if mark else DIM, display.truncate(COMMANDS[name], columns() - width - 4))])
        return fragments(lines)[:-1]

    def picker_text():
        rows = picker["rows"]
        lines = [[(display.BOLD, "  " + picker["title"])]]
        if picker.get("subtitle"):
            lines.append([(DIM, "  " + display.truncate(picker["subtitle"], columns() - 2))])
        lines.append([])
        labels = []
        for number, row in enumerate(rows, 1):
            marker = " (current)" if row.get("current") else " (default)" if row.get("default") else ""
            labels.append(f"{number}. {row['label']}{marker}")
        width = max(len(label) for label in labels) + 2
        first = max(0, min(picker["index"] - 4, len(rows) - display.MAX_POPUP_ROWS))
        for index in range(first, min(len(rows), first + display.MAX_POPUP_ROWS)):
            row, mark = rows[index], index == picker["index"]
            style = "class:selected" if mark else DIM if row.get("disabled") else ""
            note = display.truncate(row.get("note", ""), max(8, columns() - width - 4))
            lines.append([(style, f"{'›' if mark else ' '} {labels[index]:<{width}}"), ("class:selected" if mark else DIM, note)])
        lines.append([])
        if picker.get("message"):
            lines.append([(display.RED, "  " + display.truncate(picker["message"], columns() - 2))])
        lines.append([(DIM, "  " + picker["hint"])])
        return fragments(lines)[:-1]

    def open_picker(title, rows, on_select, *, subtitle="", hint="enter select · esc back", back=None):
        nonlocal picker, shortcuts
        shortcuts = False
        start = next((i for i, row in enumerate(rows) if row.get("current")), None)
        if start is None:
            start = next((i for i, row in enumerate(rows) if row.get("default")), 0)
        picker = {"title": title, "subtitle": subtitle, "rows": rows, "index": start, "on_select": on_select,
                  "hint": hint, "back": back}
        app.layout.focus(picker_window)

    def close_picker():
        nonlocal picker
        picker = None
        app.layout.focus(composer_window)

    def pick_provider():
        """Open the model flow at the first step that has a choice to make."""
        rows = [{**row, "current": row["value"] == active_provider(), "disabled": not row["ready"]}
                for row in display.provider_choices()]
        if len(rows) == 1:
            pick_model(rows[0]["value"], back=close_picker)
            return
        def chosen(row):
            if not row["ready"]:
                picker["message"] = f"{display.key_name(row['value'])} is not set. Export it and start Ivon again to use {row['value']}."
                return
            pick_model(row["value"], back=pick_provider)
        open_picker("Select Provider", rows, chosen, back=close_picker)

    def pick_model(provider, back):
        current = active_model() if provider == active_provider() else None
        rows = [{**row, "current": row["value"] == current} for row in display.model_choices(provider)]
        if len(rows) == 1:
            pick_effort(provider, rows[0]["value"], back=back)
            return
        open_picker(f"Select Model for {provider}", rows,
                    lambda row: pick_effort(provider, row["value"], back=lambda: pick_model(provider, back)), back=back)

    def pick_effort(provider, model, back=None):
        levels = display.effort_choices(provider, model)
        same = provider == active_provider() and model == active_model()
        switch = levels == ["none", "high"] and provider in display.BACKENDS and display.BACKENDS[provider].reasoning_style == "chat_template"
        rows = []
        for level in levels:
            label, note = display.EFFORTS[level]
            if switch and level == "high":
                label, note = "On", "Reasons before it answers"
            rows.append({"value": level, "label": label, "note": note, "current": same and STATE["effort"] == level})
        if not any(row["current"] for row in rows):
            fallback = "high" if "high" in levels else levels[-1]
            for row in rows:
                row["default"] = row["value"] == fallback
        def chosen(row):
            close_picker()
            change_model(provider, model, row["value"])
        open_picker(f"Select Reasoning Level for {model}", rows, chosen, back=back or close_picker)

    def change_model(provider, model, effort, announce=True):
        settings = {"provider": provider, "model": model, "effort": effort}
        apply_settings(settings)
        runtime.conversation["settings"] = settings
        runtime.checkpoint(runtime.conversation.get("messages", []), interactive=True)
        save_choice(settings)
        if announce:
            emit(display.notice(f"Model changed to {model} {display.effort_label(provider, effort)} ({provider})", columns()))

    def model_command(words):
        """/model LEVEL, or /model [PROVIDER] MODEL [LEVEL]."""
        words = [word.lower() for word in words]
        level = lambda word: {"off": "none", "on": "high"}.get(word, word)
        effort = level(words.pop()) if level(words[-1]) in display.EFFORTS else None
        provider = words.pop(0) if words and words[0] in display.SUPPORTED else active_provider()
        model = words[0] if words else active_model()
        if len(words) > 1 or display.supported(provider, model) != (provider, model):
            emit(display.error_cell(f"Ivon supports only {display.supported_names()} for now.", columns()))
        elif effort is None:
            pick_effort(provider, model)
        elif effort not in display.effort_choices(provider, model):
            names = ", ".join(display.effort_label(provider, name).replace("thinking ", "") for name in display.effort_choices(provider, model))
            emit(display.error_cell(f"{model} takes these reasoning levels: {names}.", columns()))
        else:
            change_model(provider, model, effort)

    # ----- commands ----------------------------------------------------------

    def show_status():
        saved = runtime.conversation.get("settings") or {}
        total = TRACKER.total
        rows = [("Model", f"{active_model()} {effort_text()}".strip()), ("Provider", active_provider()),
                ("Directory", display.short_path(location)), ("Permissions", permissions(runtime))]
        if account := ivon_account.active():
            rows.insert(2, ("Account", account))
        if directory := getattr(runtime, "directory", None):
            rows.append(("Session", directory.name))
        rows.append(("Token usage", f"{compact_tokens(usage())} total  ({compact_tokens(total.input_tokens)} input + "
                                    f"{compact_tokens(total.output_tokens)} output)"))
        if saved.get("provider"):
            rows.append(("Default", "this choice is saved for later launches"))
        emit(display.status_card(rows, args.version, columns()))

    def shell(command):
        """Run a command with the session's shell tool. Returns (ok, text)."""
        tool = next((t for t in getattr(runtime, "project_tools", None) or () if t.name == "shell_run"), None)
        if tool is not None:
            result = tool.execute(command=command, timeout_s=120)
            return result.ok, display.shell_output(result.to_model_output())[0]
        result = runtime.run(command, timeout_s=120)
        return result.ok, (result.stdout + result.stderr).rstrip()

    async def side_task(label, work, finish):
        nonlocal busy, busy_label, started
        busy, busy_label, started = True, label, time.monotonic()
        animate()
        try:
            finish(*await asyncio.to_thread(work))
        except Exception as error:  # noqa: BLE001
            emit(display.error_cell(f"{type(error).__name__}: {error}", columns()))
        finally:
            busy, busy_label = False, "Working"
            next_turn()
            app.invalidate()

    def show_diff():
        command = ("export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1; git rev-parse --is-inside-work-tree >/dev/null 2>&1 || { echo 'not a git repository'; exit 3; }; "
                   "git --no-pager diff --no-color --no-ext-diff HEAD 2>/dev/null || git --no-pager diff --no-color --no-ext-diff; "
                   "git ls-files --others --exclude-standard 2>/dev/null | sed 's/^/untracked: /'")
        def finish(ok, text):
            if not text.strip():
                emit(display.notice("No changes detected.", columns()))
            elif not ok and "not a git repository" in text:
                emit(display.notice("`/diff` needs a git repository.", columns()))
            else:
                emit([[(display.BOLD, "/diff")], []] + display.patch_lines(text, columns()))
        app.create_background_task(side_task("Reading the diff", lambda: shell(command), finish))

    def run_shell(command):
        cell = display.ToolCell({"type": "tool_use", "id": "user", "name": "shell_run", "input": {"command": command}})
        def finish(ok, text):
            cell.finish({"id": "user", "ok": ok, "content": text})
            lines = cell.lines(columns(), preview=50)
            emit([[(DIM, "• "), (display.BOLD, "You ran "), *lines[0][2:]]] + lines[1:])
        app.create_background_task(side_task("Running", lambda: shell(command), finish))

    def new_chat():
        nonlocal prompts, previous
        runtime.conversation["messages"] = []
        runtime.checkpoint([], interactive=True)
        prompts, previous = [], 0
        emit(display.notice("Started a new chat. Earlier messages are out of the model's context.", columns()))

    async def ask_side(task, question):
        try:
            reply = await asyncio.to_thread(task.send, task.task_id, "side", question)
            emit([[(display.BOLD, "Side answer")]] + display.markdown(reply, columns()))
        except Exception as error:  # noqa: BLE001
            emit(display.error_cell(display.explain_error(str(error), active_provider()), columns()))

    def dispatch(text):
        nonlocal shortcuts
        words = text.split()
        name = words[0].lower()
        if name not in COMMANDS:
            emit(display.error_cell(f"Unrecognized command '{words[0]}'. Type \"/\" for a list of commands.", columns()))
        elif busy and name in display.IDLE_COMMANDS:
            emit(display.error_cell(f"'{name}' is disabled while a task is in progress.", columns()))
        elif name in ("/model", "/settings"):
            model_command(words[1:]) if words[1:] else pick_provider()
        elif name in ("/btw", "/side"):
            if len(words) == 1:
                emit(display.notice(f"Type a question after {name}.", columns()))
            else:
                emit(display.user_cell(text, columns() + 1))
                task = control or TurnControl(runtime.conversation.get("messages", []))
                app.create_background_task(ask_side(task, text.split(maxsplit=1)[1]))
        elif name == "/status":
            show_status()
        elif name == "/diff":
            show_diff()
        elif name == "/new":
            new_chat()
        elif name == "/help":
            shortcuts = not shortcuts
        elif name == "/logout":
            signed_out = ivon_account.forget()
            emit(display.notice("Signed out. Run ivon login to sign in again." if signed_out else "Not signed in.", columns()))
            if signed_out:
                app.exit()
        else:
            app.exit()

    # ----- turns -------------------------------------------------------------

    class Quiet:
        def write(self, text):
            return len(text)
        def flush(self):
            pass

    def animate():
        async def tick():
            while busy:
                app.invalidate()
                await asyncio.sleep(0.1)
        app.create_background_task(tick())

    async def respond(prompt):
        nonlocal busy, user_interrupted, answer, printed_answer, control
        loop = asyncio.get_running_loop()
        try:
            # The loop also logs provider output to stderr. The TUI renders structured events.
            with redirect_stderr(Quiet()):
                result = await asyncio.to_thread(run, runtime, prompt, args,
                                                 lambda event: loop.call_soon_threadsafe(on_event, event), control)
            await asyncio.sleep(0)  # let the last streamed events land before closing the turn
            commit_cell()
            commit_answer(final=True)
            worked = int(time.monotonic() - started)
            if result.stop_reason == "interrupted" or (runtime.stop_requested and user_interrupted):
                emit(display.wrap([(DIM, display.INTERRUPTED)], columns(), first=[(DIM, "■ ")]))
            elif result.ok and not printed_answer:
                emit(display.prefixed(display.markdown(result.answer, columns() - 2), display.agent_prefix()))
            elif result.stop_reason == "max_steps":
                emit(display.error_cell(f"Stopped after {result.steps} steps without an answer. Send a message to continue.", columns()))
            elif not result.ok:
                emit(display.error_cell(display.explain_error(result.error or result.answer or result.stop_reason,
                                                              active_provider()), columns()))
            if result.ok and worked >= 30:
                emit([[(DIM, f"  Worked for {elapsed_compact(worked)}")]])
        except Exception as error:  # noqa: BLE001
            commit_cell()
            emit(display.error_cell(display.explain_error(f"{type(error).__name__}: {error}", active_provider()), columns()))
        finally:
            answer, printed_answer = None, False
            control.close()
            unsent = control.pending
            control = None
            if runtime.stop_requested:
                if user_interrupted:
                    runtime.checkpoint(runtime.conversation.get("messages", []), interactive=True)
                    unsent.extend(queue)
                    queue.clear()
                else:
                    app.exit()
            if unsent:
                text = "\n".join([*unsent, composer.text] if composer.text else unsent)
                composer.document = Document(text, len(text))
                emit(display.notice("Task ended. Unsent messages returned for editing.", columns()))
            user_interrupted = False
            runtime.stop_requested = False
            busy = False
            next_turn()
            app.invalidate()

    def next_turn():
        if queue and not busy:
            submit(queue.pop(0))

    def submit(prompt):
        nonlocal busy, busy_label, started, previous, control
        control = TurnControl(runtime.conversation.get("messages", []))
        busy, busy_label, started = True, "Working", time.monotonic()
        if prompt is not None:
            prompts.append(prompt)
            previous = len(prompts)
            emit(display.user_cell(prompt, columns() + 1))
        animate()
        app.create_background_task(respond(prompt))

    # ----- keys --------------------------------------------------------------

    keys = KeyBindings()
    in_picker = Condition(lambda: picker is not None)
    in_composer = Condition(lambda: picker is None)
    popup = Condition(lambda: bool(choices()))

    @keys.add("enter", filter=in_composer)
    def send(event, *, later=False):
        nonlocal shortcuts, previous
        names = choices()
        text = names[min(selected, len(names) - 1)] if names else composer.text.strip()
        if not text:
            return
        shortcuts = False
        composer.reset()
        if text.startswith("/") and (names or text.split()[0].lower() in COMMANDS or "/" not in text[1:].split()[0]):
            dispatch(text)
        elif text.startswith("!") and text[1:].strip():
            if busy:
                emit(display.error_cell("Shell commands are disabled while a task is in progress.", columns()))
            else:
                run_shell(text[1:].strip())
        elif control and not later:
            try:
                control.send(control.task_id, "steer", text)
                prompts.append(text)
                previous = len(prompts)
            except ValueError as error:
                composer.document = Document(text, len(text))
                emit(display.notice(str(error), columns()))
        elif busy:
            queue.append(text)
        else:
            submit(text)

    @keys.add("escape", "enter", filter=in_composer)
    @keys.add("c-j", filter=in_composer)
    def newline(event):
        composer.insert_text("\n")

    @keys.add("?", filter=Condition(lambda: picker is None and not composer.text))
    def toggle_shortcuts(event):
        nonlocal shortcuts
        shortcuts = not shortcuts

    @keys.add("up", filter=popup, eager=True)
    @keys.add("down", filter=popup, eager=True)
    def select_command(event):
        nonlocal selected
        delta = -1 if event.key_sequence[0].key == "up" else 1
        selected = (selected + delta) % len(choices())

    @keys.add("tab", filter=Condition(lambda: picker is None and not choices() and bool(composer.text.strip())))
    def queue_key(event):
        send(event, later=True)

    @keys.add("escape", ",", filter=in_composer)
    @keys.add("escape", ".", filter=in_composer)
    @keys.add("s-down", filter=in_composer)
    @keys.add("s-up", filter=in_composer)
    def effort_key(event):
        if busy:
            emit(display.error_cell("Reasoning cannot change while a task is in progress.", columns()))
        else:
            step_effort(-1 if event.key_sequence[-1].key in (",", "s-down") else 1)

    @keys.add("tab", filter=popup)
    def complete_command(event):
        names = choices()
        name = names[min(selected, len(names) - 1)] + " "
        composer.document = Document(name, len(name))

    @keys.add("up", filter=in_picker)
    @keys.add("down", filter=in_picker)
    @keys.add("c-p", filter=in_picker)
    @keys.add("c-n", filter=in_picker)
    def move(event):
        delta = -1 if event.key_sequence[0].key in ("up", "c-p") else 1
        picker["index"] = (picker["index"] + delta) % len(picker["rows"])
        picker.pop("message", None)

    @keys.add("enter", filter=in_picker)
    def confirm(event):
        picker["on_select"](picker["rows"][picker["index"]])

    @keys.add("<any>", filter=in_picker)
    def number(event):
        key = event.key_sequence[0].data
        if key.isdigit() and 0 < int(key) <= len(picker["rows"]):
            picker["index"] = int(key) - 1
            picker["on_select"](picker["rows"][picker["index"]])

    @keys.add("escape", filter=in_picker, eager=True)
    def back(event):
        (picker["back"] or close_picker)()

    @keys.add("escape", filter=in_composer)
    def escape(event):
        nonlocal hidden_popup, shortcuts
        if choices():
            hidden_popup = True
        elif shortcuts:
            shortcuts = False
        elif busy:
            interrupt()

    def interrupt():
        nonlocal user_interrupted, busy_label
        user_interrupted = True
        runtime.stop_requested = True
        busy_label = "Stopping"

    @keys.add("up", filter=Condition(lambda: picker is None and not choices() and composer.document.cursor_position_row == 0))
    def older(event):
        nonlocal previous, history_draft
        if previous == len(prompts):
            history_draft = composer.text
        if previous > 0:
            previous -= 1
            composer.document = Document(prompts[previous], len(prompts[previous]))

    @keys.add("down", filter=Condition(lambda: picker is None and not choices() and previous < len(prompts)
                                       and composer.document.cursor_position_row == composer.document.line_count - 1))
    def newer(event):
        nonlocal previous
        previous += 1
        value = prompts[previous] if previous < len(prompts) else history_draft
        composer.document = Document(value, len(value))

    @keys.add("f2")
    def model_key(event):
        if picker:
            close_picker()
        elif busy:
            emit(display.error_cell("'/model' is disabled while a task is in progress.", columns()))
        else:
            pick_provider()

    @keys.add("c-l", filter=Condition(lambda: not busy))
    def clear_screen(event):
        app.renderer.clear()

    @keys.add("c-c")
    def cancel(event):
        nonlocal quit_armed, shortcuts
        if picker:
            close_picker()
        elif busy:
            interrupt()
        elif composer.text:
            composer.reset()
            quit_armed, shortcuts = time.monotonic(), False
            async def disarm():
                await asyncio.sleep(1.0)
                app.invalidate()
            app.create_background_task(disarm())
        else:
            app.exit()

    @keys.add("c-d", filter=Condition(lambda: picker is None and not composer.text))
    def leave(event):
        if busy:
            interrupt()
        else:
            app.exit()

    # ----- layout ------------------------------------------------------------

    def draft_changed(_):
        nonlocal selected, hidden_popup, quit_armed
        selected, hidden_popup, quit_armed = 0, False, 0.0

    def footer():
        """Codex's two footer rows: the status line, then the hint with usage on the right."""
        status = f"  {active_model()} {effort_text()}".rstrip() + f" · {display.short_path(location)}"
        right = f"{compact_tokens(usage())} used"
        if time.monotonic() - quit_armed < 1.0:
            left = [("bold", "  ctrl+c"), (DIM, " again to quit")]
        elif composer.text.startswith("!"):
            left, right = [(DIM, "  ")], "Shell mode"
        elif busy and composer.text:
            left = [("bold", "  enter"), (DIM, " to steer · "), ("bold", "tab"), (DIM, " to queue")]
        elif composer.text:
            left = [("", "  ")]
        else:
            left = [("bold", "  ?"), (DIM, " for shortcuts")]
        room = columns() - display.line_width(left) - display.text_width(right)
        tail = [("", " " * room), ("ansibrightred" if right == "Shell mode" else DIM, right)] if room >= 2 else []
        return [(DIM, display.truncate(status, columns())), ("", "\n")] + left + tail

    composer = Buffer(multiline=True, on_text_changed=draft_changed)
    placeholder = ConditionalProcessor(AfterInput("Ask Ivon to do anything", style="class:placeholder"),
                                       Condition(lambda: not composer.text))
    composer_window = Window(BufferControl(composer, input_processors=[placeholder]), wrap_lines=True,
                             height=Dimension(min=1, max=10), dont_extend_height=True, style="class:composer")
    def prompt_mark():
        return [("ansibrightred bold", "! ")] if composer.text.startswith("!") else [("bold", "› ")]
    composer_band = HSplit([
        Window(height=1, style="class:composer"),
        VSplit([Window(FormattedTextControl(prompt_mark), width=2, style="class:composer"), composer_window]),
        Window(height=1, style="class:composer")])
    picker_window = Window(FormattedTextControl(lambda: picker_text() if picker else [], focusable=True, show_cursor=False),
                           dont_extend_height=True)
    body = HSplit([
        ConditionalContainer(Window(FormattedTextControl(live_text), dont_extend_height=True),
                             Condition(lambda: bool(live_text()))),
        ConditionalContainer(Window(FormattedTextControl(status_text), dont_extend_height=True), Condition(lambda: busy)),
        Window(height=1),
        ConditionalContainer(composer_band, in_composer),
        ConditionalContainer(picker_window, in_picker),
        ConditionalContainer(Window(FormattedTextControl(command_rows), dont_extend_height=True), popup),
        ConditionalContainer(Window(FormattedTextControl(lambda: fragments(display.shortcut_lines(columns()))[:-1]),
                                    dont_extend_height=True),
                             Condition(lambda: shortcuts and picker is None and not choices())),
        ConditionalContainer(Window(FormattedTextControl(footer), height=2),
                             Condition(lambda: picker is None and not choices() and not shortcuts)),
    ])
    app = Application(layout=Layout(body, focused_element=composer_window), key_bindings=keys, full_screen=False,
                      erase_when_done=True, style=style, output=output, input=keyboard, mouse_support=False)
    app.ttimeoutlen = 0.05  # a lone Esc should interrupt at once
    app.timeoutlen = 0.05

    emit(display.header(args.version, display.short_path(location), columns()), gap=False)
    visible = [m for m in history if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)]
    if visible:
        for message in visible[-20:]:
            if message["role"] == "user":
                emit(display.user_cell(message["content"], columns() + 1))
            else:
                emit(display.prefixed(display.markdown(message["content"], columns() - 2), display.agent_prefix()))
    else:
        emit(display.tips(), gap=False)
    if not display.provider_ready(active_provider()):
        emit(display.warning_cell(f"{display.key_name(active_provider())} is not set, so {active_provider()} cannot answer. "
                                  "Run /model to choose a provider that is ready.", columns()))
    app.run(pre_run=(lambda: submit(None)) if runtime.conversation.get("continue") else None)
    total = TRACKER.total
    if usage():
        emit([[(DIM, f"Token usage: total={usage():,} input={total.input_tokens:,} output={total.output_tokens:,}")]], gap=False)
    return 0


def main(argv):
    parser = argparse.ArgumentParser(prog="ivon")
    parser.add_argument("--ivon-version", dest="version", required=True)
    parser.add_argument("--print", action="store_true")
    parser.add_argument("--output-format", choices=("text", "json", "stream-json"), default="text")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--nudge-steps", type=int)
    args = parser.parse_args(argv)
    if args.max_steps < 1 or (args.nudge_steps is not None and not 0 < args.nudge_steps < args.max_steps):
        parser.error("nudge must be positive and below the positive step limit")
    try:
        with DockerRuntime() as runtime:
            apply_settings(runtime.conversation.get("settings", {}))
            runtime.install_signal_handlers()
            return print_run(runtime, args) if args.print else terminal(runtime, args)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError) as error:
        print(f"ivon: {error}", file=sys.stderr)
        return 1
