# AI_OWNED
"""Ivon terminal, with Python adaptations of OpenAI Codex (Apache-2.0), ported from Rust and changed by
LemonTree Media LLC. See licenses/codex/CHANGES.md.

Like Codex's inline mode, finished cells are printed into the terminal's own scrollback
and only the live part (running tool, streaming line, status, composer, popups) is redrawn.
"""
import argparse
import asyncio
from contextlib import redirect_stderr, suppress
from contextvars import copy_context
from dataclasses import replace
import json
import math
import os
import platform
import re
import sys
import threading
import time

from . import ivon_display as display
from .ivon_display import COMMANDS, DIM, compact_tokens, elapsed_compact, matching_commands
from .loop import TASK_RULES, TurnControl, agent_loop, is_prompt
from . import ivon_account
from .coding import coding_tools
from .providers import ADDRESSES, DEFAULT_PROVIDER, ON_COVER, RETRY_WAIT, TRACKER, RetryWait, Stopped, default_model, describe, model_spec, retirement, server_url
from .runtime import DockerRuntime

# The reasoning level chosen for this process. None leaves the provider's default and
# REASONING_EFFORT in charge. The notice says why a session could not have the model it asked for.
STATE = {"effort": None, "notice": None}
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


def place(provider, server) -> str:
    if server == ivon_account.SERVICE:
        server = ivon_account.gateway({})
    name = ivon_account.SERVICE if ivon_account.is_gateway(server) else provider
    return f"{name} at {server}"


def destination(provider=None) -> str:
    """Where this process's model requests go, in words."""
    provider = provider or active_provider()
    where = place(provider, ivon_account.without_login(server_url(provider)))
    account = ivon_account.active() if provider == "qwen" else ""
    return f"{where} as {account}" if account else where


def lasting(where: str) -> str:
    """A destination as a session keeps it: the address of Ivon's own service may change."""
    return where.replace(place("qwen", ivon_account.SERVICE), ivon_account.SERVICE)


def settings_now() -> dict:
    """What a session keeps so that resuming it changes nothing. A login inside the address is noted, never saved."""
    provider = active_provider()
    url = server_url(provider)
    server = ivon_account.without_login(url)
    keyed = provider == "qwen" and os.environ.get("QWEN_API_KEY", "EMPTY") not in ("", "EMPTY") and not ivon_account.is_gateway(server)
    return {"provider": provider, "model": active_model(), "effort": STATE["effort"],
            "server": ivon_account.SERVICE if ivon_account.is_service(url) else server,
            **({"server_login": True} if server != url else {}), **({"server_key": True} if keyed else {})}


def new_place(conversation) -> str | None:
    """A sentence for a conversation whose next message goes somewhere it has not run, else None."""
    ran_on, here = conversation.get("ran_on"), destination()
    ran_on = ran_on if isinstance(ran_on, str) else None
    if not conversation.get("messages") or ran_on and lasting(ran_on) == lasting(here):
        return None
    origin = f"This conversation ran on {ran_on}." if ran_on else "Ivon did not record where this conversation ran."
    return f"{origin} It now goes to {here}."


def check_saved(conversation) -> None:
    """Refuse a session file that something else has written or damaged."""
    if not isinstance(conversation, dict):
        raise ValueError("the saved session is damaged: it holds no conversation")
    messages, settings = conversation.get("messages", []), conversation.get("settings", {})
    if not isinstance(messages, list) or not all(isinstance(message, dict) for message in messages):
        raise ValueError("the saved session is damaged: its messages cannot be read")
    if not isinstance(settings, dict):
        raise ValueError("the saved session is damaged: its settings cannot be read")
    preview = conversation.get("preview")
    if preview is not None and not (isinstance(preview, dict) and type(preview.get("port")) is int and isinstance(preview.get("path"), str)):
        raise ValueError("the saved session is damaged: its site preview cannot be read")
    for name in ("provider", "model", "effort", "server"):
        value = settings.get(name)
        if value is not None and (not isinstance(value, str) or (name == "provider" and value not in ADDRESSES)
                                  or (name == "server" and not (
                                      settings.get("provider") and (value == ivon_account.SERVICE or ivon_account.server_parts(value))))):
            raise ValueError(f"the saved session is damaged: it names the {name} {value!r}")


def open_session(conversation, args) -> None:
    """Choose a native session's provider, model and server. A conversation stays where it ran until a flag moves it."""
    check_saved(conversation)
    settings, headless = dict(conversation.get("settings") or {}), args.prompt is not None
    if args.resume:
        provider = args.provider or settings.get("provider") or os.environ.get("PROVIDER") or "qwen"
        flagged = args.provider is not None or args.qwen_base_url is not None
        fallback = os.environ.get("FALLBACK_PROVIDER", "").strip().lower()
        ivon_account.check_server_flag(args.qwen_base_url, provider, fallback)
        # --provider with a hosted provider takes the address it has now. Qwen's own flag for that is --qwen-base-url.
        kept = provider == settings.get("provider") and args.qwen_base_url is None and (args.provider is None or provider == "qwen")
        known = settings.get("server") if kept else None
        if known:
            return_to(settings)
        elif headless and not flagged and conversation.get("messages"):
            raise ValueError("this session does not say where it ran; pass --provider, and --qwen-base-url for your own "
                             "Qwen server, to say where its conversation goes")
        reason = display.refusal(provider, None)
        if reason and known:
            raise ValueError(f"this session runs on {place(provider, known)}, which cannot be used: {reason} "
                             "Or pass --provider to send it elsewhere.")
        if reason and (flagged or headless):
            raise ValueError(reason)
        ivon_account.connect_for(("qwen" if reason else provider, fallback), ask=not headless)
    if args.provider and args.provider != settings.get("provider"):
        settings = {}
    apply_settings({**settings, "provider": args.provider or settings.get("provider"), "model": args.model or settings.get("model")},
                   headless=headless)


def return_to(settings) -> None:
    """Name the server a session ran on again, whatever the environment or the saved settings name now."""
    provider, server = settings["provider"], settings["server"]
    if server == ivon_account.SERVICE or (server == ivon_account.FORMER_GATEWAY and not ivon_account.is_gateway(server)):
        server = ivon_account.gateway({})
    variable, _ = ADDRESSES[provider]
    if ivon_account.is_gateway(server):  # the account signs in there
        os.environ.pop(ivon_account.key_of(variable), None)
    try:
        if ivon_account.same_server(server_url(provider), server):
            return
    except ValueError:
        pass  # an address that cannot be used is not the session's
    if settings.get("server_login"):
        raise ValueError(f"this session ran on {place(provider, server)} with a login in the address, which Ivon does not save; "
                         f"set {variable} to the whole address, or pass --provider to send it elsewhere")
    key = ivon_account.key_of(variable)
    if os.environ.get(key):
        # The key was given for another address. Qwen's default one is Ivon's service, which takes no key from the environment.
        own = provider == "qwen" and settings.get("server_key") and not os.environ.get(variable)
        if provider != "qwen" or (settings.get("server_key") and not own):
            raise ValueError(f"this session ran on {place(provider, server)}, and {key} was given for another address; "
                             f"set {variable}={server} and its key together, or pass "
                             + ("another --provider" if provider == "qwen" else f"--provider {provider} to use its address now"))
        if not own:
            os.environ.pop(key)
    os.environ[variable] = server


FILE_TOOLS = {"fs_list", "fs_read", "fs_search", "fs_write", "fs_patch", "shell_run"}
SERVER_TOOLS = {"exec_command", "write_stdin", "apply_patch"}


POLL_MS, SLICE_MS = 30000, 1000  # what an empty poll waits by default in coding.py, and how long Esc waits for it


def stoppable(tool, stopped):
    """`write_stdin` with its empty polls cut into slices, between which the user can stop the turn."""
    def execute(**arguments):
        wait, limit = arguments.get("yield_time_ms"), arguments.get("max_output_tokens")
        wait = POLL_MS if wait is None else wait
        if arguments.get("chars") or type(wait) is not int or type(limit) not in (int, type(None)):
            return tool.execute(**arguments)
        text, changed, deadline = "", set(), time.monotonic() + min(wait, 300000) / 1000
        while True:
            left = int((deadline - time.monotonic()) * 1000)
            result = tool.execute(**{**arguments, "yield_time_ms": max(250, min(left, SLICE_MS)),
                                     **({"max_output_tokens": limit - len(text) // 4} if limit else {})})
            status, _, output = result.output.partition("\nOutput:\n")
            text += output
            changed.update(result.metadata.get("changed_files", ()))
            if ("session_id" not in result.metadata or result.metadata.get("truncated") or stopped()
                    or len(text) >= (limit or 5000) * 4 or time.monotonic() >= deadline):
                break
        result.output = f"{status}\nOutput:\n{text}"
        if changed:
            result.metadata["changed_files"] = sorted(changed)[:30]
        return result
    return replace(tool, execute=execute)


def menu(names, *, native):
    """The tools Ivon offers out of `names`, on this platform and with the active model."""
    # Codex's sandbox without network blocks its own command server on Linux, where every call would hang.
    served = not native or sys.platform != "linux"
    names = set(names) - {"image_view"} - (FILE_TOOLS if served else SERVER_TOOLS)
    model = model_spec(default_model(), active_provider())
    return names if model and model.vision else names - {"view_image"}


def permissions(runtime):
    if hasattr(runtime, "project_tools"):
        return "Codex sandbox, workspace and scratch writes, no escalation"
    return "Isolated container, no escalation"


def run(runtime, prompt, args, emit=None, control=None):
    history = runtime.conversation.get("messages", [])
    nudge = args.nudge_steps or (max(1, args.max_steps * 3 // 5) if args.max_steps > 1 else None)
    runtime.conversation.update(settings=settings_now(), ran_on=lasting(destination()))
    runtime.in_turn = True
    waits = RETRY_WAIT.set(RETRY_WAIT.get() or RetryWait(lambda: runtime.stop_requested))
    try:
        native_tools = getattr(runtime, "project_tools", None)
        extra = coding_tools(runtime) if native_tools is None else native_tools
        extra = [stoppable(t, lambda: runtime.stop_requested) if t.name == "write_stdin" else t for t in extra]
        names = {t.name for t in extra}
        if native_tools is None:
            names.update({"web_search", "web_fetch"})
        return agent_loop(prompt, runtime, history=history, allow_text=True, tools=menu(names, native=native_tools is not None),
                          builtins=native_tools is None, extra_tools=extra,
                          system_prompt=TASK_RULES + "\nYou are Ivon, a terminal coding agent. "
                          f"OS: {platform.system()}. Shell: {'cmd.exe' if os.name == 'nt' else '/bin/sh'}. "
                          f"Workspace: {runtime.cwd}. Permissions: {permissions(runtime)}. "
                          "Report denied operations and their reason. Never request escalation.",
                          verbose=False, max_steps=args.max_steps, nudge_steps=nudge, control=control,
                          thinking=display.thinking_argument(active_provider(), STATE["effort"]), on_event=emit)
    finally:
        RETRY_WAIT.reset(waits)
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
        except FileNotFoundError:
            defaults = {}
        if not isinstance(defaults, dict):
            raise ValueError("invalid Ivon settings")
        defaults["PROVIDER"] = settings["provider"]
        if settings.get("model"):
            defaults["MODEL"] = settings["model"]
        else:
            defaults.pop("MODEL", None)
        write_config(defaults_file, json.dumps(defaults, indent=2) + "\n")
        write_config(config_dir() / SAVED_CHOICE, json.dumps(settings, indent=2) + "\n")
    except (ImportError, OSError, ValueError):
        pass  # No launcher config in a container, or one this must not overwrite. The session still keeps the choice.


def apply_settings(settings, *, headless=False):
    """Put a session's saved model and reasoning level into effect, within what this machine can use."""
    settings = settings or {}
    STATE["notice"] = None
    if headless:
        from .providers import DEFAULT_MODELS, resolve_model
        provider = settings.get("provider") or os.getenv("PROVIDER") or "qwen"
        if provider not in DEFAULT_MODELS:
            raise ValueError(f"unknown provider {provider!r}")
        model = resolve_model(settings.get("model") or os.getenv("MODEL") or
                              ("qwen4" if provider == "qwen" else DEFAULT_MODELS[provider]), provider)
    else:
        asked = settings.get("provider") or os.environ.get("PROVIDER"), settings.get("model") or os.environ.get("MODEL")
        provider, model = display.supported(*asked)
        if asked[0] and asked[0] != "qwen" and (reason := display.refusal(*asked)):
            STATE["notice"] = f"{reason} This session uses {model}."
    account_needed = provider == "qwen" and ivon_account.required()
    os.environ["PROVIDER"], os.environ["MODEL"] = provider, model
    if account_needed:
        if account := ivon_account.load():
            ivon_account.connect(account)
        elif not os.environ.get("QWEN_BASE_URL"):
            os.environ["QWEN_BASE_URL"] = ivon_account.gateway()
            os.environ.pop("QWEN_API_KEY", None)
    if headless and (reason := retirement(model, provider)):
        raise ValueError(reason)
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
    """--effort decides this run's reasoning level. --provider and --model must name a model this machine can use."""
    provider, model, effort = (getattr(args, name, None) for name in ("provider", "model", "effort"))
    if getattr(args, "prompt", None) is not None and (provider or model):
        from .providers import DEFAULT_MODELS
        chosen = provider or active_provider()
        if chosen not in DEFAULT_MODELS:
            raise ValueError(f"unknown provider {chosen!r}")
        chosen_model = model or (active_model() if chosen == active_provider() else
                                "qwen4" if chosen == "qwen" else DEFAULT_MODELS[chosen])
        apply_settings({"provider": chosen, "model": chosen_model}, headless=True)
    if getattr(args, "prompt", None) is None and (provider or model):
        if reason := display.refusal(provider or active_provider(), model):
            raise ValueError(reason)
    if effort:
        effort = {"off": "none", "on": "high"}.get(effort, effort)
        choices = display.effort_choices(active_provider(), active_model())
        if effort not in choices:
            switch = choices == ["none", "high"]
            names = "off, on" if switch else ", ".join("off" if level == "none" else level for level in choices)
            raise ValueError(f"{active_model()} takes these reasoning levels: {names}")
        set_effort(effort)
        if (runtime.conversation.get("settings") or {}).get("provider"):
            runtime.conversation["settings"] = settings_now()


def print_run(runtime, args):
    prompt = args.prompt if getattr(args, "prompt", None) is not None else sys.stdin.read()
    if not prompt.strip():
        raise ValueError("empty prompt")
    runtime.conversation["interactive"] = False
    apply_flags(runtime, args)
    if moved := new_place(runtime.conversation):
        print(f"ivon: {moved}", file=sys.stderr, flush=True)
    def emit(event):
        print(json.dumps(event, ensure_ascii=False), flush=True)
    result = run(runtime, prompt, args, emit if args.output_format == "stream-json" else None)
    failure = "" if result.ok else display.explain_error(
        result.error or result.answer or f"stopped without an answer ({result.stop_reason})", active_provider(), interactive=False)
    if args.output_format == "json":
        print(json.dumps({"ok": result.ok, "answer": result.answer or failure, "steps": result.steps, "stop_reason": result.stop_reason,
                          **({"error": failure} if failure and result.answer else {})}, ensure_ascii=False), flush=True)
    elif args.output_format == "text":
        if result.answer:
            print(result.answer, flush=True)
        if failure:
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
    leaving = False
    wait = None  # the turn's waits between attempts
    sides = []  # side questions still waiting for an answer
    shortcuts = False
    selected = 0
    hidden_popup = False
    picker = None
    quit_armed = 0.0
    live_cell = None  # the tool cell still running, or a run of file reads still growing
    answer = None  # the streaming answer: markdown state, unfinished line, whether anything was printed
    printed_answer = False
    history = runtime.conversation.get("messages", [])
    prompts = [m["content"] for m in history if is_prompt(m)]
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
        label, reason = busy_label, ""
        if wait and (until := wait.until) and not runtime.stop_requested:
            left = elapsed_compact(max(1, math.ceil(until - time.monotonic())))
            label = f"{'Rate limited, retrying' if wait.rate_limited and not wait.said else 'Retrying'} in {left}"
            reason = wait.said
        line = [(DIM, "• ")] + display.shimmer(label, elapsed) + [
            (DIM, f" ({elapsed_compact(int(elapsed))} • "), ("", "esc"), (DIM, " to interrupt)")]
        lines = [[], line, *(display.wrap([(DIM, reason)], columns(), first=[(DIM, "  ")], rest=[(DIM, "  ")]) if reason else [])]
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
            style = "class:selected" if mark else ""
            note = display.truncate(row.get("note", ""), max(8, columns() - width - 4))
            lines.append([(style, f"{'›' if mark else ' '} {labels[index]:<{width}}"), ("class:selected" if mark else DIM, note)])
        lines.append([])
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
        rows = [{**row, "current": row["value"] == active_provider()} for row in display.provider_choices()]
        if len(rows) == 1:
            pick_model(rows[0]["value"], back=close_picker)
            return
        open_picker("Select Provider", rows, lambda row: pick_model(row["value"], back=pick_provider), back=close_picker)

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
        if reason := display.refusal(provider, model):
            emit(display.error_cell(reason, columns()))
            return
        try:
            before, _ = destination(), server_url(provider)
        except ValueError as error:
            emit(display.error_cell(f"{error}.", columns()))
            return
        settings = {"provider": provider, "model": model, "effort": effort}
        apply_settings(settings)
        runtime.conversation["settings"] = settings_now()
        runtime.checkpoint(runtime.conversation.get("messages", []), interactive=True)
        save_choice(settings)
        if announce:
            emit(display.notice(f"Model changed to {model} {display.effort_label(provider, effort)} ({provider})", columns()))
        if destination() != before and (moved := new_place(runtime.conversation)):
            emit(display.warning_cell(moved, columns()))

    def model_command(words):
        """/model LEVEL, or /model [PROVIDER] MODEL [LEVEL]."""
        words = [word.lower() for word in words]
        level = lambda word: {"off": "none", "on": "high"}.get(word, word)
        effort = level(words.pop()) if level(words[-1]) in display.EFFORTS else None
        named = words.pop(0) if words and words[0] in display.SUPPORTED else None
        provider = named or active_provider()
        model = " ".join(words) or (active_model() if provider == active_provider() else display.default_choice(provider))
        if not named and not display.offered(provider, model):  # another provider that is ready may serve it
            provider = next((row["value"] for row in display.provider_choices() if display.offered(row["value"], model)), provider)
        if reason := display.refusal(provider, model):
            emit(display.error_cell(reason, columns()))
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
        rows = [("Model", f"{active_model()} {effort_text()}".strip()), ("Provider", destination()),
                ("Directory", display.short_path(location)), ("Permissions", permissions(runtime))]
        if active_provider() == "qwen" and (account := ivon_account.active()):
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
        during_turn = busy  # /diff may run beside a turn, which then stays in charge
        if not during_turn:
            busy, busy_label, started = True, label, time.monotonic()
            animate()
        try:
            finish(*await asyncio.to_thread(work))
        except Exception as error:  # noqa: BLE001
            emit(display.error_cell(f"{type(error).__name__}: {error}", columns()))
        if not during_turn:
            settle()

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
        runtime.conversation.pop("ran_on", None)
        runtime.checkpoint([], interactive=True)
        prompts, previous = [], 0
        emit(display.notice("Started a new chat. Earlier messages are out of the model's context.", columns()))

    def watch(stopped):
        """Give this task's requests the stop check, and show when another provider takes one."""
        waits, covered = RetryWait(stopped), set()
        loop = asyncio.get_running_loop()

        def on_cover(first, second, reason):
            text = f"{first} could not take a request ({reason}). Ivon sent it to {destination(second)}."
            if text not in covered:  # a provider that is down is asked again at every step
                covered.add(text)
                emit(display.warning_cell(text, columns()))
        RETRY_WAIT.set(waits)
        ON_COVER.set(lambda *said: loop.call_soon_threadsafe(on_cover, *said))
        return waits

    def failed(text, offer=True):
        """Show a failure, and offer the way out of the one that only a new sign-in ends. Returns whether it was that one."""
        emit(display.error_cell(display.explain_error(text, active_provider()), columns()))
        ended = text == ivon_account.ENDED
        if ended and offer and not leaving and picker is None:
            open_picker("Sign in to Ivon again?", [{"value": True, "label": "Sign in", "note": "the conversation stays as it is"},
                                                   {"value": False, "label": "Not now", "note": "ivon login does the same"}],
                        lambda row: (close_picker(), app.create_background_task(sign_in_again()) if row["value"] else None))
        return ended

    async def sign_in_again():
        nonlocal busy, busy_label, started
        busy, busy_label, started = True, "Waiting for you to sign in", time.monotonic()
        animate()
        loop, stop = asyncio.get_running_loop(), RetryWait(lambda: runtime.stop_requested)

        def say(text):
            loop.call_soon_threadsafe(emit, [[("", line)] for line in text.split("\n")])
        try:
            ivon_account.connect(await asyncio.to_thread(ivon_account.sign_in, say, sleep=stop.sleep))
            emit(display.notice("Send a message to go on with the conversation.", columns()))
            if moved := new_place(runtime.conversation):
                emit(display.warning_cell(moved, columns()))
        except asyncio.CancelledError:
            runtime.stop_requested = True
            raise
        except Stopped:
            emit(display.notice("The sign-in was canceled.", columns()))
        except (OSError, ValueError) as error:
            emit(display.error_cell(str(error), columns()))
        settle()

    async def sign_out():
        try:
            said = await asyncio.to_thread(ivon_account.sign_out)
        except OSError as error:
            emit(display.error_cell(str(error), columns()))
            return
        emit(display.notice(said or "Not signed in.", columns()))
        if said:
            leave()

    async def beside(work):
        """Run `work` in a thread that the end of the program does not wait for."""
        loop, context = asyncio.get_running_loop(), copy_context()
        done = loop.create_future()

        def settle_done(result, error):
            if not done.done():
                done.set_exception(error) if error else done.set_result(result)

        def thread():
            try:
                result, error = context.run(work), None
            except Exception as failure:  # noqa: BLE001
                result, error = None, failure
            with suppress(RuntimeError):  # the terminal has closed
                loop.call_soon_threadsafe(settle_done, result, error)
        threading.Thread(target=thread, daemon=True).start()
        return await done

    async def ask_side(task, question):
        side = {"stopped": False}
        sides.append(side)
        watch(lambda: side["stopped"])
        try:
            reply = await beside(lambda: task.send(task.task_id, "side", question))
            if side["stopped"]:
                return
            emit([[(display.BOLD, "Side answer")]] + display.markdown(reply, columns()))
        except asyncio.CancelledError:
            side["stopped"] = True
            raise
        except Exception as error:  # noqa: BLE001
            if not side["stopped"]:
                failed(describe(error), offer=not busy)
        finally:
            if side in sides:
                sides.remove(side)

    def dispatch(text):
        nonlocal shortcuts
        words = text.split()
        name = words[0].lower()
        if name not in COMMANDS:
            emit(display.error_cell(f"Unrecognized command '{words[0]}'. Type \"/\" for a list of commands.", columns()))
        elif (busy or sides) and name in display.IDLE_COMMANDS:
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
            if ivon_account.stored():
                interrupt()
            app.create_background_task(sign_out())
        else:
            leave()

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
        nonlocal answer, printed_answer, control, wait
        loop = asyncio.get_running_loop()
        wait, ended = watch(lambda: runtime.stop_requested), False
        try:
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
                ended = failed(result.error or result.answer or result.stop_reason)
            if result.ok and worked >= 30:
                emit([[(DIM, f"  Worked for {elapsed_compact(worked)}")]])
        except asyncio.CancelledError:  # the terminal is gone, and the turn must not go on unseen
            runtime.stop_requested = True
            raise
        except Exception as error:  # noqa: BLE001
            commit_cell()
            ended = failed(describe(error))
        answer, printed_answer = None, False
        settle(hold=ended)

    def settle(hold=False):
        """End a turn or a side task: leave, wait for the user after an interrupt, or send the next queued message
        unless `hold` keeps it for the user."""
        nonlocal busy, busy_label, user_interrupted, control
        stopped, by_user = runtime.stop_requested, user_interrupted
        unsent, control = control.pending if control else [], None
        busy, busy_label, user_interrupted, runtime.stop_requested = False, "Working", False, False
        if by_user:
            runtime.checkpoint(runtime.conversation.get("messages", []), interactive=True)
        if by_user or hold:
            unsent = [*unsent, *queue]
            queue.clear()
        if unsent and not leaving:  # nothing sends these by itself any more
            text = "\n".join([*unsent, composer.text] if composer.text else unsent)
            composer.document = Document(text, len(text))
            emit(display.notice("Task ended. Unsent messages returned for editing.", columns()))
        if leaving or (stopped and not by_user):
            app.exit()
        elif queue:
            submit(queue.pop(0))
        app.invalidate()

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
        if busy or sides:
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
        elif busy or sides:
            interrupt()

    def interrupt():
        nonlocal user_interrupted, busy_label
        for side in sides:  # a request on its way is left alone, and its answer is not shown
            side["stopped"] = True
        if sides:
            emit(display.notice("The side question was stopped.", columns()))
            sides.clear()
        if busy:
            user_interrupted = runtime.stop_requested = True
            busy_label = "Stopping"

    def leave():
        """Exit, once the turn in progress has stopped."""
        nonlocal leaving
        leaving = busy
        interrupt()
        if not busy:
            app.exit()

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
        elif busy or sides:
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
        elif busy or sides:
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
    def end_of_input(event):
        if busy:
            interrupt()
        else:
            leave()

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
    visible = [m for m in history if is_prompt(m) or m.get("role") == "assistant" and isinstance(m.get("content"), str)]
    if visible:
        for message in visible[-20:]:
            if message["role"] == "user":
                emit(display.user_cell(message["content"], columns() + 1))
            else:
                emit(display.prefixed(display.markdown(message["content"], columns() - 2), display.agent_prefix()))
    else:
        emit(display.tips(), gap=False)
    if STATE["notice"]:
        emit(display.warning_cell(STATE["notice"], columns()))
    unfinished, moved = runtime.conversation.get("continue"), new_place(runtime.conversation)
    if moved or (unfinished and STATE["notice"]):  # an unfinished task continues by itself only where it ran
        unfinished = False
        emit(display.warning_cell(f"{moved or ''} Nothing is sent until you send a message.".strip(), columns()))
    with redirect_stderr(Quiet()):  # the loop also logs provider output there, and the screen shows it as events
        app.run(pre_run=(lambda: submit(None)) if unfinished else None)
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
