# AI_OWNED
"""Ivon terminal, with Python adaptations of OpenAI Codex. See licenses/codex/CHANGES.md."""
import argparse
import asyncio
from contextlib import redirect_stderr
import json
import os
import sys
import time

from .ivon_display import COMMANDS, compact_tokens, elapsed_compact, matching_commands
from .loop import SYSTEM_PROMPT, agent_loop
from .providers import DEFAULT_MODELS, DEFAULT_PROVIDER, TRACKER, default_model
from .runtime import DockerRuntime
from .tools import BUILTIN_TOOLS


def run(runtime, prompt, args, emit=None):
    history = runtime.conversation.get("messages", [])
    settings = runtime.conversation.get("settings", {})
    nudge = args.nudge_steps or (max(1, args.max_steps * 3 // 5) if args.max_steps > 1 else None)
    runtime.in_turn = True
    try:
        native_tools = getattr(runtime, "project_tools", None)
        return agent_loop(prompt, runtime, history=history,
                          tools=None if native_tools is not None else [t for t in BUILTIN_TOOLS if t != "mount_volume"],
                          builtins=native_tools is None, extra_tools=native_tools or (),
                          system_prompt=SYSTEM_PROMPT + "\nYou are Ivon, a terminal coding agent. "
                          f"Your working directory is {runtime.cwd}. Relative paths and shell commands start there.",
                          verbose=False, max_steps=args.max_steps, nudge_steps=nudge,
                          thinking=settings.get("thinking"), on_event=emit)
    finally:
        runtime.in_turn = False


def apply_settings(settings):
    if provider := settings.get("provider"):
        os.environ["PROVIDER"] = provider
        if settings.get("model"):
            os.environ["MODEL"] = settings["model"]
        else:
            os.environ.pop("MODEL", None)


def print_run(runtime, args):
    prompt = args.prompt if getattr(args, "prompt", None) is not None else sys.stdin.read()
    if not prompt.strip():
        raise ValueError("empty prompt")
    runtime.conversation["interactive"] = False
    def emit(event):
        print(json.dumps(event, ensure_ascii=False), flush=True)
    result = run(runtime, prompt, args, emit if args.output_format == "stream-json" else None)
    if args.output_format == "json":
        print(json.dumps({"ok": result.ok, "answer": result.answer or result.error,
                          "steps": result.steps, "stop_reason": result.stop_reason}, ensure_ascii=False))
    elif args.output_format == "text":
        print(result.answer or result.error, file=sys.stdout if result.ok else sys.stderr)
    return 0 if result.ok else 1


def terminal(runtime, args):
    from prompt_toolkit.application import Application
    from prompt_toolkit.document import Document
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import ConditionalContainer, HSplit, Layout, VSplit, Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.filters import Condition
    from prompt_toolkit.styles import Style
    from prompt_toolkit.widgets import Button, Checkbox, Frame, Label, RadioList, TextArea
    from prompt_toolkit.layout.dimension import Dimension

    runtime.conversation["interactive"] = True
    history = runtime.conversation.get("messages", [])
    scope = "Trusted folder" if runtime.cwd != runtime.root else "Isolated container"
    location = os.getenv("IVON_PROJECT_NAME") or "/work"
    if hasattr(runtime, "project_tools"):
        scope, location = "Trusted folder", str(runtime.cwd)
    keys = KeyBindings()
    transcript = TextArea(read_only=True, focusable=False, wrap_lines=True)
    composer = TextArea(prompt="› ", multiline=True, height=Dimension(min=1, max=4, preferred=2), wrap_lines=True, style="class:composer")
    busy = False
    queued = None
    user_interrupted = False
    editing = False
    started = 0.0
    prompts = [m["content"] for m in history if m.get("role") == "user" and isinstance(m.get("content"), str)]
    previous = len(prompts)
    history_draft = ""
    app = None
    shortcuts = False
    selected = 0
    hidden_popup = False

    def append(value):
        # Tool and model output are terminal text, including when the response contains control bytes.
        value = "".join(c for c in value if c in "\n\t" or c.isprintable())
        content = (transcript.text + value)[-120000:]
        transcript.buffer.set_document(Document(content, len(content)), bypass_readonly=True)

    for message in history[-40:]:
        role, content = message.get("role"), message.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            append(("\n› " if role == "user" else "\n• ") + content + "\n")

    def usage():
        return compact_tokens(TRACKER.total.input_tokens + TRACKER.total.output_tokens)

    def status():
        return [("class:accent", "  >_ "), ("bold", "Ivon"), ("class:muted", " (v" + args.version + ")\n"),
                ("class:muted", f"     {location}  ·  {scope}  ·  {default_model()}")]

    def footer():
        if editing:
            return "  Tab / Shift-Tab move  ·  Space select  ·  Esc back"
        if choices():
            return "  ↑↓ select  ·  Enter confirm  ·  Tab complete  ·  Esc back"
        return f"  ? for shortcuts  ·  / commands  ·  F2 settings     {usage()} session tokens"

    def activity():
        value = f"• Working ({elapsed_compact(int(time.monotonic() - started))} • esc to interrupt)"
        if queued:
            value += "\n• Queued follow-up inputs\n  ↳ " + queued.splitlines()[0]
        return value

    def choices():
        return [] if busy or editing or hidden_popup else matching_commands(composer.text)

    def command_rows():
        spans = []
        for index, name in enumerate(choices()):
            if index:
                spans.append(("", "\n"))
            style = "reverse" if index == selected else ""
            spans.append((style, f"  {'›' if index == selected else ' '} {name:<10} {COMMANDS[name]}"))
        return spans

    def draft_changed(_):
        nonlocal selected, hidden_popup
        selected, hidden_popup = 0, False
    composer.buffer.on_text_changed += draft_changed

    def close_settings():
        nonlocal editing
        editing = False
        app.layout.focus(composer)

    def save_settings():
        settings = {"provider": provider.current_value, "model": model.text.strip(), "thinking": thinking.checked}
        apply_settings(settings)
        runtime.conversation["settings"] = settings
        runtime.checkpoint(runtime.conversation.get("messages", []), interactive=True)
        close_settings()

    provider = RadioList([(p, p) for p in DEFAULT_MODELS])
    model = TextArea(height=1, multiline=False)
    thinking = Checkbox(text="Enable thinking")
    panel = Frame(HSplit([Label("Provider"), provider, Label("Model ID (blank uses the provider default)"),
                          model, thinking, VSplit([Button("Save", save_settings), Button("Cancel", close_settings)])]),
                  title="Session settings")

    def open_settings():
        nonlocal editing
        if busy:
            return
        provider.current_value = os.getenv("PROVIDER", DEFAULT_PROVIDER)
        provider._selected_index = next((i for i, (v, _) in enumerate(provider.values) if v == provider.current_value), 0)
        model.text = os.getenv("MODEL", "")
        current = runtime.conversation.get("settings", {}).get("thinking")
        thinking.checked = current if current is not None else os.getenv("QWEN_THINKING", "1") == "1"
        editing = True
        app.layout.focus(provider)

    def on_event(event):
        nonlocal streaming
        if event["type"] == "tool_use":
            detail = event.get("input", {})
            hint = next((str(detail[k]) for k in ("command", "path", "query") if isinstance(detail, dict) and k in detail), "")
            append(f"• {event['name']}  {hint[:140]}\n")
        elif event["type"] == "tool_result" and not event["ok"]:
            append("  └ " + event.get("content", "")[:250] + "\n")
        elif event["type"] == "text":
            if not streaming:
                append("\n• ")
                streaming = True
            append(event["delta"])

    class Quiet:
        def write(self, text):
            return len(text)
        def flush(self):
            pass

    streaming = False
    async def respond(prompt):
        nonlocal busy, streaming, user_interrupted, queued
        loop = asyncio.get_running_loop()
        try:
            # The loop also logs provider output to stderr. The TUI renders structured events.
            with redirect_stderr(Quiet()):
                result = await asyncio.to_thread(run, runtime, prompt, args,
                                                 lambda event: loop.call_soon_threadsafe(on_event, event))
            if not result.ok or not streaming:
                append("\n• " + (result.answer or result.error or result.stop_reason))
            append("\n")
        except Exception as exc:
            append(f"\nError  {exc}\n")
        finally:
            if runtime.stop_requested:
                queued = None
                if user_interrupted:
                    runtime.checkpoint(runtime.conversation.get("messages", []), interactive=True)
                else:
                    app.exit()
            user_interrupted = False
            runtime.stop_requested = False
            busy = False
            if queued is not None:
                next_prompt, queued = queued, None
                submit(next_prompt)
            app.invalidate()

    def submit(prompt):
        nonlocal busy, streaming, started, previous
        busy, streaming, started = True, False, time.monotonic()
        if prompt is not None:
            prompts.append(prompt)
            previous = len(prompts)
            append("\n› " + prompt + "\n")
        app.create_background_task(respond(prompt))

    @keys.add("enter", filter=Condition(lambda: not editing))
    def send(event):
        nonlocal queued, shortcuts
        prompt = choices()[selected] if choices() else composer.text.strip()
        if busy:
            if prompt and queued is None:
                queued = prompt
                composer.text = ""
            return
        composer.text = ""
        if prompt in ("/settings", "/model"):
            open_settings()
        elif prompt == "/status":
            append(f"\n• {scope} · {location}\n  {default_model()} · {usage()} session tokens\n")
        elif prompt in ("/help", "?"):
            shortcuts = not shortcuts
        elif prompt in ("/exit", "exit", "quit"):
            app.exit()
        elif prompt:
            submit(prompt)

    @keys.add("?", filter=Condition(lambda: not editing and not composer.text))
    def toggle_shortcuts(event):
        nonlocal shortcuts
        shortcuts = not shortcuts

    @keys.add("up", filter=Condition(lambda: bool(choices())), eager=True)
    @keys.add("down", filter=Condition(lambda: bool(choices())), eager=True)
    def select_command(event):
        nonlocal selected
        delta = -1 if event.key_sequence[0].key == "up" else 1
        selected = (selected + delta) % len(choices())

    @keys.add("tab", filter=Condition(lambda: bool(choices())))
    def complete_command(event):
        name = choices()[selected]
        composer.buffer.document = Document(name, len(name))

    @keys.add("escape", filter=Condition(lambda: not editing))
    def escape(event):
        nonlocal hidden_popup, shortcuts, user_interrupted
        if choices():
            hidden_popup = True
        elif shortcuts:
            shortcuts = False
        elif busy:
            user_interrupted = True
            runtime.stop_requested = True

    @keys.add("escape", "enter", filter=Condition(lambda: not editing))
    def newline(event):
        composer.buffer.insert_text("\n")

    @keys.add("up", filter=Condition(lambda: not editing and not busy and not choices() and composer.buffer.document.cursor_position_row == 0))
    def older(event):
        nonlocal previous, history_draft
        if previous == len(prompts):
            history_draft = composer.text
        if previous > 0:
            previous -= 1
            composer.buffer.document = Document(prompts[previous], len(prompts[previous]))

    @keys.add("down", filter=Condition(lambda: not editing and not busy and not choices() and previous < len(prompts)))
    def newer(event):
        nonlocal previous
        previous += 1
        value = prompts[previous] if previous < len(prompts) else history_draft
        composer.buffer.document = Document(value, len(value))

    @keys.add("pageup")
    @keys.add("pagedown")
    def page(event):
        lines = max(1, app.output.get_size().rows - 9)
        if event.key_sequence[0].key == "pageup":
            transcript.buffer.cursor_up(lines)
        else:
            transcript.buffer.cursor_down(lines)

    @keys.add("f2")
    def settings_key(event):
        close_settings() if editing else open_settings()

    @keys.add("tab", filter=Condition(lambda: editing))
    def next_field(event):
        app.layout.focus_next()

    @keys.add("s-tab", filter=Condition(lambda: editing))
    def prev_field(event):
        app.layout.focus_previous()

    @keys.add("escape", filter=Condition(lambda: editing))
    def cancel(event):
        close_settings()

    @keys.add("c-c")
    @keys.add("c-d")
    def stop(event):
        nonlocal user_interrupted
        if busy:
            user_interrupted = True
            runtime.stop_requested = True
        elif editing:
            close_settings()
        elif composer.text:
            composer.text = ""
        else:
            app.exit()

    shortcut_text = ("  Enter send or queue   ·   Alt-Enter newline   ·   ↑↓ input history\n"
                     "  PgUp/PgDn scroll     ·   Esc interrupt       ·   Ctrl-D exit")
    body = HSplit([Window(FormattedTextControl(status), height=2), Window(height=1), transcript,
                   ConditionalContainer(Window(FormattedTextControl(activity), dont_extend_height=True),
                                        Condition(lambda: busy)),
                   ConditionalContainer(panel, Condition(lambda: editing)),
                   ConditionalContainer(Window(FormattedTextControl(command_rows), dont_extend_height=True),
                                        Condition(lambda: bool(choices()))),
                   ConditionalContainer(composer, Condition(lambda: not editing)),
                   ConditionalContainer(Window(FormattedTextControl(shortcut_text), height=2),
                                        Condition(lambda: shortcuts and not editing)),
                   Window(FormattedTextControl(footer), height=1, style="class:muted")])
    app = Application(layout=Layout(body, focused_element=composer), key_bindings=keys, full_screen=True,
                      refresh_interval=0.5, style=Style.from_dict({
                          "accent": "ansimagenta", "muted": "ansibrightblack",
                          "composer": "bg:ansibrightblack ansiwhite", "frame.label": "bold"}))
    app.run(pre_run=(lambda: submit(None)) if runtime.conversation.get("continue") else None)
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
