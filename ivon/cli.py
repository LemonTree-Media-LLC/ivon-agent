"""Launch the packaged runtime. Project trust belongs to the host user."""

import argparse
import hashlib
import io
import json
from importlib.metadata import version
import os
from pathlib import Path
import re
import sys
import tempfile


def config_dir() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "ivon"


def write_config(path: Path, value: str) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        temp.write(value)
    os.replace(temp.name, path)


def project_record(folder: Path) -> Path:
    folder = folder.resolve()
    identity = folder.stat()
    key = hashlib.sha256(os.fsencode(folder) + f"/{identity.st_dev}/{identity.st_ino}".encode()).hexdigest()
    return config_dir() / "projects" / key


def choose_workspace(folder: Path, *, ask: bool, reconsider: bool = False, explicit: bool = False) -> bool:
    record = project_record(folder)
    if not reconsider:
        try:
            return record.read_text(encoding="utf-8") == "trusted\n"
        except FileNotFoundError:
            if explicit:
                return True
    if not ask:
        return False
    print(f"\nTrust this folder?\n  {str(folder)!r}\n\n"
          "Trust lets Ivon run commands and edit files in this folder.\n"
          "Choose no to quit.", file=sys.stderr)
    while True:
        print("Trust folder? [y/N] ", end="", file=sys.stderr, flush=True)
        answer = sys.stdin.readline().strip().lower()
        if answer in ("", "y", "yes", "n", "no"):
            break
    trusted = answer in ("y", "yes")
    write_config(record, "trusted\n" if trusted else "isolated\n")
    return trusted


def saved_settings() -> dict[str, str]:
    path = config_dir() / "settings.json"
    try:
        settings = json.loads(path.read_text(encoding="utf-8")) if os.path.lexists(path) else {}
    except ValueError:
        settings = None
    if not isinstance(settings, dict) or any(k not in ("PROVIDER", "MODEL", "QWEN_BASE_URL") or not isinstance(v, str)
                                             for k, v in settings.items()):
        raise ValueError(f"invalid Ivon settings in {path}; correct or delete the file")
    return settings


# The variables that decide where a prompt goes.
ADDRESS = re.compile(r"(?<!\w)((?:QWEN|FIREWORKS|TOGETHER|OPENAI|ANTHROPIC)_BASE_URL|IVON_API_URL)(?!\w)", re.IGNORECASE)
# One inside another setting's value that opens a line or is followed by = or :, so not in a sentence about it.
ASSIGNMENT = re.compile(rf"(?:^\s*(?:\w+\s+)?|(?=\w+\s*[=:])){ADDRESS.pattern}", re.IGNORECASE | re.MULTILINE)


def load_env_file(prefix: str = "") -> None:
    """Fill in what the environment leaves out or empty from IVON_ENV_FILE: the names with this prefix, and every address."""
    env_file = os.environ.get("IVON_ENV_FILE")
    if env_file is None:
        return
    from agent_loop.ivon_account import own_keys
    from dotenv import dotenv_values
    from dotenv.parser import parse_stream
    try:
        text = Path(env_file).read_text(encoding="utf-8-sig")
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read IVON_ENV_FILE {env_file!r}: {getattr(error, 'strerror', None) or 'not UTF-8 text'}") from None
    for line in parse_stream(io.StringIO(text)):
        key = "" if line.error else line.key or ""
        said = re.sub(r"(^|\s)#.*|\$\{?\w+(?!:)", " ", line.original.string, flags=re.MULTILINE)  # no comment, no ${NAME}
        search = (ASSIGNMENT if key and not ADDRESS.search(key) else ADDRESS).search
        if not (ADDRESS.fullmatch(key) and key.isupper()) and (name := search(said)):
            name = name[1].upper()
            raise ValueError(f"cannot read {name} in IVON_ENV_FILE {env_file!r}; write {name}=URL")
    values = dotenv_values(stream=io.StringIO(text))
    fill(own_keys({name: value or "" for name, value in values.items() if name.startswith(prefix) or ADDRESS.fullmatch(name)}))


def fill(values: dict[str, str]) -> None:
    os.environ.update({name: value for name, value in values.items() if not os.environ.get(name)})


def use_saved_server(settings: dict[str, str]) -> None:
    """The user's own Qwen server, once saved, takes the requests that would go to Ivon's service."""
    fill({name: value for name, value in settings.items() if name == "QWEN_BASE_URL"})


def runner_workspace(name: str):
    """The tools of a folder that `ivon runner` was told to work in. Naming it is trust, unless the user refused it before."""
    folder = Path(name).expanduser().resolve()
    if not name.strip() or not folder.is_dir():
        raise ValueError(f"--cwd needs a workspace folder, not {name!r}")
    if not choose_workspace(folder, ask=False, explicit=True):
        raise ValueError("this folder is untrusted; run ivon trust in the project first")
    from .native import runner_tools
    return runner_tools(folder)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["runner"] or any(a.split("=", 1)[0] == "--mcp-config" for a in argv):
        from agent_loop import ivon_account
        from agent_loop.embed import cli
        ivon_account.RUNNER = True
        try:
            load_env_file("QWEN_")
            settings = saved_settings()
            if not any(a.split("=", 1)[0] == "--qwen-base-url" for a in argv):
                use_saved_server(settings)
        except (ValueError, OSError) as error:
            print(f"ivon: {error}", file=sys.stderr)
            return 2
        return cli(argv[1:] if argv[:1] == ["runner"] else argv, default_provider="qwen", default_qwen="qwen4",
                   workspace=runner_workspace)
    parser = argparse.ArgumentParser(prog="ivon", description="Open the Ivon terminal coding agent in the current folder.")
    parser.add_argument("command", choices=["trust", "config", "login", "logout"], nargs="?",
                        help="revisit folder trust, configure model defaults, or sign in to or out of your Ivon account")
    parser.add_argument("-p", "--print", dest="prompt", nargs="?", const="", metavar="PROMPT",
                        help="run once, or read the prompt from stdin")
    parser.add_argument("--cwd", help="workspace folder (default: current folder)")
    parser.add_argument("--resume", metavar="ID", help="resume a saved session for this workspace")
    parser.add_argument("--output-format", choices=["text", "json", "stream-json"], default="text")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--nudge-steps", type=int)
    parser.add_argument("--provider", choices=["openai", "anthropic", "qwen", "fireworks", "together"])
    parser.add_argument("--model", help="model ID or catalog alias")
    parser.add_argument("--fallback-provider", choices=["openai", "anthropic", "qwen", "fireworks", "together"])
    parser.add_argument("--fallback-model", help="explicit fallback model; requires --fallback-provider")
    parser.add_argument("--effort", choices=["off", "on", "low", "medium", "high", "xhigh", "max"],
                        help="reasoning level for this run; the model decides which levels it takes")
    parser.add_argument("--qwen-base-url", help="self-hosted Qwen API URL reachable from this machine")
    parser.add_argument("--version", action="version", version="%(prog)s " + version("ivon-agent"))
    args = parser.parse_args(argv)
    defaults_file = config_dir() / "settings.json"
    try:
        defaults = saved_settings()
        overrides = {k: v for k, v in (("PROVIDER", args.provider), ("MODEL", args.model),
                                       ("QWEN_BASE_URL", args.qwen_base_url)) if v is not None}
        if bool(args.fallback_provider) != bool(args.fallback_model):
            parser.error("use --fallback-provider and --fallback-model together")
        if args.fallback_provider:
            if args.prompt is None:
                parser.error("fallback flags apply to print mode (-p)")
            overrides.update(FALLBACK_PROVIDER=args.fallback_provider, FALLBACK_MODEL=args.fallback_model)
        if args.provider and args.provider != (os.environ.get("PROVIDER") or defaults.get("PROVIDER")) and not args.model:
            from agent_loop.providers import DEFAULT_MODELS
            overrides["MODEL"] = "qwen4" if args.provider == "qwen" else DEFAULT_MODELS[args.provider]
        if args.qwen_base_url is not None:
            from agent_loop.ivon_account import server_parts
            url = server_parts(args.qwen_base_url)
            if url is None or url.username or url.password or url.query or url.fragment:
                parser.error("--qwen-base-url needs an HTTP(S) URL without credentials, a query or a fragment")
        if args.command == "config":
            if args.prompt is not None or args.resume:
                parser.error("run 'ivon config' separately")
            if args.effort:
                parser.error("--effort applies to one run; /model in the terminal saves a default")
            if overrides:
                if "PROVIDER" in overrides and defaults.get("PROVIDER") != overrides["PROVIDER"]:
                    defaults.pop("MODEL", None)
                defaults.update(overrides)
                write_config(defaults_file, json.dumps(defaults, indent=2) + "\n")
            print(json.dumps(defaults, indent=2))
            return 0
    except (ValueError, OSError) as error:
        parser.exit(1, f"ivon: {error}\n")
    headless = args.prompt is not None
    terminal = sys.stdin.isatty() and sys.stderr.isatty()
    if args.max_steps < 1 or (args.nudge_steps is not None and not 0 < args.nudge_steps < args.max_steps):
        parser.error("--max-steps must be positive and --nudge-steps must be positive and below --max-steps")
    if args.command and (headless or args.resume):
        parser.error(f"run 'ivon {args.command}' separately")
    if not headless and args.command not in ("login", "logout") and not (terminal and sys.stdout.isatty()):
        parser.error("interactive mode requires a terminal; use ivon -p for scripts")
    if headless and not args.prompt:
        if sys.stdin.isatty():
            parser.error("supply a prompt after -p or pipe it on stdin")
        args.prompt = sys.stdin.read()
    if headless and not args.prompt.strip():
        parser.error("empty prompt")
    try:
        from agent_loop import ivon_account
        if args.command in ("login", "logout"):
            if args.command == "logout":
                print(ivon_account.sign_out() or "Not signed in.")
            else:
                ivon_account.sign_in()
            return 0
        if args.cwd is not None and not args.cwd.strip():
            parser.error("--cwd needs a workspace path")
        folder = Path(args.cwd or ".").expanduser().resolve()
        if not folder.is_dir():
            parser.error(f"workspace is not a directory: {folder}")
        trusted = choose_workspace(folder, ask=terminal and not headless, reconsider=bool(args.command),
                                   explicit=headless and args.cwd is not None)
        if args.command:
            print("Trusted project." if trusted else "Folder is untrusted.")
            return 0
        if not trusted:
            if terminal and not headless:
                print("Folder is untrusted. Use ivon trust to revisit this choice.", file=sys.stderr)
                return 0
            parser.error("this folder is untrusted; run ivon trust in the project first")
        load_env_file()
        if args.qwen_base_url is not None:  # before a saved server is filled in, which no key in the environment is for
            overrides.update(ivon_account.flagged_server(args.qwen_base_url))
        use_saved_server(defaults)
        active_provider = overrides.get("PROVIDER") or os.environ.get("PROVIDER") or defaults.get("PROVIDER")
        if active_provider != defaults.get("PROVIDER"):
            defaults.pop("MODEL", None)
        fill(defaults)
        os.environ.update(overrides)
        fallback = os.environ.get("FALLBACK_PROVIDER", "").strip().lower()
        if not args.resume:  # a saved session says itself which provider and server it runs on
            asked = active_provider or "qwen", fallback
            ivon_account.check_server_flag(args.qwen_base_url, *asked)
            ivon_account.connect_for(asked, ask=not headless)
        from .native import run
        return run(folder, args)
    except (OSError, ValueError) as error:
        print(f"ivon: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
