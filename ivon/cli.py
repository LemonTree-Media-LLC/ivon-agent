"""Launch the packaged runtime. Project trust belongs to the host user."""

import argparse
import hashlib
import json
from importlib.metadata import version
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit


def config_dir() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "ivon"


def write_config(path: Path, value: str) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temp:
        temp.write(value)
    os.replace(temp.name, path)


def project_record(folder: Path) -> Path:
    identity = folder.stat()
    key = hashlib.sha256(os.fsencode(folder) + f"/{identity.st_dev}/{identity.st_ino}".encode()).hexdigest()
    return config_dir() / "projects" / key


def choose_workspace(folder: Path, *, ask: bool, reconsider: bool = False) -> bool:
    record = project_record(folder)
    if not reconsider:
        try:
            return record.read_text() == "trusted\n"
        except FileNotFoundError:
            pass
    if not ask:
        return False
    print(f"\nTrust this folder?\n  {str(folder)!r}\n\n"
          "Trust gives Ivon read/write access to this folder and saves the session.\n"
          "Choose no for a disposable container with an empty workspace.", file=sys.stderr)
    while True:
        print("Trust folder? [y/N] ", end="", file=sys.stderr, flush=True)
        answer = sys.stdin.readline().strip().lower()
        if answer in ("", "y", "yes", "n", "no"):
            break
    trusted = answer in ("y", "yes")
    write_config(record, "trusted\n" if trusted else "isolated\n")
    return trusted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ivon", description="Open the Ivon terminal coding agent in the current folder.")
    parser.add_argument("command", choices=["trust", "config"], nargs="?", help="revisit folder trust or configure model defaults")
    parser.add_argument("-p", "--print", dest="prompt", nargs="?", const="", metavar="PROMPT",
                        help="run once, or read the prompt from stdin")
    parser.add_argument("--resume", metavar="ID", help="resume a saved session for this trusted folder")
    parser.add_argument("--output-format", choices=["text", "json", "stream-json"], default="text")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--nudge-steps", type=int)
    parser.add_argument("--provider", choices=["openai", "anthropic", "qwen", "fireworks", "together"])
    parser.add_argument("--model", help="model ID or catalog alias")
    parser.add_argument("--qwen-base-url", help="self-hosted Qwen API URL reachable from Docker")
    parser.add_argument("--version", action="version", version="%(prog)s " + version("ivon-agent"))
    args = parser.parse_args(argv)
    defaults_file = config_dir() / "settings.json"
    try:
        defaults = json.loads(defaults_file.read_text()) if defaults_file.is_file() else {}
        if not isinstance(defaults, dict) or any(k not in ("PROVIDER", "MODEL", "QWEN_BASE_URL") or not isinstance(v, str)
                                                  for k, v in defaults.items()):
            raise ValueError("invalid Ivon settings")
        overrides = {k: v for k, v in (("PROVIDER", args.provider), ("MODEL", args.model),
                                       ("QWEN_BASE_URL", args.qwen_base_url)) if v is not None}
        if args.qwen_base_url is not None:
            url = urlsplit(args.qwen_base_url)
            if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
                parser.error("--qwen-base-url needs an HTTP(S) URL without credentials, a query or a fragment")
        if args.command == "config":
            if args.prompt is not None or args.resume:
                parser.error("run 'ivon config' separately")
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
        parser.error("run 'ivon trust' separately")
    if not headless and not (terminal and sys.stdout.isatty()):
        parser.error("interactive mode requires a terminal; use ivon -p for scripts")
    if headless and not args.prompt:
        if sys.stdin.isatty():
            parser.error("supply a prompt after -p or pipe it on stdin")
        args.prompt = sys.stdin.read()
    if headless and not args.prompt.strip():
        parser.error("empty prompt")
    try:
        folder = Path.cwd().resolve()
        trusted = choose_workspace(folder, ask=terminal and not headless, reconsider=bool(args.command))
        if args.command:
            print("Trusted project." if trusted else "Isolated workspace.")
            return 0
        if args.resume and not trusted:
            parser.error("resume requires a trusted folder; use ivon trust")
        if not shutil.which("docker"):
            parser.error("install and start Docker to run Ivon")
        bundle = Path(__file__).resolve().parent / "bundle"
        root = bundle if bundle.is_dir() else bundle.parent.parent
        active_provider = overrides.get("PROVIDER") or os.environ.get("PROVIDER") or defaults.get("PROVIDER")
        if active_provider != defaults.get("PROVIDER"):
            defaults.pop("MODEL", None)
        env = {**defaults, **os.environ, **overrides, "AGENT_SESSION": "1" if trusted else "0",
               "AGENT_TARGET": "dev", "AGENT_ENV_FILE": os.environ.get("IVON_ENV_FILE", "/dev/null"),
               "AGENT_IMAGE": "ivon:runtime"}
        # Use the application's shipped entry point for both workspace modes.
        env.pop("AGENT_ENTRYPOINT", None)
        env.pop("AGENT_GRANT_FILE", None)
        env.pop("AGENT_CREDENTIAL_URL", None)
        env.pop("IVON_PROJECT", None)
        command = ["bash", str(root / "run.sh")]
        if trusted:
            env["IVON_PROJECT"] = str(folder)
            command += ["--local"]
            if args.resume:
                command += ["--resume", args.resume]
            command += ["--"]
        command += ["--ivon", "--ivon-version", version("ivon-agent"), "--max-steps", str(args.max_steps)]
        if args.nudge_steps is not None:
            command += ["--nudge-steps", str(args.nudge_steps)]
        if headless:
            if not trusted:
                print("Ivon · isolated workspace (/work)", file=sys.stderr)
            command += ["--output-format", args.output_format, "--print"]
            return subprocess.run(command, input=args.prompt, text=True, env=env).returncode
        return subprocess.call(command, env=env)
    except (OSError, ValueError) as error:
        print(f"ivon: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
