"""Host-owned session state and Codex's OS sandbox for project tools."""
from contextlib import contextmanager, closing
from functools import partial
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import tempfile
from uuid import UUID, uuid4

from .cli import config_dir, project_record, write_config


@contextmanager
def session_lock(path):
    with path.open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError("this session is already open") from error
        yield


class Session:
    credentials = None
    stop_requested = False
    mount_pending = False
    in_turn = False

    def __init__(self, folder, directory):
        self.cwd = self.root = folder
        self.directory = directory
        self.conversation = {"messages": []}
        self.project_tools = []

    def stat(self, path):
        return Path(path).is_file()

    def save_tool_result(self, text):
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=self.scratch, prefix="tool-result-", suffix=".txt", delete=False) as stream:
            stream.write(text)
            return stream.name

    def checkpoint(self, messages, *, continuing=False, interactive=False):
        self.conversation.update(messages=messages, **{"continue": continuing}, interactive=interactive)
        write_config(self.directory / "conversation.json", json.dumps(self.conversation, ensure_ascii=False))


def project_tools(folder, scratch, sandbox_home, private_roots):
    from codex_cli_bin import bundled_codex_path
    from agent_loop.mcp import StdioServer
    # A dedicated explicit profile prevents project or user Codex configuration
    # from granting Ivon's worker more access. Model credentials stay in the parent.
    profile = ['[permissions.ivon]', 'extends = ":workspace"', '[permissions.ivon.filesystem]']
    rules = {":root": "deny", ":minimal": "read", str(scratch): "write"}
    for root in (Path(sys.base_prefix), Path(sys.prefix), Path(__file__).resolve().parent):
        rules[str(root.resolve())] = "read"
    # An editable install keeps the agent modules outside its virtual environment.
    import agent_loop
    rules[str(Path(agent_loop.__file__).resolve().parent)] = "read"
    rules.update({str(p.resolve()): "deny" for p in private_roots})
    profile.extend(f"{json.dumps(path)} = {json.dumps(mode)}" for path, mode in rules.items())
    write_config(sandbox_home / "config.toml", "\n".join(profile) + "\n")
    # Start the resolved interpreter. A uv or venv launcher reaches it through symlinks
    # outside the readable roots, which the sandbox refuses to follow. The worker then
    # loads the two packages from their own folders, because an editable install keeps
    # them under a checkout whose root stays unreadable.
    import site
    packages = [str(Path(__file__).resolve().parent), str(Path(agent_loop.__file__).resolve().parent)]
    bootstrap = ("import importlib.util as u, site, sys\n"
                 "for folder in sys.argv[4:]: site.addsitedir(folder)\n"
                 "for name, folder in zip(('ivon', 'agent_loop'), sys.argv[2:4]):\n"
                 "    spec = u.spec_from_file_location(name, folder + '/__init__.py', submodule_search_locations=[folder])\n"
                 "    sys.modules[name] = module = u.module_from_spec(spec)\n"
                 "    spec.loader.exec_module(module)\n"
                 "from ivon.worker import serve\n"
                 "serve(sys.argv[1])")
    command = ["sandbox", "-C", str(folder), "-P", "ivon", "--", os.path.realpath(sys.executable), "-I", "-c", bootstrap,
               str(scratch), *packages, *site.getsitepackages()]
    server = StdioServer("ivon", str(bundled_codex_path()), command, cwd=folder, timeout=360)
    server.env = {key: value for key, value in os.environ.items() if key in {
        "PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP", "SystemRoot", "SYSTEMROOT",
        "USERPROFILE", "LOCALAPPDATA", "APPDATA", "WINDIR", "COMSPEC", "PATHEXT", "USER", "LOGNAME"}}
    server.env["CODEX_HOME"] = str(sandbox_home)
    return server


def run(folder, args):
    from .preview import Preview
    from agent_loop import ivon_terminal, mcp
    from agent_loop.tools import Tool, ToolResult, web_fetch, web_search
    from agent_loop.web import WebClient

    state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    sessions = state / "ivon" / project_record(folder).name
    session_id = str(UUID(args.resume)) if args.resume else str(uuid4())
    directory = sessions / session_id
    legacy = state / "agent-loop" / "sessions" / session_id
    if args.resume and not directory.is_dir() and not (legacy / "metadata.json").is_file():
        raise ValueError("no saved session with that ID for this folder")
    previous = None
    if args.resume and not directory.is_dir():
        metadata = json.loads((legacy / "metadata.json").read_text(encoding="utf-8"))
        if metadata.get("ivon_project") != str(folder):
            raise ValueError("the saved session belongs to another project")
        name = metadata["conversation"]
        if Path(name).name != name or not name.endswith(".json"):
            raise ValueError("invalid saved conversation")
        previous = json.loads((legacy / name).read_text(encoding="utf-8"))
    directory.mkdir(mode=0o700, parents=True, exist_ok=bool(args.resume))
    session = Session(folder, directory)
    # Results may be read again after resume. Keep the writable results away
    # from the launcher's private history, trust records and sandbox settings.
    scratch = Path(tempfile.gettempdir()) / ("ivon-results-" + session_id)
    scratch.mkdir(mode=0o700, exist_ok=True)
    if scratch.is_symlink() or (os.name != "nt" and (scratch.stat().st_uid != os.getuid() or scratch.stat().st_mode & 0o077)):
        raise ValueError("session scratch is not private")
    session.scratch = scratch
    with session_lock(directory / "lock"):
        history = directory / "conversation.json"
        if history.exists():
            session.conversation = json.loads(history.read_text(encoding="utf-8"))
        elif previous is not None:
            session.conversation = previous
        elif args.resume:
            raise ValueError("the session has no saved conversation")
        sandbox_home = directory / "sandbox"
        server = project_tools(folder, scratch, sandbox_home, [config_dir(), state / "ivon", state / "agent-loop"])
        with closing(server):
            def call(name, **arguments):
                value = server.call_tool(name, arguments)
                return ToolResult(**value["structuredContent"])
            try:
                server.start()
                web = WebClient()
                for entry in server.list_tools():
                    name = entry["name"]
                    execute = partial(call, name)
                    if name == "web_fetch":
                        execute = partial(web_fetch, web)
                    elif name == "web_search":
                        execute = partial(web_search, web)
                    session.project_tools.append(Tool(name, entry["description"], entry["inputSchema"], execute))
                preview = Preview(server, session.conversation)
                session.project_tools.append(preview.tool())
                args.version = version("ivon-agent")
                settings = dict(session.conversation.get("settings", {}))
                if args.provider:
                    if args.provider != settings.get("provider"):
                        settings.pop("model", None)
                        settings.pop("effort", None)
                    settings["provider"] = args.provider
                if args.model:
                    settings["model"] = args.model
                ivon_terminal.apply_settings(settings, headless=args.prompt is not None)
                print(f"Session {session_id} · Workspace {folder} · {ivon_terminal.permissions(session)}", file=sys.stderr)
                try:
                    return ivon_terminal.print_run(session, args) if args.prompt is not None else ivon_terminal.terminal(session, args)
                finally:
                    if args.prompt is None:
                        preview.stop()
                    if history.exists():
                        print(f"Resume with ivon --resume {session_id}", file=sys.stderr)
            except mcp.McpError as error:
                raise ValueError(f"the native project sandbox could not run: {error}") from error
