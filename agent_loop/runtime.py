"""The execution runtime: the only module in this codebase that touches a filesystem
or spawns a process.

There is one runtime and one topology. The agent process is itself inside a
container, so when a tool runs `ls`, that `ls` is already in the box - there is no
boundary left to cross and nothing to proxy through. The container is created by the
launcher (`run.sh`) before Python starts; the agent cannot create the box it is
standing in.

That is why this class is named for *where it runs*, not for what it drives: it
contains no Docker code at all. Its guarantee is negative and structural - if this
process is not inside a container, `setup()` refuses to give you a runtime.

Two transfer surfaces, kept separate because the launcher may not always be Docker:

  read/write  - one small file, per tool call, inside the loop
  put/get     - whole trees, at setup/teardown, batched into one call

Paths are always relative to the runtime's root and are resolved here, never by the
caller. That containment check is why `open()` and `subprocess` must not appear
anywhere outside this file - `./test.sh lint` proves it.
"""

import os
import json
import socket
import re
import ctypes
from contextlib import contextmanager
from functools import wraps
if os.name == "posix":
	import pwd
import shutil
import signal
import selectors
import tempfile
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from .credentials import CredentialClient, CredentialError, Grant


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
	"""Outcome of one command. A struct, not a string - the tool layer does the formatting.

	exit_code is None when the command timed out (there is no exit status to report).
	"""
	exit_code: int | None
	stdout: str
	stderr: str
	timed_out: bool
	duration_s: float
	output_limited: bool = False

	@property
	def ok(self) -> bool:
		return self.exit_code == 0


@dataclass
class FileStat:
	path: str  # normalized, relative to the runtime root
	is_dir: bool
	size: int  # 0 for directories


# The environment a model-written command sees. An allowlist, never inheritance: the
# agent process legitimately holds API keys for its tools, and no shell command it runs
# may inherit them.
DEFAULT_ENV_ALLOWLIST = ("PATH", "HOME", "LANG", "LC_ALL", "TZ")

# The allowlist alone is not a wall: a command running as the same user could read the
# keys straight out of /proc/1/environ. So model-written commands drop to this user,
# which the image creates. Our own tool code stays root and keeps the keys.
SANDBOX_USER = "sandbox"

CONTAINER_ROOT = "/work"
MAX_CAPTURE_BYTES = 1024 * 1024  # aggregate stdout and stderr per command

# Set to "1" to run outside a container anyway. It removes the only boundary there is,
# so it exists for debugging the runtime itself and for nothing else.
UNSAFE_HOST = "AGENT_UNSAFE_HOST"


def mounted_filesystem(method):
	@wraps(method)
	def execute(self, path=".", *args, **kwargs):
		with self._mount_identity(path):
			return method(self, path, *args, **kwargs)
	return execute


class DockerRuntime:
	"""What a tool is allowed to ask of the outside world, from inside the container.

	Ordering contract for list_dir, so tool output is stable:
	  recursive=False -> immediate children; directories first (alphabetical),
	                     then files (alphabetical)
	  recursive=True  -> files only, depth-first, sorted at each level
	Names in `skip` are pruned by basename in both modes.
	"""

	def __init__(self, root: str | Path = CONTAINER_ROOT,
	             env_allowlist: Iterable[str] = DEFAULT_ENV_ALLOWLIST, *, credential_http=None):
		self._credential_http = credential_http
		self.commands = None
		self.credentials: CredentialClient | None = None
		self._control_socket = os.getenv("AGENT_CONTROL_SOCKET")
		self._mounts: list[dict] = []
		self.mount_pending = False
		self.stop_requested = False
		self.in_turn = False
		self.conversation = {"messages": [], "continue": False, "interactive": False}
		self.root = Path(root).resolve()
		self.cwd = self.root
		self._env_allowlist = tuple(env_allowlist)
		# On a host with AGENT_UNSAFE_HOST there is no such user and no privilege to drop.
		try:
			self._sandbox: pwd.struct_passwd | None = pwd.getpwnam(SANDBOX_USER) if os.name == "posix" else None
		except KeyError:
			self._sandbox = None

	# -- lifecycle ----------------------------------------------------------

	def setup(self) -> None:
		"""Create the workspace, refusing to exist outside a container.

		This is the structural half of "the agent process is never outside". The other
		half is `run.sh`, which is the only thing that starts one.
		"""
		if not Path("/.dockerenv").exists() and os.getenv(UNSAFE_HOST) != "1":
			raise RuntimeError(
				"agent-loop runs inside a container, and this process is not in one. "
				"Launch it with ./run.sh. To override deliberately, set "
				f"{UNSAFE_HOST}=1 - that removes the only boundary there is."
			)
		if self._control_socket:
			info = self._control("info")
			self._mounts = info["mounts"]
			self.conversation = info["conversation"]
			url = os.getenv("AGENT_CREDENTIAL_URL")
			if url:
				self.credentials = CredentialClient(url, self._read_grant, http=self._credential_http)
				settings = self.credentials.settings()
				for key, env in {"provider": "PROVIDER", "model": "MODEL", "timezone": "TZ", "web_search_provider": "WEB_SEARCH_PROVIDER"}.items():
					if key in settings:
						os.environ.setdefault(env, settings[key])
			else:
				os.environ.update(self._control("environment"))
		if "TZ" in os.environ:
			time.tzset()
		self.root.mkdir(parents=True, exist_ok=True)
		os.umask(0o002)  # what the agent writes, the sandbox user can edit (shared group)
		if not (self.root / ".git").exists():
			# A baseline commit so snapshot() always has a parent to hang off. /work is
			# disposable, which is what makes reset() safe here and unsafe anywhere else.
			r = self.run(
				"git init -q -b main . && git config user.email agent@localhost"
				" && git config user.name agent-loop && git commit -q --allow-empty -m baseline"
			)
			if not r.ok:
				raise RuntimeError(f"could not initialise {self.root}: {r.stderr.strip()}")

		if os.getenv("IVON_PROJECT_NAME") and any(m["container_path"] == "/mnt/volumes/project" and not m["read_only"] for m in self._mounts):
			self.cwd = Path("/mnt/volumes/project")

	def teardown(self) -> None:
		if self.commands:
			self.commands.close()
		if self.credentials:
			self.credentials.close()

	def __enter__(self) -> "DockerRuntime":
		self.setup()
		return self

	def __exit__(self, *exc) -> None:
		self.teardown()

	def _control(self, op: str, **payload) -> dict:
		if not self._control_socket:
			raise RuntimeError("This operation requires the session launcher")
		with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
			connection.settimeout(30)
			connection.connect(self._control_socket)
			connection.sendall(json.dumps({"op": op, **payload}).encode() + b"\n")
			with connection.makefile("rb") as reader:
				response = json.loads(reader.readline(64 * 1024 * 1024))
		if not response.get("ok"):
			raise RuntimeError(response.get("error", "Launcher operation failed"))
		return response["result"]

	def _read_grant(self) -> Grant:
		try:
			value = self._control("refresh_grant")
			if value["session_id"] != os.environ["AGENT_SESSION_ID"] or not re.fullmatch(r"ivon_container_[A-Za-z0-9_-]{43}", value["token"]):
				raise ValueError()
			return Grant(value["session_id"], value["token"])
		except Exception:
			raise CredentialError("Container grant unavailable; supply a valid grant through the launching client") from None

	def mount_volume(self, host_path: str, read_only: bool = True) -> str:
		result = self._control("mount", host_path=host_path, read_only=read_only)
		self.mount_pending = result["pending"]
		return result["path"]

	def checkpoint(self, messages: list, *, continuing: bool = False, interactive: bool = False) -> None:
		self.conversation.update({"messages": messages, "continue": continuing, "interactive": interactive})
		if self._control_socket:
			self._control("checkpoint", state=self.conversation)

	def install_signal_handlers(self) -> None:
		def stop(signum, frame):
			self.stop_requested = True
			if not self.in_turn:
				raise KeyboardInterrupt()
		for sig in (signal.SIGINT, signal.SIGTERM):
			signal.signal(sig, stop)

	@contextmanager
	def _mount_identity(self, path: str):
		candidate = Path(path) if os.path.isabs(path) else self.cwd / path
		try:
			candidate = candidate.resolve()
		except PermissionError:
			pass
		mounted = any(candidate == Path(m["container_path"]) or Path(m["container_path"]) in candidate.parents for m in self._mounts)
		if not mounted:
			yield
			return
		# Linux filesystem IDs are per-thread. The host owner's permissions apply to
		# mounted data without changing the process identity or granting DAC_OVERRIDE.
		libc = ctypes.CDLL(None)
		uid = int(os.environ["AGENT_HOST_UID"])
		gid = int(os.environ["AGENT_HOST_GID"])
		old_gid = libc.setfsgid(gid)
		old_uid = libc.setfsuid(uid)
		try:
			if libc.setfsuid(-1) != uid or libc.setfsgid(-1) != gid:
				raise PermissionError("Cannot assume mount owner's filesystem identity")
			yield
		finally:
			libc.setfsuid(old_uid)
			libc.setfsgid(old_gid)

	# -- paths --------------------------------------------------------------

	@mounted_filesystem
	def _resolve(self, path: str, *, write: bool = False) -> Path:
		p = Path(path).resolve() if os.path.isabs(path) else (self.cwd / path).resolve()
		if p != self.root and self.root not in p.parents:
			for mount in self._mounts:
				root = Path(mount["container_path"])
				if p == root or root in p.parents:
					if write and mount["read_only"]:
						raise PermissionError("Mounted folder is read-only")
					return p
			raise PermissionError(f"{path!r} is outside the working directory and mounted folders")
		return p

	def relpath(self, path: str) -> str:
		"""Normalize `path` and raise PermissionError if it escapes the root. No I/O."""
		return self._rel(self._resolve(path))

	def _rel(self, p: Path) -> str:
		try:
			return str(p.relative_to(self.cwd)) or "."
		except ValueError:
			return str(p)

	def _stat(self, p: Path) -> FileStat:
		is_dir = p.is_dir()
		return FileStat(path=self._rel(p), is_dir=is_dir, size=0 if is_dir else p.stat().st_size)

	# -- execution ----------------------------------------------------------

	def _env(self, extra: Mapping[str, str] | None) -> dict[str, str]:
		env = {k: os.environ[k] for k in self._env_allowlist if k in os.environ}
		env.setdefault("PATH", os.defpath)
		if self._sandbox:
			env["HOME"] = self._sandbox.pw_dir  # not root's; the command cannot read it anyway
		env.update(extra or {})
		return env

	def _spawn(self, command, *, cwd=None, env=None, stdin=subprocess.DEVNULL, stderr=subprocess.PIPE):
		return subprocess.Popen(
			command,
			shell=isinstance(command, str),
			cwd=self._resolve(cwd) if cwd else self.cwd,
			stdin=stdin,
			stdout=subprocess.PIPE,
			stderr=stderr,
			env=self._env(env),
			# Own process group, so a timeout can kill grandchildren too. Without this,
			# subprocess's own timeout kills only the shell and leaves `npm test` running.
			start_new_session=True,
			# Session shells use the host UID/GID and the workspace group; disposable
			# shells use sandbox. SETUID/SETGID and no-new-privileges enforce the drop.
			user=int(os.getenv("AGENT_HOST_UID", str(self._sandbox.pw_uid))) if self._sandbox else None,
			group=int(os.getenv("AGENT_HOST_GID", str(self._sandbox.pw_gid))) if self._sandbox else None,
			extra_groups=[self._sandbox.pw_gid] if self._sandbox and self._control_socket else [] if self._sandbox else None,
		)

	def start_exec_server(self, server):
		# Run the entire RPC server under the same identity and environment as shell_run.
		server.attach(self._spawn(server.command, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL))

	def run(self, command: str, *, cwd: str | None = None, timeout_s: float = 30.0,
	        env: Mapping[str, str] | None = None) -> RunResult:
		started = time.perf_counter()
		proc = self._spawn(command, cwd=cwd, env=env)
		buffers = {proc.stdout: bytearray(), proc.stderr: bytearray()}
		remaining = MAX_CAPTURE_BYTES
		deadline = started + timeout_s
		timed_out = limited = False
		try:
			with selectors.DefaultSelector() as streams:
				for pipe in buffers:
					streams.register(pipe, selectors.EVENT_READ)
				while streams.get_map() and not limited:
					wait = deadline - time.perf_counter()
					if wait <= 0:
						raise subprocess.TimeoutExpired(command, timeout_s)
					for key, _ in streams.select(wait):
						chunk = os.read(key.fd, min(65536, remaining + 1))
						if not chunk:
							streams.unregister(key.fileobj)
							continue
						buffers[key.fileobj].extend(chunk[:remaining])
						if len(chunk) > remaining:
							limited = True
							break
						remaining -= len(chunk)
			if not limited:
				proc.wait(timeout=max(0, deadline - time.perf_counter()))
		except subprocess.TimeoutExpired:
			timed_out = True
			self._signal_group(proc.pid, signal.SIGTERM)
			try:
				proc.wait(timeout=2)
			except subprocess.TimeoutExpired:
				pass
		finally:
			if limited or timed_out or proc.poll() is None:
				self._signal_group(proc.pid, signal.SIGKILL)
			for pipe in buffers:
				pipe.close()
			proc.wait()
		stdout, stderr = (buf.decode("utf-8", errors="replace") for buf in buffers.values())
		if limited:
			stderr += f"\n[command stopped: output truncated at {MAX_CAPTURE_BYTES} bytes]"
		exit_code = None if timed_out else (proc.returncode or int(limited))
		return RunResult(exit_code,
		                 stdout, stderr, timed_out, time.perf_counter() - started, limited)

	def save_tool_result(self, text: str) -> str:
		"""Create a fresh file in this workspace for the existing file tools."""
		with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.root,
		                                 prefix="tool-result-", suffix=".txt", delete=False) as out:
			out.write(text)
			os.fchmod(out.fileno(), 0o644)
		return self._rel(Path(out.name))

	@staticmethod
	def _signal_group(pid: int, sig: int) -> None:
		try:
			os.killpg(pid, sig)
		except ProcessLookupError:
			pass  # it finished between the timeout firing and the signal: the outcome we wanted
		# PermissionError is deliberately not caught. The group belongs to the sandbox user,
		# and signalling it needs CAP_KILL; if that is missing, a timeout would silently
		# become "wait for the command to finish", which is worse than failing loudly.

	# -- filesystem ---------------------------------------------------------

	@mounted_filesystem
	def stat(self, path: str) -> FileStat | None:
		"""FileStat for `path`, or None if it does not exist."""
		p = self._resolve(path)
		return self._stat(p) if p.exists() else None

	@mounted_filesystem
	def list_dir(self, path: str = ".", *, recursive: bool = False,
	             skip: Iterable[str] = (), max_entries: int = 200) -> list[FileStat]:
		"""At most `max_entries` entries. Ask for one more than you need to detect truncation."""
		root = self._resolve(path)
		if not root.is_dir():
			raise NotADirectoryError(f"{path!r} is not a directory")
		skip = set(skip)
		entries: list[FileStat] = []

		if recursive:
			for dirpath, dirnames, filenames in os.walk(root):
				dirnames[:] = sorted(d for d in dirnames if d not in skip)
				for name in sorted(filenames):
					if name in skip:
						continue
					entries.append(self._stat(Path(dirpath) / name))
					if len(entries) >= max_entries:
						return entries
		else:
			for p in sorted(root.iterdir(), key=lambda x: (x.is_file(), x.name)):
				if p.name in skip:
					continue
				entries.append(self._stat(p))
				if len(entries) >= max_entries:
					return entries
		return entries

	@mounted_filesystem
	def read_bytes(self, path: str, *, max_bytes: int | None = None) -> bytes:
		p = self._resolve(path)
		if not p.is_file():
			raise FileNotFoundError(f"{path!r} is not a file")
		with p.open("rb") as f:
			return f.read() if max_bytes is None else f.read(max_bytes)

	def read_text(self, path: str) -> str:
		return self.read_bytes(path).decode("utf-8", errors="replace")

	@mounted_filesystem
	def write(self, path: str, content: str | bytes) -> None:
		"""Write `path`, creating parent directories."""
		p = self._resolve(path, write=True)
		p.parent.mkdir(parents=True, exist_ok=True)
		if isinstance(content, str):
			p.write_text(content, encoding="utf-8")
		else:
			p.write_bytes(content)

	@mounted_filesystem
	def remove(self, path: str) -> None:
		"""Delete a file or tree. Missing paths are not an error."""
		p = self._resolve(path, write=True)
		if any(p == Path(m["container_path"]) for m in self._mounts):
			raise PermissionError("Refusing to remove a mount root")
		if p == self.root:
			raise PermissionError("refusing to remove the runtime root")
		if p.is_dir():
			shutil.rmtree(p, ignore_errors=True)
		else:
			p.unlink(missing_ok=True)

	# -- bulk transfer ------------------------------------------------------

	def put(self, files: Mapping[str, str | bytes]) -> None:
		"""Bulk write. Kept separate from write() because a future launcher may have to
		ship these across a boundary, and then the batching is the difference between one
		round trip and len(files) of them."""
		for rel, content in files.items():
			self.write(rel, content)

	def get(self, paths: Iterable[str]) -> dict[str, bytes]:
		"""Bulk read. See put()."""
		return {p: self.read_bytes(p) for p in paths}

	# -- state --------------------------------------------------------------

	@mounted_filesystem
	def file_versions(self, path="."):
		"""Best-effort change detection for small projects, inside the sandbox."""
		root = self._resolve(path)
		if root == Path.home():
			return None
		files = {}
		for directory, dirs, names in os.walk(root):
			dirs[:] = [d for d in dirs if d not in {".git", ".venv", "__pycache__", "node_modules"}]
			if len(files) + len(names) > 2000:
				return None
			for name in names:
				file = Path(directory) / name
				try:
					stat = file.lstat()
				except OSError:
					continue
				files[str(file.relative_to(root))] = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
		return files

	def snapshot(self) -> str:
		"""Commit the workspace and return the sha. Cheap: git is already in the image."""
		r = self.run("git add -A && git commit-tree $(git write-tree) -p HEAD -m snapshot", cwd=str(self.root))
		if not r.ok:
			raise RuntimeError(f"snapshot failed: {r.stderr.strip()}")
		return r.stdout.strip()

	def reset(self, snapshot: str | None = None) -> None:
		"""Roll /work back to `snapshot`, or to the baseline commit from setup().

		Safe here only because /work is disposable. The same call against a developer's
		real repository would discard uncommitted work, which is why the agent process
		being inside the container is what makes this method possible at all.
		"""
		target = snapshot or "main"
		if not re.fullmatch(r"main|[0-9a-f]{40,64}", target):
			raise ValueError("Invalid workspace snapshot")
		r = self.run(f"git reset -q --hard {target} && git clean -qfdx", cwd=str(self.root))
		if not r.ok:
			raise RuntimeError(f"reset failed: {r.stderr.strip()}")
