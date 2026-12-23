"""Codex coding tools. Install only inside a project worker or hosted runtime."""

import base64
import os
import re
import secrets
import time

from .mcp import StdioServer
from .runtime import MAX_CAPTURE_BYTES
from .tools import Tool, ToolResult, image_view


class Commands:
    """One bundled Codex exec-server per sandbox. Only the process RPCs are exposed."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.server = None
        self.cursors = {}

    def close(self):
        if self.server:
            self.server.close()
            self.server = None
            self.cursors.clear()

    def connect(self):
        if self.server:
            return
        from codex_cli_bin import bundled_codex_path
        self.binary = str(bundled_codex_path())
        server = StdioServer("codex", self.binary, ["exec-server", "--listen", "stdio"])
        self.runtime.start_exec_server(server)
        try:
            info = server.request("initialize", {"clientName": "ivon"})
            server.notify("initialized", {})
            self.shell = "/bin/sh" if os.name == "posix" else info["environmentInfo"]["shell"]["path"]
        except Exception:
            server.close()
            raise
        self.server = server

    def start(self, argv, workdir=None, tty=False):
        if len(self.cursors) >= 32:
            raise ValueError("Too many running commands. Poll existing sessions with write_stdin.")
        cwd = self.runtime._resolve(workdir) if workdir else self.runtime.cwd
        session_id = secrets.randbelow(2**31)
        self.server.request("process/start", {
            "processId": str(session_id), "argv": argv, "cwd": cwd.as_uri(),
            "env": self.runtime._env(None), "tty": tty, "pipeStdin": False,
        })
        self.cursors[session_id] = None
        return session_id

    def exec_command(self, cmd, workdir=None, tty=False, yield_time_ms=10000, max_output_tokens=None,
                     shell=None, login=False):
        wait = min(yield_time_ms, 30000)
        self.connect()
        session_id = self.start([shell or self.shell, "-lc" if login else "-c", cmd], workdir, tty)
        return self.write_stdin(session_id, yield_time_ms=wait, max_output_tokens=max_output_tokens)

    def write_stdin(self, session_id, chars="", yield_time_ms=None, max_output_tokens=None):
        if session_id not in self.cursors:
            raise ValueError(f"Unknown process id {session_id}")
        pid = str(session_id)
        if chars:
            response = self.server.request("process/write", {
                "processId": pid, "writeId": secrets.token_hex(8), "chunk": base64.b64encode(chars.encode()).decode(),
            })
            if response["status"] != "accepted":
                raise ValueError(f"Cannot write to session {session_id}: {response['status']}. Use tty=true to send input.")
        wait = yield_time_ms if yield_time_ms is not None else (250 if chars else 30000)
        deadline = time.monotonic() + max(250, min(wait, 30000 if chars else 300000)) / 1000
        output = bytearray()
        while True:
            remaining = max(0, int((deadline - time.monotonic()) * 1000))
            result = self.server.request("process/read", {
                "processId": pid, "afterSeq": self.cursors[session_id],
                "waitMs": remaining, "maxBytes": MAX_CAPTURE_BYTES - len(output),
            }, timeout=remaining / 1000 + 5)
            self.cursors[session_id] = result["nextSeq"] - 1
            for chunk in result["chunks"]:
                output.extend(base64.b64decode(chunk["chunk"]))
            if result.get("failure"):
                del self.cursors[session_id]
                raise RuntimeError(result["failure"])
            if result["closed"] or time.monotonic() >= deadline or len(output) >= MAX_CAPTURE_BYTES:
                break
        code = result.get("exitCode")
        meta = {"exit_code": code}
        if result["closed"]:
            del self.cursors[session_id]
            status = f"Process exited with code {code}"
        else:
            meta["session_id"] = session_id
            status = f"Process running with session ID {session_id}"
        text = output.decode(errors="replace")
        # Estimate tokens here. The registry applies the model's hard character cap.
        if max_output_tokens and len(text) > max_output_tokens * 4:
            text = text[:max_output_tokens * 4] + "\n[output truncated]"
            meta["truncated"] = True
        return ToolResult(code in (None, 0), f"{status}\nOutput:\n{text}", meta)

    def apply_patch(self, input):
        paths = re.findall(r"^\s*\*\*\* (?:Add File|Update File|Delete File|Move to): (.+)$", input, re.M)
        for path in paths:
            self.runtime._resolve(path.strip(), write=True)
        self.connect()
        session_id = self.start([self.binary, "--codex-run-as-apply-patch", input])
        result = self.write_stdin(session_id, yield_time_ms=30000)
        if "session_id" in result.metadata:
            result.ok = False  # The patch has not finished yet.
        else:
            result.output = result.output.partition("\nOutput:\n")[2]
            if result.ok:
                result.metadata["paths"] = paths
        return result


def update_plan(plan, explanation=None):
    if any(not item["step"].strip() or item["status"] not in STATUSES for item in plan):
        raise ValueError("Each step needs a description and a valid status")
    if sum(item["status"] == "in_progress" for item in plan) > 1:
        raise ValueError("At most one step can be in_progress")
    return ToolResult(True, "Plan updated", {"plan": plan, "explanation": explanation})


STATUSES = ["pending", "in_progress", "completed"]


def coding_tools(runtime):
    if runtime.commands is None:
        runtime.commands = Commands(runtime)
    commands = runtime.commands

    def view_image(path):
        if path.startswith(("http:", "https:", "data:")):
            raise ValueError("view_image requires a local path")
        return image_view(runtime, None, path)

    def schema(properties, *required):
        return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}

    string, boolean, number = {"type": "string"}, {"type": "boolean"}, {"type": "integer"}
    limits = {"yield_time_ms": number, "max_output_tokens": number}
    step = schema({"step": string, "status": {"type": "string", "enum": STATUSES}}, "step", "status")
    return [
        Tool("exec_command", "Run a command in the workspace. Start with rg and read only relevant lines with sed. "
             "Returns output or a session ID. Set tty=true for interactive input.",
             schema({"cmd": string, "workdir": string, "tty": boolean, "shell": string, "login": boolean, **limits}, "cmd"),
             commands.exec_command),
        Tool("write_stdin", "Send input to a running command. Omit chars to poll.",
             schema({"session_id": number, "chars": string, **limits}, "session_id"), commands.write_stdin),
        Tool("apply_patch", "Edit files with a Codex patch. Example input:\n*** Begin Patch\n*** Update File: file.txt\n"
             "@@\n-old\n+new\n*** End Patch\nAlso supports *** Add File: (+ lines), *** Delete File: and *** Move to:.",
             schema({"input": string}, "input"), commands.apply_patch),
        Tool("view_image", "Inspect a local image file.", schema({"path": string}, "path"), view_image),
        Tool("update_plan", "Update the task plan. At most one step may be in_progress.",
             schema({"plan": {"type": "array", "items": step}, "explanation": string}, "plan"), update_plan),
    ]
