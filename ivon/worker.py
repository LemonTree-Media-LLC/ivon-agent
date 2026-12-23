"""Private stdio tool worker launched inside the platform sandbox."""
from contextlib import nullcontext
from dataclasses import asdict
import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path
import sys

from agent_loop.coding import coding_tools
from agent_loop.runtime import DockerRuntime, MAX_CAPTURE_BYTES, RunResult
from agent_loop.tools import DONE_TOOL, Tool, ToolCall, build_registry


class Workspace(DockerRuntime):
    def __init__(self, scratch):
        super().__init__(scratch)
        self.cwd = Path.cwd()
        self._mounts = [{"container_path": str(self.cwd), "read_only": False}]
        self._control_socket = self._sandbox = None

    def search_result(self, ref, query):
        from agent_loop.embed import SavedResults
        path = Path(ref)
        if path.parent != self.root or not path.match("tool-result-*.txt") or path.is_symlink():
            raise ValueError("use the saved result path from this session")
        text = self.read_bytes(ref, max_bytes=MAX_CAPTURE_BYTES).decode(errors="replace")
        return SavedResults({ref: text}).search(ref, query)

    def _mount_identity(self, path):
        return nullcontext()

    def run(self, command, *, cwd=None, timeout_s=30.0, env=None):
        if os.name != "nt":
            return super().run(command, cwd=cwd, timeout_s=timeout_s, env=env)
        # Windows selectors cannot wait on anonymous pipes. Bounded readers
        # keep stdout and stderr draining while the main thread enforces limits.
        started = time.monotonic()
        workdir = self._resolve(cwd) if cwd else self.cwd
        with subprocess.Popen(command, shell=True, cwd=workdir, env={**os.environ, **(env or {})},
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
            events = queue.Queue(maxsize=4)
            stopping = threading.Event()
            def drain(index, stream):
                while not stopping.is_set():
                    chunk = stream.read1(65536)
                    while not stopping.is_set():
                        try:
                            events.put((index, chunk), timeout=0.1)
                            break
                        except queue.Full:
                            pass
                    if not chunk:
                        break
            for index, pipe in enumerate((child.stdout, child.stderr)):
                threading.Thread(target=drain, args=(index, pipe), daemon=True).start()
            output = [bytearray(), bytearray()]
            left, ended = MAX_CAPTURE_BYTES, 0
            timeout = truncated = False
            try:
                while ended < 2:
                    remaining = started + timeout_s - time.monotonic()
                    if remaining <= 0:
                        raise queue.Empty()
                    index, chunk = events.get(timeout=remaining)
                    if not chunk:
                        ended += 1
                        continue
                    output[index].extend(chunk[:left])
                    if len(chunk) > left:
                        truncated = True
                        break
                    left -= len(chunk)
                if not truncated:
                    child.wait(timeout=max(0, started + timeout_s - time.monotonic()))
            except (queue.Empty, subprocess.TimeoutExpired):
                timeout = True
            finally:
                stopping.set()
                if timeout or truncated:
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(child.pid)], capture_output=True)
                    child.kill()
            stdout, stderr = (b.decode(errors="replace") for b in output)
            return RunResult(None if timeout else child.wait() or int(truncated), stdout, stderr,
                             timeout, time.monotonic() - started, truncated)


def serve(scratch):
    runtime = Workspace(scratch)
    try:
        search = Tool("search_result", "Search saved output by exact text. Use the full Saved to path as ref.",
                      {"type": "object", "properties": {"ref": {"type": "string"}, "query": {"type": "string"}},
                       "required": ["ref", "query"]}, runtime.search_result)
        serve_tools(build_registry(runtime, extra=[*coding_tools(runtime), search]))
    finally:
        runtime.teardown()


def serve_tools(registry):
    public = {s["name"]: {"name": s["name"], "inputSchema": s["parameters"], "description": s["description"]}
              for s in registry.schema() if s["name"] != DONE_TOOL}
    for line in sys.stdin.buffer:
        request = json.loads(line)
        if "id" not in request:
            continue
        method = request.get("method")
        response = {"id": request["id"], "jsonrpc": "2.0"}
        if method == "initialize":
            response["result"] = {"protocolVersion": request["params"]["protocolVersion"], "capabilities": {"tools": {}},
                                  "serverInfo": {"name": "ivon-workspace", "version": "1"}}
        elif method == "ivon/preview":
            from .preview import snapshot
            try:
                response["result"] = snapshot(request["params"]["folder"])
            except (OSError, ValueError, TypeError) as error:
                response["error"] = {"code": -32602, "message": str(error)}
        elif method == "tools/list":
            response["result"] = {"tools": list(public.values())}
        elif method == "tools/call" and request["params"]["name"] in public:
            params = request["params"]
            result = registry.execute(ToolCall(str(request["id"]), params["name"], json.dumps(params["arguments"])))
            response["result"] = {"content": [], "structuredContent": asdict(result), "isError": not result.ok}
        else:
            response["error"] = {"code": -32601, "message": "Unknown workspace method or tool"}
        print(json.dumps(response, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    serve(sys.argv[1])
