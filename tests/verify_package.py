# AI_OWNED
"""Install built artifacts into fresh environments and drive the `ivon` command they provide.

    python3 -m tests.verify_package dist/*.whl dist/*.tar.gz --python 3.10 --python 3.14 [--sandbox]

The model is a local server speaking the three wires Ivon uses, so no key, account or paid call is
involved. --sandbox also runs `ivon -p` through the native project sandbox of this machine.
"""
import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import zlib

FAKE_MCP = Path(__file__).resolve().with_name("fake_mcp.py")
KEY = "fake-provider-key-0123456789"
WIRES = (("together", "kimi-k3"), ("together", "deepseek-v4.1-flash"), ("together", "glm-5.3"), ("fireworks", "kimi-k3"),
         ("anthropic", "claude-haiku-5-5"), ("openai", "gpt-6-luna"))


def png(width: int = 64, height: int = 48) -> str:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = (b"\0" + b"\xff\0\0" * width) * height
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")).decode()


class Model(BaseHTTPRequestHandler):
    """Runs the script in the prompt: `call TOOL ARGS` calls one tool, then answers `finished`."""
    requests: list[tuple[str, dict]] = []

    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/tokenize"):
            count = len(json.dumps(body)) // 4
            return self.reply({"count": count, "tokens": [1] * count, "max_model_len": 32768})
        Model.requests.append((self.path, body))
        text = json.dumps(body)
        if "please refuse" in text:
            sent = self.headers.get("X-Api-Key") or self.headers.get("Authorization", "").removeprefix("Bearer ")
            return self.reply({"error": {"message": f"Invalid key {sent}", "type": "auth"}}, 401)
        tools = body.get("tools") or []
        if not tools:
            message = {"role": "assistant", "content": "HANDOFF: the user wants the script finished."}
            return self.reply({"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                               "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                               "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}})
        prompt = next((line for line in reversed(self.prompts(body)) if line.startswith("call ")), None)
        if prompt and not any(mark in text for mark in ('"role": "tool"', '"tool_result"', '"function_call_output"')):
            _, name, args = prompt.split(" ", 2)
            return self.stream(name, args)
        self.stream("done", json.dumps({"answer": "finished"}))

    @staticmethod
    def prompts(body: dict) -> list[str]:
        lines = []
        for item in body.get("messages") or body.get("input") or []:
            content = item.get("content") if item.get("role") == "user" else None
            parts = content if isinstance(content, list) else [{"text": content}]
            lines += [line for part in parts for line in str(part.get("text") or "").splitlines()]
        return lines

    def reply(self, value: dict, status: int = 200):
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def stream(self, tool: str, args: str):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        wire = "messages" if self.path.endswith("/messages") else "responses" if self.path.endswith("/responses") else "chat"
        for event in getattr(self, wire + "_events")(tool, args):
            name = f"event: {event['type']}\n" if wire != "chat" else ""
            self.wfile.write(f"{name}data: {json.dumps(event)}\n\n".encode())
        if wire == "chat":
            self.wfile.write(b"data: [DONE]\n\n")

    # Each wire's shortest valid stream for one tool call.
    def chat_events(self, tool, args):
        def chunk(delta, finish=None):
            return {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        yield chunk({"role": "assistant", "tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                                          "function": {"name": tool, "arguments": args}}]})
        yield chunk({}, "tool_calls")
        yield {**chunk({}), "choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}}

    def messages_events(self, tool, args):
        yield {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": "m", "content": [],
                                                    "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 100, "output_tokens": 1}}}
        yield {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_1", "name": tool, "input": {}}}
        yield {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": args}}
        yield {"type": "content_block_stop", "index": 0}
        yield {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 10}}
        yield {"type": "message_stop"}

    def responses_events(self, tool, args):
        item = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": tool, "arguments": args, "status": "completed"}
        response = {"id": "resp_1", "object": "response", "created_at": 0, "model": "m", "status": "in_progress", "output": [],
                    "parallel_tool_calls": True, "tool_choice": "auto", "tools": []}
        yield {"type": "response.created", "sequence_number": 0, "response": response}
        yield {"type": "response.output_item.added", "sequence_number": 1, "output_index": 0,
               "item": {**item, "arguments": ""}}
        yield {"type": "response.output_item.done", "sequence_number": 2, "output_index": 0, "item": item}
        yield {"type": "response.completed", "sequence_number": 3, "response": {
            **response, "status": "completed", "output": [item],
            "usage": {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 10,
                      "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 110}}}


def check(condition: bool, what: str, detail: object = "") -> None:
    if not condition:
        raise AssertionError(f"{what}: {str(detail)[-1500:]}")


def drive(bin_dir: Path, version: str, url: str, home: Path, sandbox: bool) -> list[str]:
    """Every headless behaviour a caller depends on, through the installed command only."""
    cli, passed = str(bin_dir / "ivon"), []
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "XDG_CONFIG_HOME": str(home / "cfg"), "XDG_STATE_HOME": str(home / "state"),
           "AGENT_MAX_RETRIES": "0", "FALLBACK": "none", "FAKE_MCP_PNG": png()}
    keys = {name: KEY for name in ("TOGETHER_API_KEY", "FIREWORKS_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY")}
    hosts = {"TOGETHER_BASE_URL": url, "FIREWORKS_BASE_URL": url, "OPENAI_BASE_URL": url, "ANTHROPIC_BASE_URL": url.removesuffix("/v1")}
    mcp = json.dumps({"mcpServers": {"fake": {"command": str(bin_dir / "python"), "args": [str(FAKE_MCP)]}}})

    def ivon(*args, extra=None, cwd=home):
        done = subprocess.run([cli, *args], env={**env, **(extra or {})}, cwd=cwd, capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, timeout=120)
        check(KEY not in done.stdout + done.stderr, f"a key was printed by ivon {args[0]}")
        check("Traceback" not in done.stderr, f"ivon {args} left a stack trace", done.stderr)
        return done

    def runner(prompt, *args, extra=None):
        Model.requests.clear()
        done = ivon("runner", "-p", prompt, "--mcp-config", mcp, "--output-format", "stream-json", *args, extra=extra)
        return done, [json.loads(line) for line in done.stdout.splitlines()]

    check(ivon("--version").stdout.strip() == f"ivon {version}", "ivon --version")
    check(sorted(p.name for p in bin_dir.glob("ivon*")) == ["ivon"], "the only command installed is ivon")
    passed.append("version")

    qwen = ("--qwen-base-url", url)
    done, events = runner("say hello", *qwen)
    check(done.returncode == 0 and events[-1]["answer"] == "finished" and events[-1]["usage"]["input_tokens"] == 100, "text", done)
    done, events = runner('call mcp__fake__echo {"text": "hi"}', *qwen)
    check(done.returncode == 0 and "echo: hi" in json.dumps(events) and events[-1]["steps"] == 2, "tool call", done)
    usage = [event for event in events if event["type"] == "usage"]
    check([event["calls"] for event in usage] == [1, 2] and usage[-1]["usage"] == events[-1]["usage"], "usage after each call", done)
    done, events = runner("call mcp__fake__picture {}", *qwen)
    check(done.returncode == 0 and "data:image/" in json.dumps(Model.requests[-1]), "image", done)
    done, events = runner("please refuse", *qwen)
    check(done.returncode == 1 and events[-1]["stop_reason"] == "error" and "401" in events[-1]["error"], "provider error", done)
    check((events[-1]["calls"], events[-1]["failed_attempts"]) == (0, 1), "failed attempts", done)
    done = ivon("runner", "-p", "say hello")
    check((done.returncode, done.stderr) == (2, "ivon: not signed in; run ivon login\n"), "no sign-in and no server", done)
    passed += ["qwen4 text", "tool call", "image", "provider error"]

    long = home / "history.json"
    long.write_text(json.dumps([{"role": role, "content": f"{n} " + "word " * 4000} for n in range(12) for role in ("user", "assistant")]))
    done, events = runner("say hello", *qwen, "--history-in", str(long), extra={"CONTEXT_WINDOW_TOKENS": "32768"})
    check(done.returncode == 0 and any(not body.get("tools") for _, body in Model.requests), "compaction asked for a handoff", done)
    check("HANDOFF" in json.dumps(Model.requests[-1]), "compaction kept the handoff", done)
    check([e["calls"] for e in events if e["type"] == "usage"] == list(range(1, len(Model.requests) + 1)), "usage counts the handoff", done)
    passed.append("compaction")

    for provider, model in WIRES:
        done, events = runner("call mcp__fake__picture {}", "--provider", provider, "--model", model, "--effort", "low", extra={**keys, **hosts})
        check(done.returncode == 0 and events[-1]["answer"] == "finished", f"{provider} {model}", done)
        pictured = any(f'"type": "{kind}"' in json.dumps(Model.requests[-1]) for kind in ("image_url", "image", "input_image"))
        check(pictured != (model == "glm-5.3"), f"{model} gets a picture only if it can see", Model.requests[-1])
        done, events = runner("say hello", "--provider", provider, "--model", model, extra=hosts)
        check(done.returncode == 1 and "_API_KEY is not set" in events[-1]["error"] and not Model.requests, f"{provider} without a key", done)
        done, events = runner("please refuse", "--provider", provider, "--model", model, extra={**keys, **hosts})
        check(done.returncode == 1 and events[-1]["stop_reason"] == "error", f"{provider} {model} refused", done)
        passed.append(f"{provider}/{model}")
    done, _ = runner("say hello", "--provider", "together", "--model", "kimi-k3", "--effort", "off", extra={**keys, **hosts})
    check(done.returncode == 1 and "takes these reasoning levels: low, high, max" in done.stdout and not Model.requests, "effort check", done)
    passed.append("effort check")

    if sandbox:
        project = home / "project"
        project.mkdir()
        (project / "marker.txt").write_text("violet-429\n")
        info = project.stat()
        key = hashlib.sha256(os.fsencode(project.resolve()) + f"/{info.st_dev}/{info.st_ino}".encode()).hexdigest()
        check(ivon("-p", "hi", cwd=project).returncode != 0, "an untrusted folder is refused")
        (home / "cfg/ivon/projects").mkdir(parents=True, exist_ok=True)
        (home / "cfg/ivon/projects" / key).write_text("trusted\n")
        for args, extra in (((), {"QWEN_BASE_URL": url}), (("--provider", "together", "--model", "kimi-k3", "--effort", "low"), {**keys, **hosts})):
            Model.requests.clear()
            tool, arg = ("shell_run", "command") if sys.platform == "linux" else ("exec_command", "cmd")
            prompt = f"call {tool} " + json.dumps({arg: "cat marker.txt; env"})
            done = ivon("-p", prompt, "--output-format", "json", *args, extra=extra, cwd=project)
            sent = json.dumps(Model.requests[-1]) if Model.requests else ""
            check(done.returncode == 0 and "violet-429" in sent, f"ivon -p {args}", (done, sent[-300:]))
            check(KEY not in sent, "the project shell cannot see a key")
        passed.append("ivon -p in the sandbox")
    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifacts", nargs="+", type=Path)
    parser.add_argument("--python", action="append", help="Python version to install into; repeatable")
    parser.add_argument("--resolution", default="highest", choices=("highest", "lowest-direct"))
    parser.add_argument("--sandbox", action="store_true")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for artifact in args.artifacts:
        version = artifact.name.split("-")[1].removesuffix(".tar.gz")
        for python in args.python or [f"{sys.version_info[0]}.{sys.version_info[1]}"]:
            with tempfile.TemporaryDirectory(prefix="ivon-package-") as tmp:
                venv, home = Path(tmp, "venv"), Path(tmp, "home")
                home.mkdir()
                exe = venv / "bin/python"
                kind = "--no-managed-python" if "/" in python else "--managed-python"  # a version names uv's own build
                subprocess.run(["uv", "venv", "-q", kind, "--python", python, str(venv)], check=True)
                subprocess.run(["uv", "pip", "install", "-q", "--python", str(exe), "--resolution", args.resolution, str(artifact.resolve())], check=True)
                subprocess.run(["uv", "pip", "check", "-q", "--python", str(exe)], check=True)
                passed = drive(venv / "bin", version, f"http://127.0.0.1:{server.server_port}/v1", home, args.sandbox)
                print(f"ok   {artifact.name}  Python {python}  {', '.join(passed)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
