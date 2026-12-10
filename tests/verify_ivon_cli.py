# AI_OWNED
"""Live smoke test of an installed wheel, with Docker, tmux and a configured model.

Run on the host: PROVIDER=qwen MODEL=qwen4 QWEN_BASE_URL=... python3 -m tests.verify_ivon_cli
"""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from uuid import uuid4


def verify(base: Path) -> None:
    cli = shutil.which("ivon")
    if not cli:
        raise RuntimeError("Install the Ivon wheel before running this test")
    project = base / "sample"
    project.mkdir()
    (project / "marker.txt").write_text("violet-429\n")
    env = {**os.environ, "XDG_STATE_HOME": str(base / "state"), "XDG_CONFIG_HOME": str(base / "cfg")}
    socket = "ivon-test-" + uuid4().hex

    def tmux(*args, check=True):
        return subprocess.run(["tmux", "-L", socket, "-f", "/dev/null", *args], env=env, cwd=project,
                              text=True, capture_output=True, check=check)

    def wait_screen(text, timeout=90, *, present=True):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            screen = tmux("capture-pane", "-p").stdout
            if (text in screen) == present:
                return
            time.sleep(0.2)
        raise AssertionError(f"Unexpected terminal state for {text!r}:\n{screen}")

    def send(text):
        tmux("send-keys", "-l", text)
        tmux("send-keys", "Enter")

    def headless(*args):
        return subprocess.run([cli, *args], env=env, cwd=project, capture_output=True,
                              text=True, check=True, timeout=240)

    result = headless("-p", "Use shell_run to run pwd. Return just that path.", "--output-format", "json")
    assert "/work" in json.loads(result.stdout)["answer"]
    try:
        tmux("new-session", "-d", "-x", "112", "-y", "32", cli)
        wait_screen("Trust folder?")
        send("n")
        wait_screen("Isolated container")
        tmux("send-keys", "-l", "/mod")
        wait_screen("Choose the model and thinking setting")
        tmux("send-keys", "Enter")
        wait_screen("Session settings")
        tmux("send-keys", "F2")
        wait_screen("? for shortcuts")
        tmux("send-keys", "-l", "?")
        wait_screen("input history")
        tmux("send-keys", "-l", "?")

        send("Reply with exactly the word tangerine.")
        wait_screen("• tangerine")
        send("What fruit did you just name? Use only the same word.")
        # Wait for a distinct second response; the first remains in the transcript.
        deadline = time.monotonic() + 90
        while tmux("capture-pane", "-p").stdout.lower().count("• tangerine") < 2:
            if time.monotonic() > deadline:
                raise AssertionError(tmux("capture-pane", "-p").stdout)
            time.sleep(0.2)
        wait_screen("• Working", present=False)
        tmux("send-keys", "C-d")
        tmux("new-session", "-d", "-s", "trust", cli, "trust")
        wait_screen("Trust folder?")
        send("y")
        deadline = time.monotonic() + 10
        while tmux("has-session", "-t", "trust", check=False).returncode == 0:
            if time.monotonic() > deadline:
                raise AssertionError("Trust command did not exit")
            time.sleep(0.1)
        result = headless("-p", "Read marker.txt with fs_read and write its exact content to copy.txt with fs_write.",
                          "--output-format", "json")
        assert json.loads(result.stdout)["ok"] and (project / "copy.txt").read_text().strip() == "violet-429"
        session = re.search(r"Saved session ([0-9a-f-]{36})", result.stderr)[1]
        result = headless("--resume", session, "-p", "Which value did we just copy? Use conversation history.",
                          "--output-format", "stream-json")
        events = [json.loads(line) for line in result.stdout.splitlines()]
        assert events[-1]["ok"] and "violet-429" in events[-1]["answer"]
        print("Passed: trust, isolated workspace, settings, two interactive turns, project edits and resume.")
    finally:
        tmux("kill-server", check=False)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="iv-") as folder:
        verify(Path(folder))
