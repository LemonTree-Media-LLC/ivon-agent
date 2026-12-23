# Embedding: headless, MCP-only

`python -m agent_loop -p` runs one turn on the host, like `claude -p`, with no container
and no built-in tools. The model's only tools are the MCP tools it is handed, plus `done`.
RGBA Pro runs it as "Ask Ivon" on the self-hosted Qwen. Code: `agent_loop/embed.py`
(CLI and `run_headless`), `agent_loop/mcp.py` (the MCP client).

## Keys

No `.env`: keys and provider settings live in Doppler. On this Mac use `workspace/dev_mac`
(inherits `workspace/dev`, with `QWEN_BASE_URL=https://api.lemontree.media/v1`); on lemontree,
`workspace/dev`. `doppler run -p workspace -c dev_mac -- ./run.sh "..."` for the container
(run.sh forwards the keys by name), the same prefix for `-p` runs.

## Setup

One command from the repo root (the `.pth` lets any cwd run `-m agent_loop`):

    uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt \
      && echo "$PWD" > "$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')/agent-loop.pth"

On an Apple Silicon Mac with an Intel `uv`, name an arm64 interpreter
(`--python cpython-3.12-macos-aarch64-none`) or the wheels come out x86_64.

## Call

    PROVIDER=qwen QWEN_BASE_URL=http://lemontree:9000/v1 .venv/bin/python -m agent_loop \
      -p "what does Thrash say about barbering?" --output-format stream-json \
      --mcp-config mcp.json --allowed-tools "mcp__rgba__find,mcp__rgba__get,mcp__rgba__transcript" \
      --thinking off --max-output-tokens 2048 --history-in h.json --history-out h.json

| flag | |
|---|---|
| `-p, --print PROMPT` | the prompt; `-p ""` reads stdin |
| `--output-format json\|stream-json` | one result object (default), or events |
| `--mcp-config FILE\|JSON` | repeatable; merged |
| `--allowed-tools`, `--allowedTools` | comma/space list, globs (`mcp__rgba__*`); default every MCP tool |
| `--system-prompt-file`, `--system-prompt`, `--append-system-prompt` | the first two replace the default |
| `--max-steps N` | Maximum model steps per prompt. Defaults to 100. |
| `--nudge-steps N` | Send one reminder after N completed steps. N must be positive and less than `--max-steps`. Defaults to 60% of the limit, rounded down, with a minimum of one. A one-step run skips the reminder. |
| `--max-output-tokens`, `--thinking on\|off` | |
| `--max-tool-output CHARS` | per MCP result; default a quarter of the window (8k chars on Qwen 9B) |
| `--history-in`, `--history-out` | the messages list; `--history-out` always holds everything |
| `--tool-history auto\|keep\|drop` | earlier turns' tool calls and results: `auto` keeps them while they fit, else sends prompts and answers only |

Exit 0 when the run ended with `done`, 1 when it did not, 2 for a refused or malformed
request (nothing started). stderr is logs, including each MCP server's stderr.
In-process: `from agent_loop.embed import run_headless` takes the same options as
keyword arguments and an `on_event` callback, and returns the result plus `messages`.

## Steering an in-process task

Create one `TurnControl()` from `agent_loop.embed` per call and pass it to
`run_headless(..., control=control)`. From another thread call
`control.send(session, action, text)` with the `init` event's session ID.
An expired or different ID raises `ValueError`.

- `steer` returns `waiting`. A `steer` event lists the messages sent with the next model request.
- `queue` saves a later prompt in `control.queued`. After the run, start each as a new turn with the returned history.
- `side` returns an independent answer using the earlier conversation, without tools.
- `interrupt` requests a stop. Return queued and undelivered (`control.pending`) messages to the user for editing.

## Events (stream-json, one JSON object per line)

    {"type":"init","provider","model","tools":[...],"session"}
    {"type":"tool_use","id","name","input"}
    {"type":"tool_result","id","name","ok","ms","content":"<first 2000 chars>","images":N}
    {"type":"text","delta"}          the done() answer as it streams
    {"type":"result","ok","answer","stop_reason","steps","ms","usage","calls","session","error"?}

`done` itself is not reported as a tool. `result.answer` is authoritative: the text
deltas can repeat if the model's first `done` is rejected. `json` prints the result
object alone.

## MCP config

    {"mcpServers": {
      "rgba": {"command": "editing-core", "args": ["--project", "pitch-maker", "mcp"], "env": {...}},
      "web":  {"type": "http", "url": "https://.../mcp", "headers": {"Authorization": "..."}}}}

Either kind may add `timeout` (one call, default 120 s) and `startup_timeout` (spawn,
initialize and `tools/list`, default 60 s), in seconds. A stdio server inherits this
process's environment plus `env`. Tools are named `mcp__<server>__<tool>`. Text content
is joined; images are attached the way `image_view` attaches them, batched under the
model's image limit (4 on Qwen 9B); `isError` is a failed tool result. A server that
will not start fails the run.

## Safety model

The container exists to stop a model-written command reaching the host. Here there are
no model-written commands: no shell, no filesystem, no web, no `image_view` of a path,
and `--allowed-tools` naming any of them is refused before anything starts. What the
model can do is exactly what the MCP servers expose, so the servers are the boundary:
give it read tools, and it can only read. This is why `-p` needs no container, and why
it must never grow a built-in tool.

`mcp.py` is the host's way to the world in this mode, as `runtime.py` is inside the
container: it spawns the configured servers, talks to HTTP ones, and reads and writes
the files named on the command line. Nothing on the container path imports it.
`tests/test_headless.py` holds the lint rule with that exception named.
