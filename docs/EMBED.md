# Embedding: headless

`ivon runner -p` (`python -m agent_loop -p` from a checkout) runs one turn on the host, like `claude -p`, with no container.
The caller decides what the model may use, and every run also has `done`:

| Call | Tools |
| --- | --- |
| `--mcp-config FILE` | The MCP tools it lists |
| `--allowed-tools web_search,web_fetch,...` | Ivon's own web tools too. Only their full names count, and they need no workspace |
| `--cwd FOLDER` | Every tool of a normal Ivon session too: shell, files, images, plan, web and site preview |

`--cwd` needs the `ivon` command. The tools are the ones of `ivon -p` in the same folder: its commands and file access run in
the same OS sandbox, without network or model keys, and a folder whose trust the user refused stays closed.
`--allowed-tools` narrows any of this. `mcp__agent_loop__start_agent`, by its full name, lets the run start fresh agents with the
same tools, one at a time and at most eight, such as a reviewer that has not seen how the work came about. Their calls count
in `usage`.

`web_search` reads `BRAVE_SEARCH_API_KEY`, and `PARALLEL_SEARCH_API_KEY` for when Brave fails. Both web tools work from the
runner's own process, so a runner behind a firewall needs a way out. With `prompt`, `web_fetch` makes one more model call.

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
| `--nudge-steps N` | Send one progress reminder after N completed steps. N must be positive and less than `--max-steps`. By default a run gets three, after 30%, 60% and 85% of the limit (rounded down, at least one). Each asks the model to write and save the result before gathering more, and stays in the conversation so that the model keeps it in view and the server can reuse the prompt. A one-step run gets none. |
| `--max-output-tokens N` | Output limit of one step, reasoning included. Defaults to the model's own (12,288 for Qwen 4), and to a quarter of the window when that is less. Qwen 4 below about 8,000 is cut off while it reasons in a long run. |
| `--thinking on\|off` | |
| `--effort LEVEL` | Reasoning level. Qwen 4 takes `off`, `low`, `on` (the same as `high`) and `xhigh`. In four writing runs each, `low` contradicted itself or its sources twice and the default did not. |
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
- `interrupt` requests a stop, which also ends a wait for a rate limit. Return queued and undelivered (`control.pending`) messages to the user for editing.

## Events (stream-json, one JSON object per line)

    {"type":"init","provider","model","tools":[...],"session"}
    {"type":"usage","usage","calls","failed_attempts","refused_attempts"}  after every model call, before its tool_use, and after every failed attempt
    {"type":"tool_use","id","name","input"}
    {"type":"tool_result","id","name","ok","ms","content":"<first 2000 chars>","images":N}
    {"type":"text","delta"}          the done() answer as it streams
    {"type":"result","ok","answer","stop_reason","steps","ms","usage","calls","failed_attempts","refused_attempts","session","error"?}

`stop_reason` is `done` for a normal finish and the only one with `ok` true. `tools_withdrawn` means the
model kept repeating the same calls after a warning, so Ivon left it only `done`: `answer` holds what it then said, `error`
says that the task may be unfinished, and the exit status is 1. Reading a result again after a summary removed
it is no repeat, up to 5 times per result. The others are `stalled`, `max_steps` and `error`.

`usage` is the total of the run so far, not a difference, with the fields of `result.usage`,
and counts summaries and image batches too. A caller can stop a run on `usage.cost_usd`.
When `calls` rises and the tokens do not, the provider reported no usage for that call;
when tokens rise and the cost does not, the model has no price in the catalog (Qwen on our
own servers is priced at zero).

`failed_attempts` is the run's total of provider requests that failed: retried, given up on, or
covered by a fallback (`usage.fallback_calls` is part of it). `calls` counts finished calls only,
so requests sent = `calls` + `failed_attempts`. A request Ivon refuses before sending it is not
counted. A provider may bill a failed request without saying so, and no cost here includes it, so
a ceiling on `usage.cost_usd` is approximate: leave a margin that grows with `failed_attempts`.

`refused_attempts` is the part of `failed_attempts` that a provider turned away before any output,
with HTTP 400, 401, 402, 403, 404, 405, 412, 413, 422 or 429. It is never more than `failed_attempts`.
Timeouts, dropped connections, streams that broke off, 408 and every 5xx are not in it, because the
model may have started. So the attempts that may have cost something are
`failed_attempts - refused_attempts`. No provider states outright that a refused request is free;
`PROVIDERS.md` has what they do say.

Ivon retries three times by default (`AGENT_MAX_RETRIES`). It waits as long as `Retry-After` asks, and
all waits of one model call together take at most 120 s (`AGENT_MAX_RETRY_WAIT_S`). A wait that would pass that, or
`x-should-retry: false`, ends the retries at once. A 429 without the header
waits 5, 15 and 45 s, and other failures 1, 2 and 4 s. A fallback is asked first, without waiting.

`done` takes `answer` and `completed`. The first `completed: false` before half of `--max-steps` is
refused once, with the number of steps left; the second one ends the run.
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

The container exists to stop a model-written command reaching the host. Without `--cwd` there
are no model-written commands here: no shell, no filesystem, no `image_view` of a path, and
`--allowed-tools` naming any of them is refused before anything starts. The model can do what the
MCP servers expose, so give it read tools, and it can only read. The web tools refuse private
addresses. A caller that does not name them gets no web access. With `--cwd` the model does write commands,
and the OS sandbox of a normal session is the boundary (`ivon/native.py`).

`mcp.py` is the host's way to the world in this mode, as `runtime.py` is inside the
container: it spawns the configured servers, talks to HTTP ones, and reads and writes
the files named on the command line. Nothing on the container path imports it.
`tests/test_headless.py` holds the lint rule with that exception named.
