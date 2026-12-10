# Ivon

Ivon is an interactive terminal coding agent. Each session runs in a Linux Docker container. The host launcher requires Docker, Bash and Python 3.10 or newer. The release has been tested on Linux. Persistent sessions require Docker to share a host Unix socket with the container.

Install the standalone command from the public release wheel. The same wheel URL works with `pipx install`.

```sh
uv tool install https://github.com/wyddiecurlin/agent-loop/releases/download/ivon-v0.1.0/ivon_agent-0.1.0-py3-none-any.whl
```

From a checkout, run `uv build` and install the wheel in `dist/`. Start Docker, configure a model provider, then run Ivon in the directory you want to work in.

```sh
export PROVIDER=openai
# Supply OPENAI_API_KEY through your environment or secret manager.
ivon
```

Use `ivon config --provider openai --model MODEL_ID` to save model defaults for future launches. For a self-hosted model use `ivon config --provider qwen --model MODEL_ID --qwen-base-url URL`. Environment variables and per-invocation flags override these defaults.

The first interactive launch asks whether to trust the current folder. Trust opens a persistent session with write access to that folder. Declining starts a disposable session in an empty `/work`. Ivon can run shell commands and edit files in its workspace without per-action approvals. Decisions are remembered per folder. Use `ivon trust` to revisit one. On normal exit a trusted session prints its resume command. Use `ivon --resume SESSION_ID` from the same trusted folder.

Enter sends a message or queues one while a turn is running. Alt-Enter adds a line, Up recalls previous input, and Page Up scrolls the transcript. Type `/` to filter available commands, use the arrow keys to select one, or press `?` for shortcuts. F2 or `/settings` opens the provider, model and thinking controls. Esc or Ctrl-C interrupts a running turn at a step boundary. Ctrl-D exits an idle session.

```sh
ivon -p "List the tests and report what they cover"
printf 'Summarize the README' | ivon -p --output-format json
ivon -p "Run the unit tests" --max-steps 30 --nudge-steps 18
```

Print mode uses the same shell and file tools. It honors the folder's recorded trust and defaults to an isolated workspace for unknown folders. Output formats are `text`, `json` and newline-delimited `stream-json`. A failed run has a nonzero exit status.

The first launch builds the included runtime image and needs network access. Provider configuration and credentials come from the host environment. Self-hosted Qwen accepts `PROVIDER=qwen`, `MODEL` and a container-reachable `QWEN_BASE_URL`. An explicitly selected `IVON_ENV_FILE` is also supported. Container shell tools run as an unprivileged user. The launcher protects its private session state and rejects overlapping project mounts.

The repository's original agent-loop launchers, evaluations and MCP-only embedding API are documented under `docs/`.

The terminal adapts selected [OpenAI Codex](https://github.com/openai/codex) widgets to Ivon. The upstream license, notices and list of adaptations are in `agent_loop/licenses/codex/`.
