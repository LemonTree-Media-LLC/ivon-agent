# Ivon

Ivon is a terminal coding agent for Python 3.10+. The local CLI uses the packaged OpenAI Codex sandbox to run project tools under your operating system. Docker and a Codex account are unnecessary. On Linux the host must permit user namespaces. On macOS the helper uses Apple’s Seatbelt sandbox. The native sandbox tests exercise project access on Linux and macOS. Windows execution is unverified.

Install the standalone command from the public release wheel. The same wheel URL works with `pipx install`.

```sh
uv tool install https://github.com/LemonTree-Media-LLC/ivon-agent/releases/download/ivon-v0.2.0/ivon_agent-0.2.0-py3-none-any.whl
```

From a checkout, run `uv build` and install the wheel in `dist/`. Configure a model provider, then run Ivon in the directory you want to work in.

```sh
export PROVIDER=openai
# Supply OPENAI_API_KEY through your environment or secret manager.
ivon
```

Use `ivon config --provider openai --model MODEL_ID` to save model defaults for future launches. For a self-hosted model use `ivon config --provider qwen --model MODEL_ID --qwen-base-url URL`. Environment variables and per-invocation flags override these defaults.

The first interactive launch asks whether to trust the current folder. Trust opens a persistent native session with project access. Declining exits. Ivon can run shell commands and edit files in its workspace without per-action approvals. Decisions are remembered per folder. Use `ivon trust` to revisit one. On normal exit a trusted session prints its resume command. Use `ivon --resume SESSION_ID` from the same trusted folder.

Enter sends a message or queues one while a turn is running. Alt-Enter adds a line, Up recalls previous input, and Page Up scrolls the transcript. Type `/` to filter available commands, use the arrow keys to select one, or press `?` for shortcuts. F2 or `/settings` opens the provider, model and thinking controls. Esc or Ctrl-C interrupts a running turn at a step boundary. Ctrl-D exits an idle session.

```sh
ivon -p "List the tests and report what they cover"
printf 'Summarize the README' | ivon -p --output-format json
ivon -p "Run the unit tests" --max-steps 30 --nudge-steps 18
```

Print mode uses the same shell and file tools. First run `ivon trust` interactively in a new project. Headless runs require recorded trust. Output formats are `text`, `json` and newline-delimited `stream-json`. A failed run has a nonzero exit status.

Model credentials stay in the Ivon process. The project worker receives an allowlisted environment. Project tools can read and write the trusted project and scratch files under the platform sandbox policy. The launcher keeps settings and conversation state private. A sandbox setup failure stops the run.

For an execution service that supplies its own tools, `ivon runner -p --output-format stream-json --mcp-config /path/to/runner.json` starts the MCP-only agent. This entry point uses the caller's MCP servers and exposes no built-in filesystem or shell tools.

The repository's original agent-loop launchers, evaluations and MCP-only embedding API are documented under `docs/`.

The terminal adapts selected [OpenAI Codex](https://github.com/openai/codex) widgets to Ivon. The upstream license, notices and list of adaptations are in `agent_loop/licenses/codex/`.
