# Ivon

Ivon is a terminal coding agent for Python 3.10+. The local CLI uses the packaged OpenAI Codex sandbox to run project tools under your operating system. Docker and a Codex account are unnecessary. On Linux the host must permit user namespaces. On macOS the helper uses Apple’s Seatbelt sandbox. The native sandbox tests exercise project access on Linux and macOS. Windows execution is unverified.

Install the standalone command from the public release wheel. The same wheel URL works with `pipx install`.

```sh
uv tool install https://github.com/LemonTree-Media-LLC/ivon-agent/releases/download/ivon-v0.2.0/ivon_agent-0.2.0-py3-none-any.whl
```

From a checkout, run `uv build` and install the wheel in `dist/`. Then run Ivon in the directory you want to work in. The first launch opens your browser to sign in to your Ivon account with Google; no key or environment variable is needed.

```sh
ivon
```

For now Ivon runs one model, Qwen 4, through Ivon's model service. The service takes only signed-in accounts: `ivon login` signs in (the first launch does it for you), `ivon logout` or `/logout` signs out, and the sign-in is kept in `~/.config/ivon/credentials.json`, readable only by you. Scripts using `ivon -p` need a sign-in made beforehand. The interactive model picker remains Qwen 4; print mode accepts provider/model overrides with your own provider credentials.

To use your own server that serves `qwen4` instead, set `QWEN_BASE_URL` or save it with `ivon config --provider qwen --qwen-base-url URL`; no account is needed then.

The first interactive launch asks whether to trust the current folder. Trust opens a persistent native session with project access. Declining exits. Ivon can run shell commands and edit files in its workspace without per-action approvals. Decisions are remembered per folder. Use `ivon trust` to revisit one. On normal exit a trusted session prints its resume command. Use `ivon --resume SESSION_ID` from the same trusted folder.

The terminal follows the OpenAI Codex TUI. Finished messages, commands and edits are printed into your terminal's own scrollback, so scrolling, selecting and copying work as usual. While Ivon is working, Enter steers the current task at the next safe step. Tab queues a new turn in the same chat. Use `/btw question` or `/side question` to ask separately using the earlier context, without tools or changes to the main conversation. Alt-Enter or Ctrl-J adds a line and Up recalls previous input. Esc or Ctrl-C interrupts a running turn at a step boundary and hands queued messages back for editing. Ctrl-D exits an idle session. Press `?` for the shortcuts.

Type `/` to filter the commands. `/model` (or F2) chooses the reasoning level, on or off. Alt-, and Alt-. step it, and `/model on` or `/model off` sets it directly. The choice is kept for the session and becomes the default for later launches. `/status` shows the configuration and token usage, `/diff` shows the git diff, `/new` starts a new chat, and a line that starts with `!` runs a shell command in the project.

```sh
ivon -p "List the tests and report what they cover"
printf 'Summarize the README' | ivon -p --output-format json
ivon -p "Run the unit tests" --max-steps 30 --nudge-steps 18
```

Plain print mode uses the same shell and file tools. It defaults to Qwen 4, with optional provider/model overrides. `--effort off` or `--effort on` sets the reasoning level for one run. Use `ivon --cwd path/to/project -p "task"` to run in a new folder without saving a trust decision. A saved refusal still blocks access. Without `--cwd`, print mode requires recorded trust. Output formats are `text`, `json` and newline-delimited `stream-json`. A failed run has a nonzero exit status.

Model credentials stay in the Ivon process. The project worker receives an allowlisted environment. Project tools can read and write the trusted project and scratch files under the platform sandbox policy. The launcher keeps settings and conversation state private. A sandbox setup failure stops the run.

For an execution service that supplies its own tools, `ivon runner -p --output-format stream-json --mcp-config /path/to/runner.json` starts the MCP-only agent. This entry point uses the caller's MCP servers and exposes no built-in filesystem or shell tools.

Both print modes accept `--provider`, `--model` (catalog alias or provider model ID), and `--effort`.
For MCP callers, `ivon -p --mcp-config ...` is an alias for `ivon runner -p --mcp-config ...`;
it preserves caller-owned system prompts, tool allowlists, saved history, and step/output limits.
`python -m ivon` runs the same CLI from a checkout. Provider keys come from the process environment.
Hosted model overrides do not require an Ivon account.

```sh
ivon runner -p "Find footage about barbering" --mcp-config /path/to/tools.json \
  --provider together --model deepseek-v4.1-flash --effort low --output-format stream-json
ivon runner -p "Find footage about barbering" --mcp-config /path/to/tools.json \
  --provider qwen --model qwen4 --qwen-base-url http://localhost:9000/v1 \
  --fallback-provider together --fallback-model deepseek-v4.1-flash --output-format stream-json
```

A different fallback model is opt-in: pass both `--fallback-provider` and `--fallback-model`, or set
`FALLBACK_PROVIDER` and `FALLBACK_MODEL`. DeepSeek V4.1 Flash is the recommended fallback for Ask Ivon;
GPT-6 Luna (`openai` / `gpt-6-luna`) is another supported option. The fallback's credentials must be present.
Fallback retries only an unavailable provider before any text or tool-call fragment has streamed;
invalid requests and partially streamed responses stay failures. It never re-executes completed tools.
Each fallback is reported on stderr and counted in `usage.fallback_calls` in MCP runner results.
Without an explicit model fallback, the original same-model platform failover policy remains in effect.

### Static site previews

Ask Ivon to preview a site folder with an `index.html` and relative, local scripts. It checks the page and scripts before sharing a loopback link. Each refresh replaces the snapshot (up to 512 web assets and 10 MiB). The preview stops on request, at terminal exit or after 30 minutes. Print mode leaves the link available until it expires. Remote hosts can set `IVON_PREVIEW_ORIGIN=https://{port}.example.com` to use an existing HTTPS port forwarder that preserves the path and response headers.

For browser checks, install `.[preview]` from the checkout and run `playwright install chromium` in the same environment. Ask Ivon to check before and after an edit or click a control. It returns screenshots and browser errors for inspection.

The repository's original agent-loop launchers, evaluations and MCP-only embedding API are documented under `docs/`.

The terminal adapts selected [OpenAI Codex](https://github.com/openai/codex) widgets to Ivon. The upstream license, notices and list of adaptations are in `agent_loop/licenses/codex/`.
