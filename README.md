# Ivon

Ivon is a terminal coding agent for Python 3.10+. The local CLI uses the packaged OpenAI Codex sandbox to run project tools under your operating system. Docker and a Codex account are unnecessary. On Linux the host must permit user namespaces. On macOS the helper uses Apple’s Seatbelt sandbox. The native sandbox tests exercise project access on Linux and macOS. Windows execution is unverified.

The package is `ivon-agent` and the command is `ivon`. `pipx install ivon-agent` works too.

```sh
uv tool install ivon-agent
ivon
```

Run Ivon in the directory you want to work in. The first launch opens your browser to sign in to your Ivon account with Google; no key or environment variable is needed. From a checkout, run `uv build` and install the wheel in `dist/`.

The unrelated `ivon-cli` package (Meta Ads) also installs a command named `ivon`. Install only one of them per tool directory or environment; `ivon --help` says which one you have.

On an Intel Mac, installing builds `rawpy` from source, which takes several minutes and needs Apple's Command Line Tools (`xcode-select --install`).

Ivon runs Qwen 4 by default, through Ivon's model service at `https://api.ivon.ai`. The service takes only signed-in accounts: `ivon login` signs in (the first launch does it for you), `ivon logout` or `/logout` ends the sign-in on the server and deletes it here, and the sign-in is kept in `~/.config/ivon/credentials.json`, readable only by you. Signing in sends this computer's name, such as "Ivon on studio", so that you can recognize it in your account. On a machine without a browser, open the link that `ivon login` prints on any other device and compare the code. Scripts using `ivon -p` or `ivon runner -p` need a sign-in made beforehand.

Other models run on your own provider key, taken from the environment, and need no Ivon account. The model picker lists the providers whose key is present. If the key of the saved provider is missing, the terminal opens on Qwen 4 with a notice, and nothing is sent until you type.

| Provider | Key | Models |
| --- | --- | --- |
| `qwen` | Ivon sign-in | `qwen4` |
| `together` | `TOGETHER_API_KEY` | `deepseek-v4.1-flash`, `kimi-k3`, `glm-5.3`, `glm-5.3-flash` |
| `fireworks` | `FIREWORKS_API_KEY` | `kimi-k3`, `glm-5.3`, `glm-5.3-flash`, `qwen-3.8-max`, `nemotron-lightning-3.5` |
| `anthropic` | `ANTHROPIC_API_KEY` | `claude-haiku-5-5` |
| `openai` | `OPENAI_API_KEY` | `gpt-6-luna`, `gpt-5.4-nano` |

To use your own server that serves `qwen4` instead, set `QWEN_BASE_URL` or save it with `ivon config --provider qwen --qwen-base-url URL`; no account is needed then.

`IVON_ENV_FILE` may name a file of `NAME=value` lines. It fills in variables that are unset or empty, and a saved server fills in `QWEN_BASE_URL` after that. A chosen server that cannot be used stops the run, and the prompt is never sent to Ivon's service instead: this covers a `QWEN_BASE_URL` that is still empty or is no HTTP(S) URL, an `IVON_ENV_FILE` that cannot be read or that names an address in a line of another form, `--qwen-base-url` with another provider, and saved settings that cannot be read. A key in the file goes only to the address in the file. A key that the environment already has is used instead of the file's, also for an address that the file names. To use Ivon's service, leave `QWEN_BASE_URL` unset.

The first interactive launch asks whether to trust the current folder. Trust opens a persistent native session with project access. Declining exits. Ivon can run shell commands and edit files in its workspace without per-action approvals. Decisions are remembered per folder. Use `ivon trust` to revisit one. On normal exit a trusted session prints its resume command. Use `ivon --resume SESSION_ID` from the same trusted folder.

A resumed conversation goes back to the provider and server it ran on, whatever the environment or the saved settings name now. If that is no longer possible, Ivon says why and stops. Only `--provider`, `--qwen-base-url` or `/model` sends it elsewhere, and the screen says where. The session file keeps the server's address without a user name, password or key; if the address named with your key is another one, set both to the session's server to continue there. A session from an earlier version does not say where it ran: the terminal sends nothing until you type, and `ivon -p` asks for one of the flags. [docs/PROVIDERS.md](https://github.com/LemonTree-Media-LLC/ivon-agent/blob/main/docs/PROVIDERS.md#where-a-prompt-goes) lists every address Ivon sends to.

The terminal follows the OpenAI Codex TUI. Finished messages, commands and edits are printed into your terminal's own scrollback, so scrolling, selecting and copying work as usual. While Ivon is working, Enter steers the current task at the next safe step. Tab queues a new turn in the same chat. Use `/btw question` or `/side question` to ask separately using the earlier context, without tools or changes to the main conversation. Alt-Enter or Ctrl-J adds a line and Up recalls previous input. Esc or Ctrl-C interrupts a running turn at a step boundary and hands queued messages back for editing. A wait for a provider's rate limit counts down on the screen and ends at once. Ctrl-D exits an idle session. Press `?` for the shortcuts.

Type `/` to filter the commands. `/model` (or F2) chooses the provider, model and reasoning level. Alt-, and Alt-. step the level, and `/model off` or `/model kimi-k3 low` sets it directly. The choice is kept for the session and becomes the default for later launches. `/status` shows the configuration and token usage, `/diff` shows the git diff, `/new` starts a new chat, and a line that starts with `!` runs a shell command in the project.

```sh
ivon -p "List the tests and report what they cover"
printf 'Summarize the README' | ivon -p --output-format json
ivon -p "Run the unit tests" --max-steps 30 --nudge-steps 18
```

Plain print mode uses the same shell and file tools. It defaults to Qwen 4, with optional provider/model overrides. `--effort` sets the reasoning level for one run: `off` or `on` for Qwen 4, and one of the model's own levels for the others. Use `ivon --cwd path/to/project -p "task"` to run in a new folder without saving a trust decision. A saved refusal still blocks access. Without `--cwd`, print mode requires recorded trust. Output formats are `text`, `json` and newline-delimited `stream-json`. A failed run has a nonzero exit status.

Model credentials stay in the Ivon process. The project worker receives an allowlisted environment. Project tools can read and write the trusted project and scratch files under the platform sandbox policy. The launcher keeps settings and conversation state private. A sandbox setup failure stops the run.

For an execution service that supplies its own tools, `ivon runner -p --output-format stream-json --mcp-config /path/to/runner.json` starts the headless agent with the caller's MCP servers. Add `--cwd path/to/project` for every tool of a normal Ivon session in its sandbox, or name `web_search` and `web_fetch` in `--allowed-tools` for those two alone ([docs/EMBED.md](docs/EMBED.md)).

Both print modes accept `--provider`, `--model` (catalog alias or provider model ID), and `--effort`.
For MCP callers, `ivon -p --mcp-config ...` is an alias for `ivon runner -p --mcp-config ...`;
it preserves caller-owned system prompts, tool allowlists, saved history, and step/output limits.
`python -m ivon` runs the same CLI from a checkout. Provider keys come from the process environment.
Hosted model overrides do not require an Ivon account. `ivon runner` ignores the saved provider and
model, and takes only addresses and `QWEN_` names from `IVON_ENV_FILE`: name them with the flags, or with `PROVIDER` and `MODEL`.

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

For browser checks, install `ivon-agent[preview]` and run `playwright install chromium` in the same environment. Ask Ivon to check before and after an edit or click a control. It returns screenshots and browser errors for inspection.

The repository's original agent-loop launchers, evaluations and MCP-only embedding API are documented under `docs/`.

The terminal adapts selected [OpenAI Codex](https://github.com/openai/codex) widgets to Ivon. The upstream license, notices and list of adaptations are in `agent_loop/licenses/codex/`.

Ivon is licensed under the Apache License 2.0. See `LICENSE` and `NOTICE`.
