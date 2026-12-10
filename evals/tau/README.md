# τ-bench through agent-loop

This bounded pilot compares explicit `qwen3.5-9b` and `qwen4` routes on six fixed
English text tasks (two each in airline, retail, telecom). All six come from the
released text-v1 50-task domain subsets. It is not a full leaderboard score.

From the repository root:

```bash
python3 -m evals.tau.prepare
TAU_DEADLINE=$(python3 -c "from datetime import datetime, timedelta, timezone; print((datetime.now(timezone.utc) + timedelta(hours=1)).isoformat())")
doppler run --no-fallback -p workspace -c dev -- \
  env QWEN_BASE_URL=http://172.17.0.1:9000/v1 \
  python3 -m evals.tau.hour \
    --campaign "$PWD/evals/runs/campaigns/tau-hour-$(date -u +%Y%m%dT%H%M%SZ)" \
    --deadline-utc "$TAU_DEADLINE"
```

The internal URL is for the current Lemon server's Docker bridge. Other hosts
must supply a container-reachable endpoint exposing chat, models and tokenize.
Use `--check-only` to validate without starting scored conversations. Commit
tested changes before running: the runner requires a clean revision.

The command above sets a one-hour deadline after source preparation. Container
setup, tests, preflight and both scored lanes share that budget. The controller
stops both lanes at the deadline and starts no further containers. For a different
budget, pass another future timezone-aware value to `--deadline-utc`.

Everything runs through the existing `run.sh` containers. Setup installs the
pinned upstream `uv.lock` in an isolated environment inside each container.
Production services remain online; active GPU qualification/cutover jobs block
launch. Qwen API and OpenAI simulator credentials come from Doppler.

## Protocol

- Upstream v2.0.0, commit `989d3285ae669e49503324bdb9981bf14fccedeb`.
- Native `agent_loop`, native registry/recovery/provider, and persistent history.
  Domain schemas replace shell/filesystem tools. The native `done` tool sends a
  conversational reply; it does not end the whole customer interaction.
- τ-bench owns actual tool execution, user simulation, final state and official
  reward calculation. Reference goals/actions are never passed to the agent.
- Native multiple-tool batches are dispatched sequentially to τ, in their native
  execution order. The model does not get another decision between those calls.
- Published English binding/data hashes are verified. Reference actions must run
  successfully and pass state checks before the models start.
- User: `openai/gpt-5.5`, reasoning low. Seed 42, one trial, 200 conversation
  steps, 60 native steps per reply. Sampling: temperature 0.6, top-p 0.95,
  top-k 20, seed 0, thinking enabled, output 2048, context 32768.
- Context counts come from each selected deployment's authenticated chat
  tokenizer, with 128 safety tokens. Native history rollover policy is retained.
  This avoids treating large tool-schema byte counts as token counts.
- Nine minutes per simulation, 590 seconds per task process including scoring,
  3000 seconds per model lane. Two lanes run concurrently; one conversation per
  model. Dependency setup and preflight precede the benchmark timer.
- Native transport retries remain 3 with the native 600-second request timeout;
  the separate task process cap terminates overruns. No task retries.
- Official `EvaluationType.ALL` and task reward bases are preserved. Selected
  tasks primarily use database or environment assertions; empty communication
  requirements do not create extra judge calls. Semantic judge remains gpt-5.5;
  the pinned optional NL judge remains gpt-5.4-mini-2026-03-17.

## Interruption and recovery

SIGINT, SIGTERM and controller timeouts preserve completed grades and partial
summaries, mark unfinished lanes interrupted, and stop only owned containers.
Each precheck/lane has a unique image tag. Exact IDs and their inspected original
`Config.Image` are persisted in `container-ownership-*.json`; manifests and
campaign state record the ledger path. Unfinished tasks remain in the six-task
end-to-end denominator.

SIGKILL or host failure bypasses controller cleanup. For recovery, read the
ledger, inspect each recorded ID, and stop a surviving container only if its
original image exactly equals that job's recorded image tag:

```bash
docker inspect --format '{{.Id}} {{.Config.Image}} {{.State.Running}}' CONTAINER_ID
docker stop --time 2 CONTAINER_ID
```

An image-ID or ancestor match alone does not establish ownership because
unrelated tags can share an image. Cleanup failures remain explicit in the ledger.

## Saved results

`evals/runs/tau-hour/MODEL/STAMP/` holds manifests, exact recipes, incremental
summaries, full event traces, native histories, ungraded simulations, reward
components, usage and logs. The campaign contains preflight, reference-state
validation and a machine-readable paired comparison. The shared result index
discovers both model lanes through `campaign.json`.

The bounded end-to-end rate always uses all six tasks. Completed failures,
timeouts, native errors and ungraded results are separately reported; partial
success is never presented as an official benchmark score. Current deployment
hardware differs: Qwen 3.5 runs on CPU while Qwen 4 runs on GPU. Timing differences
and time limits prevent treating this as an isolated model-quality ranking.

Published frontier results are contextual references only. Comparing agent-loop
with Claude Code or Codex products requires separate matched runs of those
agents, and comparing frontier models requires the same task IDs and protocol.

Tests: `AGENT_TARGET=test AGENT_ENTRYPOINT=python AGENT_ENV_FILE=/dev/null ./run.sh
-m evals.tau.bootstrap unittest tests.test_tau_adapter tests.test_tau_hour tests.test_tau_context -v` (one shell line).
