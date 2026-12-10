# Terminal-Bench 2.0 through Harbor

## One-hour comparison

`evals/profiles/terminal-hour.json` pins six short Terminal-Bench 2.1 tasks and the
Qwen 3.5/Qwen 4 comparison. The December 10 prepared campaign, including frozen
task hashes, oracle validation, logs, and comparison JSON, is at
`evals/runs/campaigns/terminal-hour-20261210/`.

From its clean tested checkout, rerun the prepared comparison with:

```bash
QWEN_BASE_URL=http://172.17.0.1:9000/v1 doppler run --no-fallback -p workspace -c dev -- \
  python3 -m evals.tbench.hour \
  --campaign /home/mdeng/Documents/agent-loop/evals/runs/campaigns/terminal-hour-20261210 \
  --oracle-job /home/mdeng/Documents/agent-loop/evals/runs/campaigns/terminal-hour-20261210/oracle/oracle-initial \
  --harbor /home/mdeng/Documents/agent-loop/evals/runs/campaigns/qwen35-terminal-coding-20261209/bin/harbor
```

The runner verifies every task hash and all six reference grades before model
requests. Both model lanes run concurrently, one task at a time per model, with
180 seconds for execution, 120 seconds for grading, and 180 seconds for setup.
It reserves the final 90 seconds of the one-hour window for shutdown and evidence
collection. Each rerun receives a new timestamped results directory; the campaign
comparison files point to the latest run. Use `--validate-only` for a read-only
task/oracle check.

For a new campaign, check out the profile's upstream revision, then run
`python3 -m evals.tbench.prepare_hour --source /path/to/terminal-bench-2-1 --output /path/to/campaign`.
This copies the six tasks, records every file hash, and creates `oracle-config.json`.
Run that configuration with Harbor's oracle agent first; all six grades must pass
before `evals.tbench.hour` will start model calls. Preparation preserves instructions,
solutions, environments, and verifiers byte for byte and changes only timeouts.

The adapter now passes the model's context budget and output reserve into the loop.
It preserves the task's history and stops requests that exceed its conservative
context estimate. It does not perform within-task summarization. Context stops,
timeouts, failed grades, and unfinished tasks remain visible in the full six-task
denominator. Different deployment hardware makes this a system comparison, not an
isolated model-speed measurement.

[Harbor](https://harborframework.com) builds each task's own container, installs an
agent into it, runs it against the task instruction, then grades the container in a
place the agent never had. This directory makes our loop that agent.

```bash
uv tool install harbor                  # once, on the host; needs Docker
harbor --version

# from the repo root, so `evals.tbench.agent` is importable
PROVIDER=qwen MODEL=qwen4 PYTHONPATH=. harbor run -d hello-world@1.0 --model qwen/qwen4 --agent evals.tbench.agent:AgentLoop
PYTHONPATH=. harbor run -d terminal-bench/terminal-bench-2@latest -i "*/regex-log" -i "*/overfull-hbox" --agent evals.tbench.agent:AgentLoop -n 4
PYTHONPATH=. harbor run -d terminal-bench/terminal-bench-2@latest --agent evals.tbench.agent:AgentLoop -n 4
```

Inject credentials through Doppler in the launching environment. A legacy `.env` remains a fallback; a shell prefix
or Harbor flag overrides them, in this order: `--ae KEY=VALUE`, then the shell, then
`.env`, then `--model provider/name` for the model itself.

```bash
PYTHONPATH=. harbor run -d terminal-bench/terminal-bench-2@latest \
    --agent evals.tbench.agent:AgentLoop --model fireworks/kimi-k3 \
    --ak max_steps=300 -i "*/fix-git" -i "*/regex-log" -i "*/extract-elf"
```

`-i` picks tasks by name (a glob against `terminal-bench/<name>`, repeatable; `-x` excludes). `-o dir` is
where the run is written, `jobs/` by default. `--ak max_steps=N` is the loop's step
budget (default 200). One directory per trial under the job:

| file | what |
|---|---|
| `verifier/reward.txt` | the score, written by the task's tests |
| `agent/result.json` | the loop's own result: stop reason, steps, usage, answer |
| `agent/trace.log` | the loop's stderr trace |
| `agent/transcript.json` | every message, for reading a failure |
| `agent/instruction.md` | the task as the loop saw it |

To score a job the way `./evals.sh` reports a run, and to put two models side by side:

```bash
python3 -m evals.tbench.summarize jobs/tb2-qwen3.5-9b jobs/tb2-glm-5.3-flash
```

It reads each trial's result and the task's `task.toml` from Harbor's cache, and prints
pass@1 with a 95% interval, the split by difficulty and category, stop reasons, tokens
and cost, and which tasks only one of the jobs passed. `--json` keeps it as a record.

Run `--agent oracle` on the same dataset first. It plays the reference solution and
must score ~100%; it is the `--canonical` check of this benchmark.

## What is different from ./evals.sh

The HumanEval harness owns the container and the grader. Here Harbor owns both, and
`entry.py` documents what changes as a result: the runtime root is the task's
directory rather than `/work`, the `.git` our runtime creates is removed afterwards,
there is no `sandbox` user so nothing drops privileges, and the entry script exits 0
so a run that ran out of steps is still graded on what it left behind.

## Picking tasks

2.0 has 89 tasks with a `difficulty` field: 4 easy, 55 medium, 30 hard. Categories
with short, non-interactive tasks are `file-operations`, `data-processing`,
`debugging` and `mathematics`. `system-administration` and anything named `qemu-*`,
`mailman`, `nginx-*` or `*-ssh` expect a live terminal or a running service, which
a one-shot `shell_run` cannot drive; expect those to fail on the scaffold, not the
model. The current release (4.0) has no easy tier at all and expert estimates of 1 to
60 hours per task; leave it until 2.0's medium tier is cleared.

For Qwen 4, pass `--model qwen/qwen4` explicitly. This sets both `MODEL` and `QWEN_MODEL`; the provider sends `"model": "qwen4"` in every chat request. Verify the endpoint's model catalog and a synthetic reply first: a configured model name alone is not proof that the new backend is serving. For a matched baseline use `--model qwen/qwen3.5-9b` with identical task IDs, step budget, sampling settings, and concurrency.
