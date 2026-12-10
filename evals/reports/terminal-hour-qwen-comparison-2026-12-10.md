# One-hour Qwen terminal comparison

Completed: **Qwen 3.5 0/6; Qwen 4 4/6**. The corrected attempt took 24.7 minutes; elapsed time including the diagnostic restart was 30.7 minutes. Finished 2026-12-10T04:44:44.343102+00:00, before the original 2026-12-10T05:14:00.833013+00:00 deadline.

This is a fixed short-task test of the current deployed systems: Qwen 3.5 runs on CPU and Qwen 4 on GPU. It is not a hardware-controlled model-quality comparison or an official Terminal-Bench leaderboard score.

| Task | Qwen 3.5 | Qwen 4 |
| --- | --- | --- |
| fix-git | Timeout, fail | Pass |
| raman-fitting | Timeout, fail | Timeout, fail |
| prove-plus-comm | Timeout, fail | Pass |
| constraints-scheduling | Timeout, fail | Pass at time limit |
| openssl-selfsigned-cert | Timeout, fail | Pass |
| cobol-modernization | Timeout, fail | Timeout, fail |

Ungraded: Qwen 3.5 0; Qwen 4 0. All six tasks remain in each denominator.

Qwen 4 completed the Coq proof in 28.2 seconds, Git recovery in 43.3 seconds, and certificate creation in 73.1 seconds of agent execution. Its scheduling work passed even though execution reached the time limit. COBOL migration left a program that crashed (`slice.end` instead of a valid slice attribute); Raman fitting did not leave the required `results.json`.

## Protocol

Terminal-Bench 2.1, upstream commit `12b7565679ce5006230b820666353673a133db93`, with six tasks selected before model scores. All six reference solutions passed. Instructions, verifiers, solutions and environment files were preserved; only timeout settings changed.

One scored attempt per task per model; one concurrent task per model. Agent execution 180 seconds, verifier 120 seconds, agent setup and environment build 180 seconds each. Both models used explicit API selectors, 32K context, 2,048 output tokens per request, thinking enabled, temperature 0.6, seed 0, and a 60-step limit. The supervisor retained the original one-hour deadline and reserved time for cleanup.

The adapter now passes its context guard and output reserve into the loop. It can stop oversized requests while retaining task history; it does not summarize a task in progress. Timed-out attempts are graded on their remaining work.

## Reliability and provenance

An independent review identified a collector bug with empty agent result files. Both first attempts were stopped, preserved as diagnostic data, and restarted under the corrected collector before interpreting scores. Task membership and budgets were unchanged. The first attempt is excluded from this comparison; no raw results were overwritten.

Validation passed: 38 adapter checks, 12 context tests, four collector tests (including empty/partial output cases), nine results-index tests, 12 benchmark-runner tests, repository lint, and frozen task hash verification. The strict comparison gate confirmed identical clean code revisions, recipes, and task membership, with no ungraded trials. The corrected collector also handled real timeouts with valid verifier grades. The shared exporter now supports multiple models in one campaign and labels expected incomplete timeout output without treating it as a collection failure.

Benchmark code: `08a588a9e9b2a56a428da2768039e82af5c782ad`. Subset SHA-256: `337e65f05f824c96aa1bb38326e868758cbb09504f1e4ec26eb9f878f3454f2b`.

This six-task, single-attempt pilot is too small for precise general ranking. Its protocol differs from the earlier Terminal-Bench 2.0 run. Missing final usage counters on interrupted agents must not be interpreted as zero tokens or zero compute cost.

## Reproduce and inspect

See [the runnable recipe](../tbench/README.md#one-hour-comparison) and [machine-readable results](terminal-hour-qwen-comparison-2026-12-10.json).

- Campaign: `/home/mdeng/Documents/agent-loop/evals/runs/campaigns/terminal-hour-20261210`
- Raw results and failure audit: `comparison.json` plus per-model timestamped folders listed there.
- Frozen task membership and file hashes: `selection.json`.
- Reference validation: `oracle-readiness.json` and `oracle/oracle-initial/`.
- Earlier diagnostic attempt: `diagnostic-attempt-20261210T041401Z/`.
- Shared live index: `evals/runs/index/index.json`.

Upstream: [Terminal-Bench 2.1](https://github.com/harbor-framework/terminal-bench-2-1).
