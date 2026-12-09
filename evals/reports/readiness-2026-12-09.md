# Benchmark readiness — December 9, 2026

The recommended persistent-session/managed-credential and Terminal-Bench changes passed their integration checks and were merged into `main` at `352d19d`. The unified collection adds 29 entries across five areas: 10 agent-loop runners, 10 model-endpoint runners, and 9 clearly marked references. See [coverage](coverage-2026-12-09.md) and [commands](../README.md).

## Validation, not model quality

| Check | Result |
|---|---|
| Benchmark orchestration tests | 11 passed |
| Terminal/GAIA adapter tests | 35 passed |
| HumanEval reference solutions | 164/164 |
| MBPP reference solutions | 500/500 |
| WebQA reference grading | 5/5 |
| Terminal-Bench 2.0 oracle, `make-mips-interpreter` | 1/1 reward; zero ungraded trials |
| Real EvalScope loader/client/scorer against synthetic endpoint | Image and video requests passed; literal `qwen4` model field verified |
| Explicit judge configuration and credential redaction | Passed |
| Ten endpoint benchmark definitions | Loaded using pinned evaluator revision |
| BFCL dependencies | Imported successfully; PyTorch 2.15.0 CPU, no CUDA runtime |
| Agent and evaluator container builds | Passed |
| Repository boundary lint and patch whitespace | Passed |

The earlier branch integration also passed credential backend/database/runtime checks, persistent Docker session lifecycle checks, provider and Anthropic transport tests, sandbox checks, grader checks, voice tests, and headless/MCP/context/image regression tests. Raw logs are on Lemontree in `memory/qwen4-hosting/notes/agent-loop-benchmarks-20261209/`.

Canonical runs and the synthetic endpoint validate the harness; they are **not Qwen 4 scores**. Their artifacts live under `evals/runs/*/canonical/`, with original early development artifacts retained separately. Native canonical validation covers the full vendored splits; the Terminal-Bench oracle covers only one task.

## Comparisons

Every entry names frontier comparison targets and a comparison source. OpenAI `gpt-6.2-sol` / `gpt-6.2-astra` and Google `gemini-4-neon` were verified against the connected accounts' model catalogs. Anthropic credentials and an exact API model ID are still needed for local Claude runs.

The [published baseline file](../baselines/published.json) contains 18 dated numerical records for GPT-6.2 Sol, Claude Opus 5.5, and Gemini 4 Neon across six benchmarks. These are provider-published results with source and protocol annotations, not measurements from this repository. Other suites retain leaderboard links and explicit live comparison profiles; missing local results remain missing. The [historical index](../baselines/historical.json) preserves six existing local result files and their checksums.

The comparison command requires identical clean code, recipe, completion, and task membership before presenting paired deltas. Different harnesses, input budgets, judges, split versions, or unverified endpoint sample membership prevent a matched-comparison label.

## Deployment and remaining prerequisites

The production preflight still advertised only `qwen3.5-9b`; it rejected `qwen4` before inference. No model or speech service was stopped. Full Qwen 4 reruns and matched frontier results remain pending deployment and dataset preparation. No background inference or recurring benchmark job has been scheduled.

Harbor datasets are pinned by immutable digest. `fetch` uses four-task batches, retries interrupted transfers, fills Harbor's content-addressed cache, and exports task definitions plus hashes into `evals/data/harbor/`. Each completed download has a `download-manifest.json`. Task definitions do not include every task's Docker image or external resource.

LVBench needs full local videos. Video-MME v2 uses official archived media with subtitles disabled. TVBench currently selects the 536-question action-counting subset. Full BFCL v4 needs a SerpAPI key, and CharXiv uses a recorded GPT-6.2 Astra judge. Terminal-Bench 4.1 needs separately provisioned task GPUs. Nine reference-only suites still need adapters, environments, or verified task access; invoking them fails explicitly.

After deployment, start with the small smoke profiles, then run the original full suite using `doppler run -p workspace -c dev -- ./evals.sh matrix existing --limit 0`. Concurrency defaults to one; every Qwen run checks model identity and the qualification-job state. The runner never changes serving defaults or stops services.
