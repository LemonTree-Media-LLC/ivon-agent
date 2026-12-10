# Agent-loop benchmark collection

Start here for **image understanding, video understanding, agent capability, terminal work, and coding**. The catalog keeps existing regressions, runnable upstream benchmarks, and research references in one place. A reference entry is deliberately not marked runnable. Measured Qwen comparisons and their deployment caveats are linked from the agent handoff below.

See the [coverage matrix](reports/coverage-2026-12-09.md) and [validation report](reports/readiness-2026-12-09.md).

For bounded paired runs, use the [Terminal-Bench short suite](tbench/README.md) or
the [τ-bench six-task English pilot](tau/README.md). Both execute the actual agent-loop
and preserve model selectors, frozen tasks, transcripts, failures and comparisons.

For saved results and cross-agent consumption, read the [agent handoff](reports/AGENT_HANDOFF.md). The live `runs/index/index.json` includes completed and partial results, provenance, diagnostics, all raw artifact paths, campaign status and frontier references; `runs/index/runs.jsonl` has one record per run. Refresh with `python3 -m evals.result_index` or run the read-only exporter continuously with `--watch 60`.

## Run from the repository root

```bash
./evals.sh list                         # suites, area, engine, and what is measured
./evals.sh list image
./evals.sh doctor                       # local tools and credential presence; no secrets
./evals.sh setup                        # pinned Harbor + separate CPU evaluator image
./evals.sh plan humaneval --model qwen4 --limit 0
./evals.sh matrix core --dry-run

# Server: inject credentials at execution time. No keys in commands or tracked files.
doppler run -p workspace -c dev -- ./evals.sh preflight --model qwen4
doppler run -p workspace -c dev -- ./evals.sh run humaneval --model qwen4 --limit 0
doppler run -p workspace -c dev -- ./evals.sh run terminal-bench-2 --model qwen4 --limit 5
doppler run -p workspace -c dev -- ./evals.sh run mmmu-pro --model qwen4 --limit 5

# Repeat the identical suite/subset with --model qwen35 or a frontier profile.
./evals.sh compare evals/runs/humaneval/qwen35/RUN evals/runs/humaneval/qwen4/RUN
./evals.sh baselines terminal-bench-4
```

`run` defaults to a **five-sample smoke run**, not a full published score. `--limit 0` requests the full configured split. EvalScope applies limits per subset; the actual sample count is in its report. `--concurrency 1` is the shared-production default, capped at two. Qwen profiles set **both `MODEL` and `QWEN_MODEL`**, disable provider fallback, and send the literal `model: qwen4` or `model: qwen3.5-9b`. Preflight checks the catalog and response model identity. It refuses Qwen runs during the existing GPU qualification job, and never starts/stops model services.

The older `./evals.sh --dataset humaneval ...` interface is unchanged. HumanEval and MBPP retain 60-step defaults; Harbor tasks default to 200. `--max-steps` overrides explicitly. The internal agent regression always runs all eight cases. WebQA retains its own 8-turn, 60-second, 2048-token, thinking-off protocol. The `existing` matrix contains HumanEval, MBPP, WebQA, the eight agent regressions, and Terminal-Bench 2.0:

```bash
doppler run -p workspace -c dev -- ./evals.sh matrix existing --limit 0
```

## Organization

| Path | Purpose |
|---|---|
| `catalog/suites.json` | Versions, immutable Harbor dataset digests, official sources, metrics, scope, setup notes |
| `catalog/models.json` | Explicit Qwen routes and frontier provider profiles; credential variable names only |
| `profiles/` | Existing-suite, broad smoke, frontier, and multimodal comparison matrices |
| `baselines/historical.json` | Checksummed index of previous local scores in `results/` |
| `baselines/published.json` | Dated, sourced frontier scores with protocol caveats |
| `adapters/` | Pinned upstream evaluator in a separate CPU container |
| `tbench/` | Agent-loop's Harbor integration, used for terminal, repository coding, and GAIA |
| `tau/` | Native agent-loop bridge and bounded paired τ-bench v2.0.0 English pilot |
| `data/` | Existing vendored datasets; ignored downloaded datasets under `cache/` and `harbor/` |
| `runs/SUITE/MODEL/TIMESTAMP/` | Manifest, exact recipe/commit, preflight evidence, stdout, trace, structured summary, upstream reports |
| `reports/` | Curated validation and comparison reports suitable for review |

## Coverage and what the score means

| Area | Agent-loop / runnable endpoint suites | Additional collected references |
|---|---|---|
| Image | MMMU-Pro (10 options), MathVista, OCRBench v2, RealWorldQA, CharXiv | Chartography |
| Video | Video-MME v2, LVBench, TVBench action counting | Original Video-MME |
| Agent | GAIA and the six-task τ-bench v2.0.0 English pilot through agent-loop; BFCL v4 endpoint capability; internal WebQA and agent regressions | BrowseComp, legacy tau2/tau3 leaderboards, OSWorld 2.1, Agents' Last Exam, AutomationBench |
| Terminal | Terminal-Bench 2.0 and 4.1.0, plus the short 2.1 subset, through agent-loop | Version-specific official leaderboard |
| Coding | HumanEval, MBPP, SWE-bench Verified, SWE-bench Pro public Harbor conversion, BigCodeBench Hard through agent-loop; LiveCodeBench v6 endpoint capability | FrontierCode 2.0 |

**Endpoint suites measure the model using the upstream harness.** They do not execute agent-loop's tool-selection scaffold. Harbor and native suites execute agent-loop itself. GAIA enables image, web, filesystem, and shell tools; web search credentials must be supplied. The native τ pilot integrates the user simulator and domain environments for six fixed English tasks. Desktop interaction and proprietary work environments still need dedicated adapters/resources. Their references remain visible without representing those integrations as completed.

Terminal-Bench **4.1.0 includes GPU tasks**. The launcher requires `--harbor-environment` selecting separately provisioned capacity. It does not lend the production inference GPU to task containers. A CPU subset is a different benchmark scope; never present its score as the full 66-task result. Terminal-Bench 2.0 is the 89-task historical rerun and is pinned separately.

## Compare against frontier models

Every catalog entry names OpenAI and Anthropic comparison targets and an official comparison source. The OpenAI profiles default to account-verified `gpt-6.2-sol` and `gpt-6.2-astra`; Google endpoint runs default to account-verified `gemini-4-neon`. Optional environment selectors override them. Anthropic requires its API key and an exact model ID:

```bash
# Configure these non-secret selectors in the environment or Doppler.
export BENCH_OPENAI_MODEL=gpt-6.2-sol
export BENCH_ANTHROPIC_MODEL=YOUR_EXACT_ANTHROPIC_API_MODEL_ID

doppler run -p workspace -c dev -- ./evals.sh run humaneval --model frontier-openai --limit 5
doppler run -p workspace -c dev -- ./evals.sh run humaneval --model frontier-anthropic --limit 5
```

Current published references include **GPT-6.2 Sol, Claude Opus 5.5, and Gemini 4 Neon**. OpenAI and Google IDs were checked against the connected accounts on December 9. Anthropic credentials are currently absent, so its results here remain published references. An optional `frontier-google` profile accepts `BENCH_GOOGLE_MODEL` plus `GEMINI_API_KEY` for endpoint suites; agent-loop does not yet have a native Google provider. `core` and `frontier` use the available OpenAI comparison profile; `multimodal` adds Google. Each matrix preflights all selected models before launching tasks. Full frontier suites can incur substantial API/compute costs; use the five-sample default to establish a valid protocol first.

Published scores and local runs are distinct. The report records split/version, harness, reasoning budget, frame/subtitle settings, judge, quantization where known, and retrieval date. Sources are benchmark owners and model-provider reports. A missing measured frontier score is **missing**, never zero or an estimated result. For suites without numeric records here, use their official leaderboard and run the frontier profiles on the same local subset.

`compare` prints both local summaries plus available published context. It emits a paired numeric delta only after verifying clean identical code, protocol, completion, and task membership. EvalScope aggregate reports can be displayed, but are not labeled matched until per-sample identity is established. Use the upstream report for its per-category and non-linear metrics. Do not combine raw accuracy and Video-MME v2's grouped score.

## Data and preparation

`./evals.sh fetch terminal-bench-2` downloads official task definitions to `evals/data/harbor/` in resumable four-task batches. Each complete export includes a manifest of upstream task hashes. Harbor also maintains a content-addressed cache. Native HumanEval, MBPP, and WebQA data are already vendored. Endpoint datasets download to `evals/data/cache/` on first execution. Large video files are not committed to Git.

For **LVBench**, obtain full videos using the [official instructions](https://github.com/zai-org/LVBench#download) and place `<YouTube ID>.mp4` files in `evals/data/cache/datasets/lvbench/videos/`. The adapter retains the full timeline and sends a 1 FPS hint. Respect its noncommercial research license and source-media rights. For **Video-MME v2**, the configured archive track uses official archived media with subtitles disabled; the public-URL smoke track is a different configuration. Preserve source membership and archive hashes for a formal score. No silent frame trimming or subtitle addition is permitted to make a model fit.

CharXiv uses the same explicit GPT-6.2 Astra judge for all candidate models and requires `OPENAI_API_KEY`. `BENCH_JUDGE_MODEL` overrides its exact ID. The judge is recorded in each recipe; these scores are not directly equivalent to the original published judge protocol and can have judge-model bias.

Full BFCL v4 needs `SERPAPI_API_KEY` for its two web-search categories; the runner checks it before inference and passes it by environment name. TVBench currently selects the 536-question `action_count` subset; it is not the full ten-subset benchmark. `catalog/evalscope-metadata.json` records the pinned evaluator’s default splits, subsets, metrics, and options; `suites.json` records our explicit overrides.

LiveCodeBench is pinned to `release_v6`, not `latest`. Its data overlaps earlier model training periods; it is a reproducible historical slice, not proof of post-training generalization. SWE-bench Pro's 731-task Harbor conversion is not automatically the current V2 leaderboard split. Keep those distinctions when interpreting published scores.

## Validate without inference

```bash
python3 -m unittest discover -s tests -p test_benchmark_suite.py -v
./evals.sh run humaneval --canonical --limit 0
./evals.sh run mbpp --canonical --limit 0
./evals.sh run webqa --canonical --limit 0
./evals.sh run terminal-bench-2 --canonical --limit 1
```

A canonical run checks the grader, not Qwen. Frameworks are pinned in the catalog and evaluator Dockerfile. Raw failures, ungraded tasks, missing media, setup errors, and wrong-model responses remain visible and must be resolved before reporting quality comparisons.

## Full serial campaigns

`python3 -m evals.campaign --checkout PATH --output PATH --model qwen35` runs all configured full splits serially and records every reference/setup blocker. Use a clean detached checkout at a recorded commit so later main-branch changes cannot change the experiment. `--plan` creates the reviewable queue without inference. The controller resumes completed work, retains failed runs, and reports ungraded trials explicitly. Use `--retry-failed` only after resolving the cause. Verified external prerequisites can be recorded with `--block SUITE=REASON` and cleared with `--clear-block SUITE`.

The December 9 Qwen 3.5 campaign uses the user service `agent-loop-qwen35-full-20261209` and stores its live report at `evals/runs/campaigns/qwen35-full-20261209/campaign.md` (JSON alongside). Its code is pinned at `a2975d3`; its model requests explicitly select `qwen3.5-9b`. The controller adopts the already-running full HumanEval run, then starts the remaining suites without concurrent benchmark inference.

```bash
systemctl --user status agent-loop-qwen35-full-20261209
journalctl --user -u agent-loop-qwen35-full-20261209 -n 30 --no-pager
cat evals/runs/campaigns/qwen35-full-20261209/campaign.md
systemctl --user stop agent-loop-qwen35-full-20261209
```

Only benchmark subprocesses/containers are stopped by cancellation or resource guards. The controller never changes serving units. It keeps a 20 GiB free-space reserve and stops its work if the existing GPU qualification unit activates. These are guardrails for a shared production host, not a reservation of all its available capacity. Full repository/terminal suites can take days at concurrency one.

The service command and secret-free launch manifest are saved in the campaign directory. Credentials are injected with `doppler run --no-fallback -p workspace -c dev`; no key values enter the launch manifest. After the service has stopped, the same command resumes the queue. The initial media prerequisites remain explicit: Video-MME v2's official compressed archives total 97.84 GiB before extraction, LVBench needs full local videos, BFCL needs its search key, and Terminal-Bench 4.1 needs separate task GPUs.
