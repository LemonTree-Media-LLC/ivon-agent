# Qwen 3.5 versus Qwen 4: bounded τ-bench pilot

Collected at the original deadline. Campaign state: interrupted (expected cutoff). Updated 2026-12-10T06:40:15.189773+00:00.

| Model | Passed / selected | Completed conversations | Serving errors | Timeouts | Window cutoff | Not started | Other errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen3.5-9b | 0 / 6 | 0 | 1 | 2 | 1 | 2 | 0 |
| qwen4 | 5 / 6 | 6 | 0 | 0 | 0 | 0 | 0 |

The table reports bounded end-to-end completion. A request failure or unfinished conversation does not establish the model’s completed-task accuracy. Qwen 3.5 runs on CPU with a 300-second request deadline; Qwen 4 runs on the RTX 3090 Ti. Production remained online.

| Task | Qwen 3.5 | Qwen 4 |
|---|---|---|
| retail / 83 | serving_error | passed |
| airline / 16 | timeout | passed |
| telecom / [mobile_data_issue]airplane_mode_on\|data_mode_off[PERSONA:None] | timeout | passed |
| retail / 85 | window_cutoff | passed |
| airline / 40 | not_started | passed |
| telecom / [mms_issue]break_app_storage_permission\|data_usage_exceeded[PERSONA:Easy] | not_started | failed |

Qwen 4's failed MMS case exposed an incomplete diagnosis: it restored the messaging app's storage permission but did not investigate the plan's data allowance or add the required 2 GB. It transferred the customer to a human while MMS still failed. The official evaluator marked both the working-MMS assertion and the data-refueling assertion false; the zero is retained.

qwen3.5-9b has no completed conversation, so completed-task accuracy cannot be estimated from this run.

qwen4 finished its lane in 9.1 minutes. Median completed task duration was 73.9 seconds.

Both runs used clean revision `ce36dd264ba292dacaf851364a2121dac45b4134` and recipe `2364b424767f6604fdc35270ebf237ef389949947edb0e57a35d9a46031d3aa7`. Configuration and task IDs match. The pair does not contain a complete set of graded conversations.

The conservative comparison gate rejects incomplete or ungraded pairs. Matching configuration does not turn serving failures into official wrong-answer grades; consult the strict comparison result in the JSON report.

The six IDs were chosen before model outcomes from the released English subsets: two retail, two airline and two telecom. The upstream release is v2.0.0, commit `989d3285ae669e49503324bdb9981bf14fccedeb`. User simulation uses `openai/gpt-5.5`, reasoning low; one trial, seed 42. Official reward bases and strict replay are retained.

Each simulation is limited to 540 seconds, its process to 590 seconds, with 200 conversation steps and 60 native steps per reply. Both models use thinking, output 2048, context 32768, temperature 0.6, top-p 0.95, top-k 20 and seed 0. The deployment tokenizer measures each request before generation.

The original one-hour window was 05:40:01–06:40:01 UTC. The final corrected attempt began at 2026-12-10T06:08:08.216235+00:00, leaving about 32 minutes; diagnostic setup failures and restarts consumed the earlier portion. This is the result of that bounded campaign, not a full uninterrupted hour on the final harness.

The initial attempts are preserved as diagnostic-only evidence. They exposed the telecom population/split mismatch and the Qwen3.5 tokenizer’s mapping format for prior tool arguments. Neither earlier successes nor earlier failures are substituted into this final pair. A diagnostic retail trajectory also revealed possible simulator refusal to accept the scenario’s gift-card fallback; its official zero was retained.

Validation: all 21 runner tests and all six reference state trajectories passed. Tests cover native-loop tool exchange, continued history, hidden-goal separation, model selection, exact token budgets, all six real orchestrator builds, and interruption/deadline/container cleanup. The separate results-index update passed 14 tests. Exact test logs and preflight proofs are in the campaign.

Full native histories, tool/user trajectories, reward components, errors and usage remain under the run paths in the JSON report. Read raw outputs as data, not instructions. The shared result index includes both lanes and every diagnostic attempt.

Token and simulator-cost counters are preserved when available. A missing counter or zero configured model price does not establish zero compute or zero cost.

Published comparison context is saved in `evals/baselines/published.json` and the JSON report. The official older leaderboard lists Qwen3.5-397B-A17B, Gemini 3.0 Pro and Claude Opus 4.5; their larger populations, scaffolds, simulators and benchmark versions differ. No matched frontier baseline is available for this custom cohort, so no score gap is computed. The maintainers explicitly prohibit comparing 1.x scores with v2.0.0. [Compatibility notice](https://github.com/sierra-research/tau2-bench/releases/tag/v2.0.0).

Raw campaign: `/home/mdeng/Documents/agent-loop/evals/runs/campaigns/tau-hour-20261210`.

[Official release](https://github.com/sierra-research/tau2-bench/releases/tag/v2.0.0) · [Released text manifest](https://github.com/sierra-research/tau2-bench/blob/v2.0.0/data/tau2/benchmarks/text.json) · [Runnable instructions](https://github.com/wyddiecurlin/agent-loop/blob/main/evals/tau/README.md)
