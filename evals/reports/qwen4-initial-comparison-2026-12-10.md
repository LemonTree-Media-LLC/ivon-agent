# Initial Qwen 4 versus Qwen 3.5 comparison

Both bounded Qwen 4 tracks stopped at the December 10, 03:19 UTC deadline (7:19 PM Pacific on December 9). Their benchmark containers are stopped; production remains online. Qwen 3.5's earlier queues remain paused. These are saved results, not running jobs.

Qwen 4 improved coding and image accuracy on the tested items. Web search results are mixed, and terminal results expose a context-management problem in the agent adapter.

| Evaluation | Qwen 3.5 | Qwen 4 | Interpretation |
|---|---:|---:|---|
| HumanEval, full 164 tasks | 153/164 (93.29%) | 161/164 (98.17%) | +8 tasks, +4.88 percentage points |
| RealWorldQA, same 60 images | 43/60 (71.67%) | 52/60 (86.67%) | +9 images, +15 percentage points; partial cohort |
| Internal agent checks | 8/8 | 8/8 | Tie on eight regression cases |
| WebQA Brave, correct answers | 15/15 | 11/15 | Lower answer correctness for Qwen 4 |
| WebQA Brave, evidence-qualified passes | 9/15 | 10/15 | One more evidence-qualified pass for Qwen 4 |
| Terminal-Bench 2, same six graded tasks | 0/6 | 0/6 | Context failures make this unsuitable for isolating model capability |

The [machine-readable comparison](qwen4-initial-comparison-2026-12-10.json) contains original run paths, manifest hashes, task-level pairings, image-input hashes, scoring provenance and limitations.

## Coding and image comparison validity

HumanEval passed the repository's strict comparison gate: identical clean code revision, recipe hash and all 164 task IDs. Qwen 4 fixed ten Qwen 3.5 failures and regressed on two previously passing tasks. Its remaining failures are HumanEval/92, HumanEval/119 and HumanEval/145. This is original HumanEval, not an EvalPlus or repository-coding score.

The image comparison uses sample IDs 0–59 that both models completed and that EvalScope reviewed successfully. Question text, inline image bytes and target labels are identical for every pair after removing random message IDs. Code and per-sample generation settings match; the requested run limits differ, so this is explicitly a paired partial cohort. Qwen 4 fixed nine image errors and regressed on none of these 60 items. Its timed run processed 60 of 64 requested images; this is not the full 765-question benchmark.

## Search and terminal caveats

WebQA uses only five questions with three repeats per search provider. Live search content can change; Qwen 4's Brave run had one tool error. Answer correctness and the stricter evidence-qualified pass are separate measurements. Qwen 4 Parallel Advanced produced 12/15 correct answers and 11/15 evidence passes; Parallel Fast produced 12/15 correct answers and 10/15 evidence passes. Qwen 3.5's Parallel attempts failed billing, so they are not a valid quality baseline.

Qwen 4 finished six of the twelve selected terminal tasks, one was interrupted at the deadline and five never started. All six graded attempts have valid zero rewards and remain failures in the end-to-end score. All six ended in HTTP 400 context rejection: two prompts exceeded 32K tokens, and four left less than Strata's 1,024-token answer floor. On these same six tasks, Qwen 3.5 had two context errors and four completed answers that failed verification.

The frozen terminal adapter does not pass `context_budget` into the agent loop, so the existing history-budgeting mechanism is disabled. This is an actionable agent-runtime limitation. The next useful terminal comparison should enable the existing context budget and rerun a small matched cohort with the changed protocol recorded. No fixes or additional runs were launched for this report.

## What is still unknown

There is no new full Terminal-Bench, BigCodeBench, video, or repository-coding result. Published frontier references and the earlier tiny frontier smoke tests do not establish full matched rankings. HumanEval took about 59 minutes for Qwen 4 versus 52 minutes for Qwen 3.5, but the concurrent workload and deployment layout differed; those times are not an isolated model-throughput comparison.

Both runs used benchmark revision `a2975d390a0c58836baba7137cc19263d9053a73`. The original Qwen 3.5 GPU baseline predates the production migration to its CPU GGUF legacy route. Qwen 4 requests explicitly selected `qwen4` and returned `qwen4-35b-a3b-q4_k_m`. Source artifacts and the terminal runtime audit remain linked from the JSON and the shared `evals/runs/index/index.json`.
