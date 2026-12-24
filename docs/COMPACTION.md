# Working-context compaction

- Replace older conversation/tool exchanges with a bounded continuation summary before the model runs out of context; retain current instructions, the active task, and recent complete exchanges.
- Implement through `ContextBudget` and one summary call using the existing model adapter. Check before every main-model request, including inside one long-running task.
- Save the summary and transcript position atomically through [SESSIONS.md](SESSIONS.md); resume without re-executing recorded tool actions.
- Share the behavior across CLI, Mimo, and browser voice. Keep durable user facts in [MEMORY.md](MEMORY.md), separate from this working transcript.

**Today.** [context.py](../agent_loop/context.py) checks every model request. At 90% of the window (input plus the output reserve) it replaces the oldest complete exchanges with a handoff and cuts until the request is at half the window, or at 80% when the active prompt or the newest result leaves no way to get that low. The newest step is never dropped to reach half. The model writes the handoff: decisions, findings with sources, rules read in guides, files, and the next step. `work_record` adds what the calls themselves prove: edits, recent failures, and the last 12 distinct commands that succeeded, including those run through an MCP server's `execute`. An inline script is recorded as the URLs and files it names.

A model marked `keeps_reasoning` in the catalog (Qwen 4) gets its earlier reasoning back with every request, as its chat template expects. The first item of each turn carries it as `reasoning`, it counts toward the window, and it leaves with the exchange it belongs to. It also keeps the prompt an exact extension of the previous one, so the server reuses its cache. No other model is sent it.

A run of 2026-12-23 showed why. Qwen 4 had 32,768 tokens and used all 100 steps on 18 summaries without writing its script. Each cut freed only enough for the next 5 to 9 steps, and successful MCP commands were missing from the record, so it read the same guides again.

A set of six runs at 32,768 tokens on 2026-12-24 showed the next limit. 72 of 105 handoffs reached their 1,365-token cap, so the end was lost (files, finished work, the next step), and asking again gave the same result. A handoff now asks for the same length but may use twice the tokens, and a second attempt asks for half as many words.

**Compared with** the local sources of Codex and Claude Code: both start again from a small context (Codex keeps up to 20,000 tokens of user messages and one summary; Claude Code keeps a nine-part summary) instead of trimming to fit. Claude Code then attaches recently read files and skills again, which Ivon does not. Ivon keeps the newest exchanges word for word, which they do not.

**Smallest implementation.** Add an injectable summarizer to the budget path; call the existing adapter without tools and with bounded input/output. Preserve the original active request separately. Summarize the previous summary plus older completed exchanges, retaining goals, constraints, decisions, completed effects, artifact/job/immutable-attachment references, uncertainties, and next steps. Keep fresh system instructions and recent complete tool-call/result groups verbatim. Never split a group or summarize pending calls. Treat summaries as historical data, not new instructions.

**Images.** Image bytes are no longer part of conversation history after compaction,
including otherwise retained recent exchanges. The summary may describe image content
using observations already made by the model, or a bounded vision summary before the
payload is released. Preserve relevant findings, uncertainty, source references, and
PDF page numbers as text. Remove raw bytes, base64/data URLs, and image-bearing content
parts from the replacement history, including payloads embedded in tool arguments or
results; preserve call IDs and result pairing. Do not copy remote image URLs back as
image parts or automatically reload attachments on resume. A reference may support a
later explicit `image_view` call, but is not itself retained visual context. Validate
that compacted history and its persisted form contain no image payloads.

Use the existing conservative estimate and provider limits, including schemas, attachment costs, and output reserve. Trigger early enough for the summary request itself to fit; chunk oversized older history. Reset the usage anchor after replacement and verify the result fits. Bound retries; on failure retain original context and report a recoverable error rather than clearing it silently. Commit validated context with its covered transcript position and generation; cancellation or restart must expose either the old state or the complete replacement. Reuse session operation records to prevent replay.

**Clients and acceptance.** Mimo's [configuration](../../pet-moment/mobile-app/Mimo/Agent/AgentClient.swift) already accepts both modes but defaults to auto-clear. Wire CLI budgets. Distinguish compaction from clearing: the bridge currently discards history when preparation returns true. Preserve the replacement, use stable turn references for preamble insertion, and add an allowlisted `context_compacted` event through Mimo’s gateway. Enable compaction after validation; a new browser voice UI shares these events. Extend [context tests](../tests/test_context.py) for repeated compaction inside one task, preserved call pairs/task constraints, oversized outputs, summary failure/cancellation, resume, completed writes never replayed, and image content summarized without retaining or restoring image bytes.
