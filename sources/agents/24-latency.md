# 24. Latency --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** An agent takes nine seconds to answer, and the model accounts for four of them. The rest is tools called one after another that could have run together, and a page that shows nothing until the end. Measure where the time goes before making anything faster.
- **Sections.** Where the time goes; The critical path; Parallel tool calls; Streaming; Perceived speed.
- **Defines.** critical path; parallel tool call; perceived latency; speculative tool call.
- **Uses (defined elsewhere).** time to first token, inter-token latency, end-to-end latency, percentile latency (B10 ch. 1); tail latency (B8 ch. 18); server-sent events, cancellation propagation (B10 ch. 19); span (B8 ch. 19); agent trace (ch. 22); agent loop (ch. 13).
- **Listing arc.** s01_breakdown: one agent turn timed by span: model, tools, glue (MEASURED; new file); s02_critical: the dependency graph of the tool calls and its critical path; s03_parallel: independent calls in threads: time against the critical path (MEASURED); s04_tail: the slowest of k parallel calls: the tail grows with k; s05_stream: streaming the model's tokens with ASSISTANT: time to first visible token (MEASURED); s06_progress: progress messages while tools run: what a user sees, second by second; s07_speculate: start a likely tool call before the model asks for it: time saved, wasted calls; s08_wrong_speculation: a speculative call with a side effect: why only reads may be speculated; s09_budget: a latency budget per stage and the stage that breaks it
- **Staged failures.** wrong: tools called in sequence that had no dependency; wrong: a speculative call that writes; wrong: a mean latency that hides a p99 three times worse
- **Figures.** chart: a turn's timeline, sequential against parallel; chart: p50 and p95 against number of parallel calls
- **Data.** ASSISTANT (cached) for streaming; tools with seeded latencies; laptop timings named as such
- **Weekend problem.** The two-second budget: stage latencies and their spread to the named result, the p95 of a turn with k parallel tools, and the k at which parallelism stops paying, checked on s04 (MEASURED).
- **Facts to verify.** Dean and Barroso 2013, The tail at scale (CACM), if not already in Book 8's ledger; dated: streaming and parallel tool calls in two public APIs (documentation)

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Dean and Barroso, "The Tail at Scale", CACM 56(2), 2013: a server that typically responds in 10ms with a 99th-percentile latency of one second; a user request that collects responses from 100 such servers in parallel: "63% of user requests will take more than one second"; hedged requests: a secondary request sent after the first "has been outstanding for more than the 95th-percentile expected latency", which "limits the additional load to approximately 5%"; a Google benchmark reading 1,000 keys from a BigTable table over 100 servers: a hedge after a 10ms delay reduces the 99.9th-percentile latency from 1,800ms to 74ms "while sending just 2% more requests" | Communications of the ACM | https://www.barroso.org/publications/TheTailAtScale.pdf | 2026-11-14 | read (pages 75-76; Book 8 ch. 18 F5 cites the same paper, record only) | sec Parallel tool calls; exo 4 solution; omsources |
| F2 | Anthropic, "Parallel tool use": "By default, Claude may call multiple tools in a single response"; the API "doesn't prescribe an execution order"; independent, read-only operations are usually safe to run in parallel, tools with side effects, shared state or ordering requirements may be better run sequentially; every tool result returns in a single user message; disabled with `disable_parallel_tool_use: true` inside `tool_choice` | Anthropic documentation | https://platform.claude.com/docs/en/agents-and-tools/tool-use/parallel-tool-use | 2026-11-14 | read | dat:ag:latency:apis; omsources |
| F3 | OpenAI, function calling guide: "The model may choose to call multiple functions in a single turn"; `parallel_tool_calls` set to false "ensures exactly zero or one tool is called"; streamed arguments arrive as `response.function_call_arguments.delta` events, then `response.function_call_arguments.done` | OpenAI documentation | https://developers.openai.com/api/docs/guides/function-calling | 2026-11-14 | read | dat:ag:latency:apis; omsources |
