# 16. Project: A Small Serving Engine --- brief and source ledger

## Brief

- **Kind.** project, 20 pp
- **Hook.** A router in Rust, a worker in C++, a replayed generated trace, on one laptop. We set one bar: the engine must stream the same tokens as the Python model under load, keep its promises at a stated rate, and fail seven planted mutants. It then turns out that at 0.1 ms per token the socket is not free, and that changes what the measurements mean.
- **Sections.** The goal and the acceptance test; The worker loop; Paged memory and prefixes; The router; Replaying a trace; Keeping our word under load; What this measures, and what it does not.
- **Defines.** serving engine; admission control; wire protocol.
- **Uses (defined elsewhere).** continuous batching, slot, open-loop load test, goodput (ch. 9); paged KV cache, reference count (ch. 10); virtual token counter (ch. 11); chained prefix hash (ch. 12); weight export (ch. 8); time to first token (ch. 1); SIMD (B7 ch. 2, recall).
- **Listing arc.** s01_acceptance.py: the test first, in Python: tokens match lab.kv under load; rate and TTFT target from ch. 9; seven mutant names. Fails, there is no engine yet; s02_worker.cpp: #include of lab/engine/forward.hpp (printed in ch. 8, not again here), one batch step on N slots. A worker's main: with no argument it runs its self-test and exits, so the harness can capture it (new file, printed in several listings; keep the worker near 220 lines and the router near 180, or the chapter overflows 20 pp); s03_worker.cpp: the continuous loop and paged KV blocks (grows from s02); s04_worker.cpp: the chained prefix cache (grows from s03); s05_serve.cpp: line protocol on a TCP port, a request in, tokens out (grows from s04); --port is opt-in; s06_worker_only.sh: compile -O3 -march=haswell -ffast-math into .lab-cache/engine/, export LATENCY and BASE, start worker on 30160, send one request, check tokens, stop it; s07_router.rs: std::net only: accept clients, one thread per client, one to the worker; self-test with no args; s08_router.rs: queue, tenants and the virtual token counter, admission and rejection (grows from s07); s09_end_to_end.sh: client -> router 30161 -> worker 30160: one streamed request: stamps (MEASURED); s10_replay.sh: lab.loadgen.replay of a generated chat trace (lab.trace.chat_trace), LATENCY, block 2048, long lengths at a rate that fits one core, 40 s: TTFT, ITL, goodput (MEASURED); s11_python_vs_engine.sh: same trace on PyEngine and on this engine: ratio, stated with why (MEASURED); s12_overhead.sh: where the time goes: compute against socket and router, per token, with stamps at each hop (MEASURED); s13_mutants.sh: position off by one, leaked block, unchained hash, closed-loop client, no admission limit, swapped weights, stale file: the test catches each; s14_acceptance.sh: the whole acceptance test, green
- **Staged failures.** wrong: an engine whose tokens drift from Python only when a block boundary falls inside a prefix: parity under load finds it, a single request does not; hangs: a Rust thread blocked writing to a slow client holds the worker: first version, first deadlock; a timeout in the test, and a per-client queue; crashes: address already in use: a server left from a crashed step; step scripts stop what they start, by exact pid, and the message is shown once; wrong: a load generator on the same core as the engine reporting its own delays as the engine's: stamps at send and at the socket to separate them
- **Figures.** schematic: client, router, worker, slots and blocks, with what crosses each socket; chart: TTFT and ITL against offered rate, engine and PyEngine; chart: stacked time per token: compute, socket, router; chart: tokens per second over a replay, and queue length
- **Lab components.** lab/engine/worker.cpp, lab/engine/router.rs: final forms, line for line s05 and s08 (a test says so); ch. 17-26 start them through lab/engine_ctl.py and never reprint them; lab/engine_ctl.py: Engine(tier='latency', block_size=2048, workers=1, port=30160, flags=...), a context manager: exports weights, compiles into .lab-cache/engine/, starts, waits for ready, stops by exact pid; .replay(trace) -> list[Record]; lab/loadgen.py: replay(trace, host, port, *, send_tokens=True) -> list[Record]: open loop, one process
- **Data.** Weights exported at run time from the cached model into .lab-cache/engine/ by lab.export, never in the repo; compiled binaries are there too. generated traces only, from lab.trace's seeded generators (no trace file in the repo, none downloaded)
- **Weekend problem.** An engine's rating: from the replay at several rates to the named result, the sustainable rate under a TTFT target, compute against overhead per token, with intervals, stated for this model on this machine and no other. Interview angles: why Rust at the edge and C++ in the loop, batch step design, how to prove the engine correct under load.
- **Facts to verify.** Nothing new external beyond ch. 9-12's ledgers; TCP facts (Nagle and TCP_NODELAY from a primary source, RFC 896, Linux man page), g++ and rustc doc rows as in ch. 8; dated: open engines by name, public docs only, one line each on their architecture (router/worker split) if a source states it

## Deviations from the brief

- Steps s09-s14 are Python files (`.py`), not shell scripts: each starts the engine through `lab.engine_ctl.Engine`, which already stops it by exact pid.
- Sections follow the steps: "Where the time goes" (s12) comes before "Keeping our word under load" (s13, s14); "What this measures, and what it does not" is folded into "Where the time goes" and "What the chapter measured".
- `lab.loadgen.replay(trace, host, port, *, tokens=prompt_tokens, closed=False, timeout=600.0)`: `tokens` replaces `send_tokens`; `closed` is the closed-loop mutant; `timeout` marks unfinished requests refused="timeout" instead of hanging.
- The worker takes `--stamps 1`, which appends its monotonic send time to each token line (s12, the journey chart).
- The router's admission limit is 0 by default (8 slots, no queue beyond them): chosen from a grid of slots 8/16 and limits 0/2/8 at the promised rate and a burst. With limit 0 the virtual token counter has nothing to choose between; ex7 runs it with limit 8.
- The acceptance test plants four requests (a prompt that starts with another's second block, and one prompt twice): generated traces never produce a fully cached prompt (ex8: 0 of 1,746) nor a block whose unchained hash collides.
- The burst is 10x the rate for 10 s (4x did not overload the engine); MET is 95 % of requests within both targets.
- Staged failure "load generator on the same core": its medians did not reproduce in any run; the tails did in the final capture (p99 send lateness 5.3 vs 2.6 ms, read lag 3.0 vs 0.4 ms). The chapter reports both, plus the 1 ms EpollSelector rounding (F3), which explains the client's median lateness on any core.
- Nagle and TCP_NODELAY are left to ch. 13 (which owns them); this chapter sets TCP_NODELAY and adds no TCP fact. SO_REUSEADDR is F4.
- Length: the worker is 347 lines and the router 164, all printed (34 listings); the chapter runs 30 pp against the brief's 20.
- Printed code is kept at 94 characters or fewer: at the book's text width a listing wraps lines of about 95 and more (seen at 98 and 99 in s04 and s08 before the rewrap), while ruff allows 120.

## Measured exercise runs (2026-11-07, laptop, other agents running)

The solutions quote these; `tests/test_solutions.py` checks the verdicts against them.

```
== ex4_budget
budget  TTFT p50  TTFT p99  ITL p99  met   compute (s)
    32     37 ms    244 ms   4.3 ms  100%     8.0
   256     38 ms    429 ms   3.2 ms  100%     8.5
  2048     37 ms    270 ms   2.7 ms  100%     8.2
== ex5_limit
limit  steady met  burst: refused  admitted met  TTFT p99
    0        100%       78/152          100%     171 ms
    2        100%       89/152           86%     867 ms
    8        100%       71/152           33%    1946 ms
   32        100%       36/152           25%    5369 ms
== ex6_no_cache
worker            TTFT p50  TTFT p99  met   compute (s)  blocks from the cache
with its cache       34 ms    228 ms  100%         7.3    1200
without              57 ms    283 ms  100%         9.1       0
== ex7_fairness
router   tenant  requests  refused  TTFT p50  TTFT p99  met
counter       0       221       54    519 ms   2550 ms   50%
counter       1        24        4     32 ms    450 ms  100%
fifo          0       221       48    543 ms   2070 ms   50%
fifo          1        24        4     49 ms   1862 ms   65%
== pb_rating
== Part I: replays (chat_trace's rate; three seeds pooled)
rate  offered/s  refused  met    95% interval    goodput/s  busy  compute per token
   3       1.30        0  100.0%  [100.0%, 100.0%]       1.30   20%  0.487 ms
   4       1.87        0  99.1%  [97.3%, 100.0%]       1.85   36%  0.666 ms
   5       2.35        0  100.0%  [100.0%, 100.0%]       2.35   37%  0.579 ms
   6       2.80        0  100.0%  [100.0%, 100.0%]       2.80   44%  0.569 ms
   7       3.38        6  97.0%  [94.6%, 99.0%]       3.28   52%  0.591 ms
   8       3.80        9  96.1%  [93.4%, 98.2%]       3.65   58%  0.576 ms
== Part II: the rating
  the highest rate whose interval stays above 95%: chat_trace rate 6, 2.80 requests a second
```

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Text Generation Inference: the router, also named webserver, receives client requests, buffers them, creates batches and prepares gRPC calls to a model server; the router is a Rust web server binary using queues, schedulers and block allocators; the model server is a Python server that receives the gRPC requests and runs the model; router and model server can run on different machines; router option --max-concurrent-requests, default 128 | Hugging Face, Text Generation Inference documentation, Architecture | https://huggingface.co/docs/text-generation-inference/architecture | 2026-11-07 | read: the components, the router, the model server, the call flow | dat:inf:project-a-small-serving-engine:engines |
| F2 | vLLM: an API server process handles HTTP requests and talks to the engine core process(es) over ZMQ sockets; the engine core process runs the scheduler, manages the KV cache and coordinates model execution across GPU workers; each GPU has a dedicated worker process that loads the weights and runs the forward passes | vLLM documentation, Architecture Overview | https://docs.vllm.ai/en/latest/design/arch_overview.html | 2026-11-07 | read: the process architecture | dat:inf:project-a-small-serving-engine:engines |
| F3 | Python's EpollSelector.select rounds a positive timeout up to a whole millisecond, since epoll_wait has a resolution of one millisecond (comment and code in Lib/selectors.py; the laptop's Python 3.10 has the same lines) | CPython source, Lib/selectors.py | https://github.com/python/cpython/blob/3.10/Lib/selectors.py | 2026-11-07 | read: EpollSelector.select, in the installed copy | sec. Where the time goes |
| F4 | Linux SO_REUSEADDR: the rules for validating addresses in bind(2) should allow reuse of local addresses; for AF_INET sockets a socket may bind, except when there is an active listening socket bound to the address | Linux man-pages, socket(7) | https://man7.org/linux/man-pages/man7/socket.7.html | 2026-11-07 | read: the SO_REUSEADDR entry | brk. Address already in use |
