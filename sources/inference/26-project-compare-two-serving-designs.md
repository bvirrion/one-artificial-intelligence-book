# 26. Project: Compare Two Serving Designs --- brief and source ledger

## Brief

- **Kind.** project, 20 pp
- **Hook.** Two designs, one trace, one report that someone could act on. Our first comparison shows a clear winner. Rerun it with the two designs in the other order, and the winner changes, because the laptop warmed up or because another job ran. A comparison that can't survive that isn't one.
- **Sections.** The question and the acceptance test; Design A and design B; One trace, paired; Noise first: A against A; Latency, throughput, cost; At the fleet's scale; The report.
- **Defines.** paired replay.
- **Uses (defined elsewhere).** serving engine, lab.engine_ctl, lab.loadgen (ch. 16); disaggregated serving (ch. 13); cache-aware routing (ch. 14); prompt caching (ch. 12); goodput, open-loop load test (ch. 9); cost per token (ch. 24); error budget, SLO (ch. 18); lab.servesim (ch. 9); bootstrap, confidence interval (B1 ch. 21).
- **Listing arc.** s01_question.py: the decision, the two designs, what would change it, and a metric written before any run: goodput under a TTFT and ITL target, and cost per million tokens (new file); s02_trace.py: 40 s of a generated chat trace with an agent segment (lab.trace); lengths, rate; fixed seed; s03_a_vs_a.sh: design A against itself, 3 pairs: the noise floor (MEASURED); s04_design_a.sh: co-located workers with continuous batching, two workers, one router (MEASURED); s05_design_b.sh: prefill worker, decode worker, cache-aware routing: same CPU budget, same trace (MEASURED); s06_order_effect.sh: A then B against B then A: the wrong failure, then alternating pairs (MEASURED); s07_paired: a bootstrap over pairs: difference with an interval, both directions; s08_load_sweep.sh: three rates, paired (MEASURED; about four minutes in all, stated); s09_sim_validate: lab.servesim reproduces both designs on this laptop within a stated margin, or we say it does not; s10_sim_scale: at fleet scale with labelled public constants: which conclusions survive, which reverse; s11_cost: cost per million tokens per design from ch. 24, dated constants; s12_mutant: a planted 15% slowdown in design B: the harness must detect it; a slowdown under the noise floor it must call undetectable; s13_report: one page of output: decision, intervals, what would change it
- **Staged failures.** wrong: order effect or other load: first run looks better: alternate pairs and A against A catch it; wrong: comparing means when one design's tail fails the target: goodput under SLO, not throughput; crashes: two workers on one port; ports per design fixed in the driver; wrong: extrapolating loopback ratios to a fleet: the scale step keeps only what survives labelled constants
- **Figures.** chart: goodput against rate, A and B, with paired intervals; chart: A against A noise floor against A against B difference; chart: cost per million tokens per design (dated); schematic: the two designs
- **Lab components.** none: chapter code on lab.engine_ctl, lab.loadgen, lab.servesim
- **Data.** generated traces only, from lab.trace's seeded generators (no trace file in the repo, none downloaded); LATENCY. At most four processes: load generator, router, two workers. Long replays stated plainly
- **Weekend problem.** A decision under uncertainty: from the paired runs to the named result, the difference in goodput with an interval, the load at which the choice reverses, and the cost difference at fleet scale, stated with what it rests on. Interview angles: design a serving system, how to run a fair comparison, what a laptop benchmark can say.
- **Facts to verify.** Nothing new beyond ch. 9, 13, 14, 18, 24 ledgers; constants are the same rows

## Deviations from the brief

- **Design B is session affinity, not disaggregation.** Both designs are two co-located engines of chapter 16 (C++ worker of 8 slots, Rust router, LATENCY at a block of 2,048); A routes round robin, B sends every turn of a session to engine `session mod 2`, where its prefix is cached (cache-aware routing in its simplest form, chapter 14's session affinity). Chapter 16's engine has no KV transfer, so a prefill worker and a decode worker cannot be built from it without a new component; chapter 13 already measured co-located against split designs on PyEngine processes (its s11). Same CPU budget in both designs: two worker processes of one thread each.
- **Five processes, not four:** each `lab.engine_ctl.Engine` starts one worker and its router, so a design is two workers, two routers and the load generator; the routers are light (one Rust process each, mostly waiting). The load generator is the front end: `lab.loadgen.replay`'s port may be a function of the request's index.
- **Listing arc:** s01 question, s02 trace, s03 design A (the driver), s04 design B (the first comparison, A then B), s05 same ports, s06 order effect, s07 A against A, s08 paired replay with the bootstrap, s09 load sweep, s10 simulator against the laptop, s11 fleet scale, s12 cost, s13 planted slowdown, s14 report: 14 steps, all Python on `lab.engine_ctl`, none in shell.
- **The staged crash is silent:** two engines on one port crash their own worker and router (codes 1 and 101), but the second `Engine`'s readiness checks are answered by the first one's processes, so the driver carries on, measuring the other design's engines. Fix: refuse to start while any of the design's ports is bound (s05's `free`, used by every later run).
- **The order effect staged is state, not heat:** s06 reuses one pair of engines for both designs, so the second run starts with the first one's prefix caches. The laptop's other work, the second cause named in the hook, shows in A against A (s07).
- **The planted slowdown** is a busy wait after each step of the worker, 15 % and 3 % of the step's time (s13), in a copy of `lab/engine` made in a temporary directory.
- **Saved runs:** measured steps save their summaries in `.lab-cache/inference/26/*.json`; later steps (s08, s10, s12, s13, s14), the figures and the problem read them. Nothing is written into the repository by a run.

## Data

No dataset. Generated traces only: `lab.trace.chat_trace` (seed 26, think 4 s, five turns on average) and `agent_trace` (seed 27) in the second half; the fleet's trace is the same generator at a higher rate. No trace file in the repository, none downloaded.

## Book 7 pointers

None.

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Lambda instances, price a GPU an hour: 8x HGX A100 80 GB $3.19 (taking effect November 16, 2026) | Lambda, Pricing (chapter 24's row F3) | https://lambda.com/pricing | 2026-11-07 | read (chapter 24) | dat:inf:project-compare-two-serving-designs:price |
| F2 | A100 80GB SXM: 2,039 GB/s, FP16 Tensor Core 312 TFLOPS dense | NVIDIA A100 datasheet (chapter 24's row F4, chapter 13's constants) | https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf | 2026-11-07 | read (chapter 24) | lst:inf:project-compare-two-serving-designs:scale |
| F3 | LLaMA 6.7B: 32 layers, width 4,096 (13.4 GB at 16 bits; 524,288 bytes of keys and values a token) | Touvron et al., LLaMA, arXiv 2302.13971, table 2 (chapter 9's row) | https://arxiv.org/abs/2302.13971 | 2026-11-07 | read (chapter 9) | lst:inf:project-compare-two-serving-designs:scale |
