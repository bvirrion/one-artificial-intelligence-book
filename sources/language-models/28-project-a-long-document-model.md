# 28. Project: A Long-Document Model --- brief and source ledger

## Brief

- **Kind.** project, 20 pp
- **Hook.** Long documents from the corpus with a fact planted near the start, and a question at the end. Five designs on the same budget. The one with the longest context doesn't necessarily win.
- **Sections.** The task and its traps; Baselines; Five designs; The comparison; Retrieval as a design; What to build.
- **Defines.** recall over a long document.
- **Uses (defined elsewhere).** needle test (ch. 21); sliding-window attention (ch. 16); state-space model (ch. 17); retrieval (ch. 5); accept rule (ch. 20); sparse attention (ch. 21).
- **Listing arc.** s01_task: make_needle_docs from corpus chapters; print one; three lengths; s02_trunc_baseline: last-T-only model: chance by construction: the first mutant; s03_gpt_short: GPT T=128 on the task; s04_gpt_long: GPT T=512, d=64; s05_window: sliding window; s06_sparse: sparse from ch. 21; s07_ssm: state-space block; s08_retrieve: retrieve the most similar chunk with lab.retrieval then a short GPT; s09_harness: all designs on one budget of parameters and seconds, two seeds; cached; s10_leak_check: needle near the end also present: the failure; s11_mutants: test fails if the document is truncated, or the answer is in the question; s12_report: recall against time and memory; a recommendation with its limits
- **Staged failures.** wrong: a planted fact also leaked in the final 128 tokens: all designs look great; wrong: truncating documents at T silently: recall equals chance, loss looks fine; crashes: T=1024 runs out of memory under the limit; nolearn: longest model on the shared time budget hasn't enough steps: state it
- **Figures.** chart: recall against document length per design; chart: recall against time per step, each design; schematic: one document, its needle, each design's reach
- **Lab components.** uses lab/needle.py, lab/retrieval.py
- **Data.** base corpus; runs above the 5-minute chapter budget are stated plainly (about 12 runs of 1-3 min), cached
- **Weekend problem.** Which architecture for long documents? Named result, recall per unit of compute with a confidence interval. Interview angles: long-context design choices, testing a claim, when retrieval is the better model.
- **Facts to verify.** Nothing new beyond ch. 16, 17, 21 ledgers

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Lost in the Middle: performance is U-shaped, best when the relevant information is at the start or the end of the input | Liu et al. 2023, arXiv 2307.03172v3 (TACL) (ch. 21 F6) | https://arxiv.org/pdf/2307.03172v3 | 2026-11-06 | abstract, introduction | solution of pb:lm:ldoc:1 q. 20 |
| F2 | A selective state space makes its parameters functions of the input, for content-based reasoning, and loses the convolution form | Gu and Dao 2023, "Mamba", arXiv 2312.00752 (ch. 17 F2) | https://arxiv.org/pdf/2312.00752v2 | 2026-11-06 | abstract; section 3.2 | brk:lm:ldoc:ssm, solutions of exo:lm:ldoc:8 and iq:lm:ldoc:5 (named only as chapter 17's selective state space) |

## Not from a source

Every recall, loss, decay, time and memory figure in the chapter is from our own runs on our corpus: the harness's cached runs (`exercises/harness.py`, `.lab-cache/lm28-*`; two short runs of about 45 s, eight long runs of 104 to 344 s, and the budget run of 378 s for problem q. 7, about 35 minutes of training in all), read by the steps and by `exercises/answers.py`; the memory of one step from `exercises/memory.py`, a process that sets its own limit. The sparse cell arithmetic (1/6 + 5/6 x 0.25), the Wilson intervals, the skill measure and the per-second ratios are computed in the solutions and tested in `tests/test_solutions.py`. The comparison of the window's reach with chapter 21 uses that chapter's mask (`longctx.allowed`): a position reads the 64 up to its own, two blocks reach 126 back. Memory figures vary by a few MB between runs (649 and 659 MB for full attention at 1,024 with a batch of 8); the solutions quote "about 650 MB".

## What the work changed from the brief

- The brief's nolearn failure, "the longest model on the shared time budget hasn't enough steps", did not happen. Full attention at 1,024 with 230 steps of 8 documents, about the seconds of the runs at 512, read every needle from step 50 on (problem q. 7), because every long run starts from the short model, which already copies. The nolearn failure is the state space instead: trained 400 steps, its loss falls and its recall stays at chance, with reach to spare (decays of 0.99 keep 2 to 3 % of a token 400 back).
- The state space is chapter 17's linear time-invariant `mixers.SSM`, not the selective one: the selective mixer is a Python loop over positions, far too slow for this budget on the laptop. The chapter says so and does not print a time for it.
- "Five designs on the same budget": four trained designs on the same steps, batch and documents (not the same seconds; the seconds are reported beside the recall), plus retrieval, which trains nothing on long documents.
- The sparse design's 0.36 at 512 is an artefact of the six fixed depths: one depth puts its code on a summary cell at 512 and none at 256. The chapter shows the arithmetic and exercise 1 tests it at 1,024, where the cell lies 965 back, beyond training, and is not read.
- The leak failure ("all designs look great") is milder than the brief said: the short model cut to 128 rises from 0.257 to 1.000 and the sparse design to 0.993, but the window design and the state space stay at chance, because training on unreachable needles made the window design unlearn copying (exercise 6) and the state space never could. The chapter reports that.
- The corpus holds a natural backtick quote, one of the four codes: with needles anywhere, one document of 300 holds its answer twice. The check found it; the chapter says what it is.
- s09 was planned to time one step of each design; the times of a single step outside training disagreed with the runs' own (taken on a shared laptop), so the step reports the runs' seconds only, and s12 the seconds a step from the same runs.
- The comparison figure of recall against seconds shows the four trained designs; retrieval's cost is a different kind of step (the short model at 128) and is compared in problem q. 8 instead.

