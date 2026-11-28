# 3. Modern Architectures --- brief and source ledger

## Brief

- **Kind.** questions: 25, 12 pp
- **Hook.** What changed since the first GPT, and what each change costs: shared key-value heads, windows, experts and their routers, long contexts, models with a fixed state instead of attention, and reading a published configuration.
- **Sections.** Shared key-value heads and sliding windows: what they save and what they lose (5); Mixture of experts: active against total parameters, routing, load balance, capacity and dropped tokens, expert parallelism (7); Long context: what grows with length, position interpolation, retrieval tests, sparse and compressed attention (5); Alternatives to attention: state-space and linear recurrent models, hybrids, what a fixed state cannot recall (5); Reading a configuration: from its numbers to a parameter count and to the design decisions (3).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B5.15; B5.16; B5.17; B5.18; B5.19; B5.21; B5.28; B10.2.
- **Listing arc.** stars 6/10/7/2; tags research, pretraining, inference; frontier lab, any; keep clear of the interviewq boxes of B5.14-23 and B5.28; Book 20 (interviews-1) ch. 18 q12 (a grouped-head count), q17 (linearised attention FLOPs), q22 (linear biases), q27 (sliding window reach)
- **Data.** seeded routers for load balance and dropped tokens; a linear recurrent toy that fails an associative-recall task attention solves, under 20 s
- **Facts to verify.** a configuration quoted from a published open model: only with a ledger row to its config file; otherwise the stem gives the numbers as given

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

The configurations in questions 15 and 22 are given as numbers in the stems and are not attributed to any released model, so they need no ledger row. Every number is derived in the answer and recomputed in `code/interviews-2/03-modern-architectures/tests/test_solutions.py`, with seeded routers, a linear-attention state against softmax attention on associative recall, and bfloat16 decay in `python/iv_arch.py`. Question 18's link rates (400 and 50 GB/s) and compute rate ($4 \times 10^{14}$ FLOP/s) are stated as assumptions.
