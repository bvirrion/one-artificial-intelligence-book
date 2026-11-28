# 17. Designing LLM Systems --- brief and source ledger

## Brief

- **Kind.** questions: 12, 18 pp
- **Hook.** Long worked prompts on the systems around a language model: a training pipeline and its cluster, a serving fleet, an evaluation platform and a rollout system for reinforcement learning. Each answer is a conversation with its numbers computed.
- **Sections.** Training: a pretraining data pipeline, a large run's job and its checkpoints, a fine-tuning service, a research cluster shared by teams (4); Serving: a chat fleet for a traffic level, multi-model routing, long-context serving, a batch API (4); Evaluation and research platforms: an eval platform, an RL rollout system, a regression gate before release, an experiment tracker at scale (4).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B6.9; B6.17; B8.10; B8.11; B8.13; B8.17; B8.26; B9.20; B10.13; B10.14; B10.15; B10.16; B11.15; B11.9.
- **Listing arc.** stars 0/0/3/9; tags infra, pretraining, inference, evals, research; frontier lab, big tech; keep clear of the interviewq boxes, exercises and weekend problems of B8.10-26, B10.13-16 and B11.15-16; ch. 13-15 of this book (a design prompt reuses no sizing question)
- **Data.** e; v; e; r; y;  ; n; u; m; b; e; r;  ; i; n;  ; a; n;  ; a; n; s; w; e; r;  ; (; c; a; p; a; c; i; t; y; ,;  ; m; e; m; o; r; y; ,;  ; c; o; s; t; ,;  ; f; a; i; l; u; r; e;  ; a; r; i; t; h; m; e; t; i; c; );  ; c; o; m; p; u; t; e; d;  ; b; y;  ; a;  ; t; e; s; t; e; d;  ; s; c; r; i; p; t
- **Facts to verify.** none expected: the stems state their assumptions; any real figure gets a dated box

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

No real product, price, accelerator, model or published system is cited. Every input to the twelve worked answers (fleet sizes, traffic, prices, failure rates, rollout lengths, the accelerator of 80 GB, 1,000 TFLOP/s and 3 TB/s) is stated as an assumption by the interviewer in round 1 of each answer. Every number is recomputed in `code/interviews-2/17-design-llm-systems/tests/test_solutions.py` from `python/iv_design_llm.py`, with `lab.clustersim.exact_overhead` for the checkpoint overhead of q5, an Erlang C formula for q6, and seeded simulations for the router sweep of q8 and the rollout lengths of q11. Practices described in the answers (adapters served on shared base replicas, MinHash with banding, asynchronous checkpoints, continuous rollout generation with bounded staleness, Bonferroni-corrected non-inferiority gates) are standard and recall the owner chapters of Books 8-11; no claim depends on a firm's practice. No firm is named.
