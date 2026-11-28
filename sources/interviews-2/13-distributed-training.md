# 13. Distributed Training --- brief and source ledger

## Brief

- **Kind.** questions: 30, 14 pp
- **Hook.** Training across many accelerators, in numbers: what a collective costs, what each sharding stage saves, where pipeline and tensor parallelism spend their time, how often a large job fails and how often it should save, and what a large batch changes.
- **Sections.** Collectives and their cost: ring all-reduce bytes, the latency-bandwidth model, topology (7); Data parallelism and sharding: the stages of optimiser and parameter sharding, memory per rank, overlap (7); Tensor, pipeline, sequence and expert parallelism: bubbles, communication per layer (7); Failures and checkpoints: failure rates at scale, the checkpoint interval, checkpoint cost, stragglers (5); Large batches and consistency: critical batch size, nondeterminism across ranks (4).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B8.1; B8.2; B8.3; B8.4; B8.6; B8.8; B8.9; B8.12; B8.13; B8.18; B8.20; Book 7 ch. 21-22 (recall only).
- **Listing arc.** stars 7/12/9/2; tags infra, pretraining, research; frontier lab, big tech; keep clear of the interviewq boxes of B8.1-26; Book 20 (interviews-1) ch. 15 q5 and q17 (the linear scaling rule)
- **Data.** l; a; t; e; n; c; y; -; b; a; n; d; w; i; d; t; h;  ; a; r; i; t; h; m; e; t; i; c; ;;  ; l; a; b; .; c; l; u; s; t; e; r; s; i; m; .; e; x; a; c; t; _; o; v; e; r; h; e; a; d;  ; a; n; d;  ; y; o; u; n; g; (; );  ; a; s;  ; a;  ; s; e; c; o; n; d;  ; r; o; u; t; e;  ; f; o; r;  ; t; h; e;  ; c; h; e; c; k; p; o; i; n; t;  ; i; n; t; e; r; v; a; l; ;;  ; a;  ; s; e; e; d; e; d;  ; f; a; i; l; u; r; e;  ; s; i; m; u; l; a; t; i; o; n
- **Facts to verify.** published failure counts of large runs, if an answer quotes them: ledger rows, dated

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

No published failure count, hardware figure or run is cited. Every hardware number (link bandwidths, latencies, peak FLOP/s, accelerator lifetimes, save and restart times) is stated in a stem as an assumption, and every result is computed and checked in `code/interviews-2/13-distributed-training/tests/test_solutions.py` from `python/iv_dist.py`: ring and hierarchical collective arithmetic, sharding memory, bubbles and stage balance, checkpoint overheads with `lab.clustersim` (`exact_overhead`, `simulate` with `young` and `two_level` policies, seeded), seeded straggler and mixture-of-experts capacity simulations, and torch sums in fp32 and bf16 in several orders. The steps-and-tokens law is stated in the stems as an assumption. No firm, model or paper is named. No chart was needed in the stems.
