# 14. Inference --- brief and source ledger

## Brief

- **Kind.** questions: 35, 15 pp
- **Hook.** Serving a language model, in numbers: why decode is memory-bound, what the cache costs and how it is paged and shared, what batching does to latency and throughput, what quantisation keeps, and what speculative decoding and a token really cost.
- **Sections.** Prefill against decode: memory-bound decoding, time to first token, intensity per batch (7); The KV cache: size, paging, prefix sharing, eviction (7); Batching and scheduling: continuous batching, latency against throughput, queueing (7); Quantisation and sparsity: weight-only against activation quantisation, outliers, accuracy checks (6); Speculative decoding and the cost of a token: acceptance rates, speed-ups, price per million tokens (8).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B10.1; B10.2; B10.3; B10.4; B10.6; B10.9; B10.10; B10.11; B10.12; B10.13; B10.15; B10.24; B5.11.
- **Listing arc.** stars 9/14/10/2; tags inference, infra, applied, MLE; frontier lab, applied AI, big tech; keep clear of the interviewq boxes of B10.1-26 and B5.11; Book 20 (interviews-1) ch. 18 q8 (cache per token), q13 (recompute without a cache), q28 (padding side) and ch. 21 q22-23 (int8 outliers, bfloat16 serving)
- **Data.** e; x; a; c; t;  ; a; c; c; e; p; t; a; n; c; e;  ; a; n; d;  ; s; p; e; e; d; -; u; p;  ; f; o; r; m; u; l; a; s;  ; w; i; t; h;  ; s; e; e; d; e; d;  ; c; h; e; c; k; s;  ; (; l; a; b; .; s; p; e; c; u; l; a; t; i; v; e; .; v; e; r; i; f; y;  ; a; s;  ; a;  ; s; e; c; o; n; d;  ; r; o; u; t; e; ); ;;  ; q; u; e; u; e; i; n; g;  ; o; n;  ; l; a; b; .; s; e; r; v; e; s; i; m;  ; w; i; t; h;  ; a;  ; f; i; t; t; e; d;  ; c; o; s; t; ;;  ; s; e; e; d; e; d;  ; q; u; a; n; t; i; s; a; t; i; o; n;  ; e; r; r; o; r; s
- **Facts to verify.** any published price or hardware figure: dated box and ledger row; otherwise given in the stem

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

No published price, hardware figure, model or benchmark is cited. The chapter's model and accelerator (8 billion parameters, 32 layers, 8 key-value heads of 128, 80 GB, 2 TB/s, 800 TFLOP/s) and every price, rate and cost model are stated as assumptions in the chapter's opening paragraph or in the stems. Every result is computed and checked in `code/interviews-2/14-inference/tests/test_solutions.py` from `python/iv_infer.py`: the roofline step, KV arithmetic, speculative-decoding formulas and seeded checks through `lab.speculative.verify`, `lab.servesim.simulate` on `lab.trace.poisson_trace` (static and continuous batching, chunked prefill, a load sweep), a seeded quantised linear head, a seeded LRU prefix cache, and paired and unpaired sample sizes. No firm is named. No chart was needed in the stems.
