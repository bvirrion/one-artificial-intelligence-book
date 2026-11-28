# 15. Back-of-the-Envelope Estimates --- brief and source ledger

## Brief

- **Kind.** questions: 25, 12 pp
- **Hook.** Estimates an interviewer expects in a minute or two: the memory of a model in training and in serving, the time of a step and of a run, the cost of a run, and the cost and capacity of a serving fleet.
- **Sections.** Memory: weights, optimiser states, activations, the cache (6); Step time and run time: FLOPs, utilisation, tokens per second (6); The cost of a run: accelerator-hours, failures, what the bill includes (6); Serving cost and capacity: tokens per second per accelerator, cost per million tokens, a fleet for a traffic level (7).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B5.12; B6.24; B8.11; B10.24; B19.7; B19.11; Book 7 ch. 24 and 27 (recall only).
- **Listing arc.** stars 6/10/7/2; tags infra, pretraining, inference, research, applied; any, frontier lab; keep clear of the interviewq boxes of B5.12, B6.24, B10.24, B19.7 and B19.11; Book 20 (interviews-1) timed test 1 q11; ch. 12 and 14 of this book (no repeated sizing)
- **Data.** e; v; e; r; y;  ; e; s; t; i; m; a; t; e;  ; r; e; c; o; m; p; u; t; e; d;  ; e; x; a; c; t; l; y;  ; a; n; d;  ; a; g; a; i; n; s; t;  ; l; a; b; .; a; c; c; o; u; n; t; i; n; g;  ; w; h; e; r; e;  ; i; t;  ; a; p; p; l; i; e; s
- **Facts to verify.** stems state hardware speeds and prices as assumptions; an answer quoting a real price or speed uses a dated box and a ledger row

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

No real price, accelerator speed, model or published run is cited. The accelerator (80 GB, 1,000 TFLOP/s bf16, 3 TB/s, 2 dollars an hour, 40 % utilisation) is stated as an assumption in the chapter's opening paragraph, and every other input (traffic, prices, token counts, a reported run) in the stems. The report in q21 is invented for the question. Every estimate is recomputed exactly in `code/interviews-2/15-back-of-envelope/tests/test_solutions.py` from `python/iv_estimate.py`, with `lab.accounting` (`parameters`, `flops`, `memory_bytes`) for the parameter, FLOP and activation counts, and a seeded Monte Carlo for the cost interval. No firm is named. No chart was needed in the stems.
