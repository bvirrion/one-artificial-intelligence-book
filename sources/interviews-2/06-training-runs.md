# 6. Training Runs --- brief and source ledger

## Brief

- **Kind.** questions: 30, 14 pp
- **Hook.** Reading a run from its logs: what the loss and the gradient norm say, how spikes start and are stopped, what a learning-rate or batch change shows, the resume and determinism bugs that hide in curves, and numerics that drift.
- **Sections.** Reading the loss of a language model: plateaus, slopes, noise, train against validation (6); Spikes and divergence: loss and gradient-norm spikes, Adam's second moment, what each fix does (7); Learning rate, batch and warmup in a live run: what the curves say (5); Resume and determinism: data order after a restart, optimiser and scheduler state, random streams (6); Numerics: low-precision drift, tracing a NaN, logit growth, attention entropy collapse (6).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B6.1; B6.10; B6.11; B6.12; B6.13; B6.14; B6.15; B6.16; B6.25; B8.18; B8.20; B3.14.
- **Listing arc.** stars 7/12/9/2; tags pretraining, research, infra; frontier lab, any; keep clear of the interviewq boxes of B6.10-17, B6.25 and B8.18-20; Book 20 (interviews-1) ch. 15 (schedules, AdamW, batch scaling) and ch. 21 (q9 warmup divergence, q10-11 periodic dips and a NaN step, q13 float16 underflow, q24 resume without optimiser state, q27 clipping): ask about language-model runs and their logs instead
- **Figures.** stems may show a seeded-run chart (loss or gradient norm), with the numbers also given in words, as the 2026-11-14 sync allowed for Book 20 ch. 21
- **Data.** s; e; e; d; e; d;  ; t; i; n; y;  ; t; r; a; n; s; f; o; r; m; e; r;  ; o; r;  ; M; L; P;  ; r; u; n; s;  ; i; n;  ; p; y; t; h; o; n; /; i; v; _; *; .; p; y;  ; t; h; a; t;  ; s; t; a; g; e;  ; e; a; c; h;  ; s; y; m; p; t; o; m;  ; w; i; t; h;  ; i; t; s;  ; f; a; u; l; t;  ; a; n; d;  ; f; i; x; ,;  ; e; a; c; h;  ; t; e; s; t;  ; u; n; d; e; r;  ; a; b; o; u; t;  ; 2; 0;  ; s; ,;  ; p; r; o; c; e; s; s; o; r; -; s; e; n; s; i; t; i; v; e;  ; d; i; g; i; t; s;  ; a; s;  ; r; e; f; e; r; e; n; c; e;  ; t; e; s; t; s
- **Facts to verify.** none expected: arithmetic and mechanisms derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

Every number is either given in a stem as an assumption (batch sizes, rates, failure intervals, per-domain losses) or measured and recomputed in `code/interviews-2/06-training-runs/tests/test_solutions.py`: the unigram and bigram plateaus of the base corpus under the frozen 512-token table, seeded tiny runs of `lab.gpt` resumed exactly and with a reseeded generator (`python/iv_runs.py`; their digits are `reference` tests), a gradient noise scale at the run's final weights, and bfloat16 rounding of weights, sums and cross-entropies. No firm, run or paper is named. No chart was needed in the stems.
