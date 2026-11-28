# 5. Scaling Laws --- brief and source ledger

## Brief

- **Kind.** questions: 20, 10 pp
- **Hook.** Scaling laws as a tool and as a trap: fitting a power law with an irreducible term, compute-optimal model and data sizes, how far a fit may be extrapolated, and what the loss law does not say about sizing for use.
- **Sections.** Power laws and their fits: log-log slopes, the irreducible term, fitting with few points (5); Compute-optimal choices: the 6ND budget, tokens per parameter, isoFLOP curves (5); Extrapolation and its risks: error bars on a fit, breaks, small-scale artefacts, hyperparameter transfer (5); Beyond the loss: sizing for inference, running out of data, downstream metrics against the loss (5).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B6.18; B6.19; B6.20; B6.21; B6.22; B6.23; B6.24; B19.4.
- **Listing arc.** stars 5/8/6/1; tags research, pretraining; frontier lab; keep clear of the interviewq boxes of B6.18-26 and B19.4; Book 20 (interviews-1) timed test 1 q11 (6ND compute of one run)
- **Figures.** one log-log fit with its extrapolation band, from seeded points, if a stem needs it
- **Data.** p; o; w; e; r; -; l; a; w;  ; f; i; t; s;  ; w; i; t; h;  ; s; c; i; p; y;  ; o; n;  ; s; e; e; d; e; d;  ; s; y; n; t; h; e; t; i; c;  ; p; o; i; n; t; s; ,;  ; b; o; o; t; s; t; r; a; p;  ; b; a; n; d; s; ;;  ; l; a; b; .; s; c; a; l; i; n; g; .; f; i; t; _; l; a; w;  ; a; s;  ; a;  ; s; e; c; o; n; d;  ; r; o; u; t; e;  ; o; n;  ; t; h; e;  ; s; a; m; e;  ; r; o; w; s
- **Facts to verify.** a published fitted law's coefficients, if an answer quotes them: ledger row to the paper

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

The law $L = 1.8 + 300 N^{-0.32} + 500 D^{-0.30}$ is invented for the stems and attributed to no paper; no published coefficient is quoted, so no ledger row is needed. Every number is recomputed in `code/interviews-2/05-scaling-laws/tests/test_solutions.py`, with the closed-form optimum, fits (`fit_best`, `fit_law`) and bootstrap bands (`bootstrap_law`) of `lab.scaling` on seeded synthetic isoFLOP runs from `python/iv_scaling.py`. The accuracy link of questions 11 and 18 is given in the stems as an assumption.
