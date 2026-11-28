# 19. Designing Classic ML Systems --- brief and source ledger

## Brief

- **Kind.** questions: 12, 18 pp
- **Hook.** Long worked prompts on the systems big technology companies have run for years: recommendation, search, advertising and content moderation, with candidate generation, ranking, feedback loops and evaluation.
- **Sections.** Recommendation: a feed, a marketplace, a cold-start-heavy catalogue (3); Search: product search, document search with a language model in the loop, query understanding (3); Advertising: click prediction and calibration, an auction's inputs, budget pacing (3); Moderation: a classifier cascade at a base rate, human review queues, an appeals loop (3).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B15.14; B15.15; B15.16; B15.17; B15.18; B15.19; B15.20; B15.22; B15.27; B15.28; B18.2; B18.6.
- **Listing arc.** stars 0/0/3/9; tags MLE, DS, applied, safety; big tech, applied AI; keep clear of the interviewq boxes, exercises and weekend problems of B15.14-28 and B18.2, B18.6; Book 20 (interviews-1) ch. 27-28 (experiments, recommendation and ranking)
- **Data.** t; r; a; f; f; i; c; ,;  ; c; a; n; d; i; d; a; t; e;  ; c; o; u; n; t; s; ,;  ; l; a; t; e; n; c; y;  ; b; u; d; g; e; t; s;  ; a; n; d;  ; b; a; s; e; -; r; a; t; e;  ; a; r; i; t; h; m; e; t; i; c;  ; c; o; m; p; u; t; e; d;  ; b; y;  ; a;  ; t; e; s; t; e; d;  ; s; c; r; i; p; t; ;;  ; l; a; b; .; r; a; n; k; m; e; t; r; i; c; s;  ; a; n; d;  ; l; a; b; .; e; x; p; s; i; m;  ; a; s;  ; s; e; c; o; n; d;  ; r; o; u; t; e; s;  ; w; h; e; r; e;  ; t; h; e; y;  ; a; p; p; l; y
- **Facts to verify.** none expected

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

No real platform, firm, price, auction rule of a named exchange or published system is cited. Every input to the twelve worked answers (traffic, candidate counts, funnel rates, half-lives, click delays, budgets, base rates, review times) is stated as an assumption by the interviewer in round 1 of each answer. Every number is recomputed in `code/interviews-2/19-design-classic-ml/tests/test_solutions.py` from `python/iv_design_classic.py`, with a seeded budget-pacing simulation (q9) and a seeded review-queue simulation (q11). The practices described (multi-task ranking with a reserved exploration share, market-level randomisation and design effects, position-bias correction by swaps, negative downsampling with recalibration, delayed-feedback windows, second-price charging by expected value, throttling pacers, cascades with human review, random audits beside appeals) are standard and recall the owner chapters of Books 15 and 18 and Book 20 ch. 27-28; no claim depends on a firm's practice. No firm is named.
