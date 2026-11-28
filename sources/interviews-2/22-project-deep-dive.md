# 22. Your Project in Depth --- brief and source ledger

## Brief

- **Kind.** questions: 25, 14 pp
- **Hook.** The depth round on your own work: the walk-through, the evaluation and the baselines, the trade-offs, the numbers under questioning, and how to prepare a project from this series so that it survives.
- **Sections.** The walk-through: the problem, your part, the result, in five minutes (5); Evaluation and baselines: why that metric, which baseline, how many seeds (6); Trade-offs and hindsight: what you would change, what did not work (5); Numbers under questioning: a gain within the noise, a cost you did not measure (5); Preparing from this series' projects: turning a project chapter into a defended result (4).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B19.22; B19.24; B11.18; B11.20; B11.25; the project chapters of Books 1-19.
- **Listing arc.** stars 8/10/6/1; tags research, every engineering role; any; keep clear of the interviewq boxes of B19.22-24 and B11.25; One Quant Book 19 ch. 20's questions (same family, different field)
- **Data.** t; h; e;  ; n; u; m; e; r; i; c;  ; q; u; e; s; t; i; o; n; s;  ; (; s; e; e; d;  ; n; o; i; s; e; ,;  ; a;  ; g; a; i; n; '; s;  ; i; n; t; e; r; v; a; l; ,;  ; a;  ; c; o; s; t; );  ; c; h; e; c; k; e; d;  ; b; y;  ; s; e; e; d; e; d;  ; s; i; m; u; l; a; t; i; o; n; s; ;;  ; t; h; e;  ; r; e; s; t;  ; N; O; N; N; U; M; E; R; I; C; ,;  ; w; i; t; h;  ; p; l; a; c; e; h; o; l; d; e; r; s;  ; f; o; r;  ; t; h; e;  ; r; e; a; d; e; r; '; s;  ; o; w; n;  ; f; a; c; t; s
- **Facts to verify.** reported formats of depth or project rounds: ledger rows, no firm named

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

The chapter describes no firm's interview format and names no firm; the general shape of a design or depth round is already sourced in ch. 16's dated box (reused Book 20 ledger rows, low confidence stated), and this chapter makes no further claim about formats, so no new row was needed. Every example figure (accuracies, prices, timings, budgets) is invented and stated in the stem or the answer. The computed numbers are checked in `code/interviews-2/22-project-deep-dive/tests/test_solutions.py` from `python/iv_project.py`, with seeded simulations for the expected range of five normal draws, the optimism of the best of 20 configurations, a timing benchmark with warm-up, and a grader that flips 15 % of verdicts. Thirteen answers are structural and listed in `NONNUMERIC`. No personal detail and no interview recollection is asked for.
