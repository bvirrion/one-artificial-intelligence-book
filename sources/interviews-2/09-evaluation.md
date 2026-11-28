# 9. Evaluation --- brief and source ledger

## Brief

- **Kind.** questions: 35, 15 pp
- **Hook.** Evaluating language models so that a claim survives questioning: what a benchmark measures, how graders fail, how contamination is detected, how two models are compared on shared items, and what agent and production evaluations add.
- **Sections.** Benchmarks and what they measure: saturation, item quality, construct validity (6); Grading: exact match, model graders and their biases, rubrics, agreement (7); Contamination: detection tests, perturbed twins, what a clean score needs (6); Comparing two models: clustered items, prompt and seed variance, grader noise, how many items (8); Agents, long tasks and production: success rates over trials, Goodhart, regression suites (8).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B11.1; B11.2; B11.3; B11.4; B11.5; B11.6; B11.7; B11.9; B11.10; B11.11; B11.12; B11.13; B11.18; B5.25; B6.8.
- **Listing arc.** stars 9/14/10/2; tags evals, research, post-training, applied; frontier lab, applied AI, any; keep clear of the interviewq boxes of B11.1-16 and B11.18; Book 20 (interviews-1) ch. 5 (q10-13 paired and unpaired comparisons and power, q19 sign test, q26 rank correlation, q29 tasks of items, q30 reweighting): go to clustered items, graders, prompts and agents instead
- **Data.** s; e; e; d; e; d;  ; s; i; m; u; l; a; t; i; o; n; s;  ; o; f;  ; c; l; u; s; t; e; r; e; d;  ; b; e; n; c; h; m; a; r; k; s; ,;  ; g; r; a; d; e; r;  ; n; o; i; s; e;  ; a; n; d;  ; p; a; s; s; ^; k; ;;  ; l; a; b; .; e; v; a; l; s; t; a; t; s;  ; a; s;  ; a;  ; s; e; c; o; n; d;  ; r; o; u; t; e
- **Facts to verify.** none expected: arithmetic and mechanisms derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

Every number is either given in a stem as an assumption (key errors, grader error rates, scores, p-values, traffic shares, costs) or computed and checked in `code/interviews-2/09-evaluation/tests/test_solutions.py`: grader corrections and a seeded parametric bootstrap of their audit, a seeded clustered benchmark and a seeded agent suite measured with `lab.evalstats` (`paired_diff`, `mean_ci` with clusters, `holm`, `bh`), beta-binomial pass^k estimates, n-gram survival, design effects, Elo win rates and the arithmetic of release gates (`python/iv_evals.py`). The Elo convention (400 points per factor of ten) is stated in the stem as an assumption. No firm, model, benchmark or paper is named. No chart was needed in the stems.
