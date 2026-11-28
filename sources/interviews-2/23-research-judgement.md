# 23. Research Judgement --- brief and source ledger

## Brief

- **Kind.** questions: 25, 14 pp
- **Hook.** Judgement under uncertainty: which experiment to run next, how to read a strange result, when to stop a line of work, and how to spend a fixed compute budget.
- **Sections.** Choosing the next experiment: the cheapest test that would change your mind (6); Interpreting a strange result: too good, too flat, a seed that disagrees (7); Kill or continue: stopping rules, sunk cost, partial evidence (6); Prioritising under a compute budget: small runs first, what transfers, when to scale (6).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B11.17; B11.18; B11.19; B11.20; B11.21; B11.26; B6.23; B6.21.
- **Listing arc.** stars 5/10/8/2; tags research, pretraining, post-training, evals; frontier lab, any; keep clear of the interviewq boxes, exercises and weekend problems of B11.17-28 and B6.23; Book 20 (interviews-1) ch. 21 (debugging a single run by symptom)
- **Data.** s; e; e; d; e; d;  ; s; i; m; u; l; a; t; i; o; n; s;  ; o; f;  ; e; x; p; e; r; i; m; e; n; t; s;  ; w; h; o; s; e;  ; s; e; e; d; s;  ; f; l; i; p;  ; a;  ; c; o; n; c; l; u; s; i; o; n; ,;  ; e; x; p; e; c; t; e; d; -; v; a; l; u; e;  ; a; r; i; t; h; m; e; t; i; c;  ; f; o; r;  ; s; t; o; p; p; i; n; g;  ; d; e; c; i; s; i; o; n; s
- **Facts to verify.** none expected: arithmetic and mechanisms derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

Every scenario is invented and its inputs (hours, probabilities, values, gains, budgets) are stated in the stem. Every number is recomputed in `code/interviews-2/23-research-judgement/tests/test_solutions.py` from `python/iv_judgement.py`, with seeded simulations for the streak stopping rule (q15, beside an exact dynamic program) and for proxy runs ranking ten recipes (q20, whose one seeded draw is the chapter's chart, written by `figures/fig_proxy.py` into `figdata/interviews-2/23-research-judgement/proxy.csv`). The one-over-width learning-rate rule of q21 is stated as an approximation with its mechanism, not as a cited result. No firm is named.
