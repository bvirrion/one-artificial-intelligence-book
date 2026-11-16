# 5. Statistics --- brief and source ledger

## Brief

- **Kind.** questions: 30, 12 pp
- **Hook.** Statistics as the evidence behind a claim about a model: estimators and their bias, intervals and the bootstrap, tests and p-values, power and sample size, and the price of many comparisons.
- **Sections.** Estimators: bias, variance, maximum likelihood and MAP on small cases (6); Intervals and the bootstrap: what an interval means, bootstrap on an accuracy, paired resampling (6); Tests and p-values: one model against another on the same items, McNemar, paired t (6); Power and sample size: how many eval items detect a 2-point gain (6); Many comparisons: best of k seeds, family-wise error, Holm, false discovery rate (6).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B1.20; B1.21; B11.2; B11.24.
- **Listing arc.** stars 8/12/8/2; tags research, evals, DS, MLE; any; keep clear of the interviewq boxes of B1.20-21, B11.2 and B11.24 (A/B tests, peeking and sample-ratio mismatch stay for ch. 27)
- **Data.** exact binomial and normal computations; seeded simulations of coverage, power and best-of-k inflation
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

Every number is derived in the answer and recomputed in `code/interviews-1/05-statistics/tests/test_solutions.py` (scipy, scikit-learn, statsmodels), with seeded simulations of coverage, power and shrinkage.

- near-ok iq:iv1:statistics:26 iq:ev:designing-a-benchmark:3: ours computes Kendall's tau for five models by hand and its exact permutation p-value; Book 11 asks whether a 0.98 correlation over ten models settles the top two, with no computation.
