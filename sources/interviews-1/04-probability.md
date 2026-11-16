# 4. Probability --- brief and source ledger

## Brief

- **Kind.** questions: 35, 13 pp
- **Hook.** Probability with an ML flavour: conditioning and base rates, expectations by linearity and indicators, the Gaussian family, sampling methods, and estimates made by reasoning.
- **Sections.** Conditioning, independence and Bayes' rule: base rates, classifiers at low prevalence (8); Expectations by linearity and indicators: duplicates, collisions, coupon collecting over a vocabulary (8); Distributions and Gaussians: sums, conditionals, maxima of normals, the dot product of random vectors (8); Sampling: inverse CDF, rejection, importance sampling and its variance, reservoir sampling, top-k (6); Estimates by reasoning: hash collisions, unseen tokens, how many samples a check needs (5).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B1.16; B1.17; B1.18; B1.19; B1.20; B1.22.
- **Listing arc.** stars 10/13/9/3; tags research, DS, MLE, evals; any; keep clear of the interviewq boxes of B1.16-22
- **Figures.** a probability region or a tree, where it makes an answer clearer
- **Data.** exact values by fractions or sympy, each with a seeded simulation that agrees
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

Every number is derived in the answer and recomputed exactly (fractions, scipy) in `code/interviews-1/04-probability/tests/test_solutions.py`, each beside a seeded simulation.
