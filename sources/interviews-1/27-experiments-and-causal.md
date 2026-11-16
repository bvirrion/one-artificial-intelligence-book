# 27. Experiments and Causal Reasoning --- brief and source ledger

## Brief

- **Kind.** questions: 25, 11 pp
- **Hook.** Online experiments and causal claims: A/B test design and power, peeking and sample-ratio mismatch, variance reduction, and confounding, Simpson's paradox and difference-in-differences. Written last, after Book 15.
- **Sections.** A/B design and power: units, duration, minimum detectable effect, ratio metrics (6); Peeking and sample-ratio mismatch: false positives from repeated looks, an SRM test by hand (5); Variance reduction: pre-period covariates, stratification (4); Causal reasoning: confounding, Simpson's paradox, selection bias, difference-in-differences, instruments (10).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B11.2; B11.20; B15.22; B15.23; B15.26.
- **Listing arc.** stars 7/11/6/1; tags DS, MLE, applied, evals; big tech, applied AI, data team; keep clear of the interviewq boxes of B11.2, B11.20 and Book 15 ch. 22-23, read once Book 15 has landed
- **Data.** exact power and SRM computations; seeded simulations of peeking and of a confounded comparison
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.** Every number in the answers is derived in the answer and asserted in
`code/interviews-1/27-experiments-and-causal/tests/test_solutions.py`: sample sizes from the two-proportion formula,
allocation variances, the chi-square split test, Simpson and confounding tables, levels against logs, regression to
the mean (seeded), two correlated looks and the constant boundary by bivariate-normal integration, the power and
expected sample size of that boundary, weekly weighting, two ratio-metric definitions, covariate and stratified
adjustment (seeded), a supply-capped market, survivorship, the Wald ratio, inverse-propensity weights by hand, a
mediator, a cut-off with local linear fits (seeded), baseline adjustment against change scores (seeded), a noisy
proxy by normal equations and simulation, cost-weighted allocation, the detection size of a small mismatch (seeded),
triggered and diluted sample sizes, and six estimators over 200 seeds of a simulated confounded world. The threshold
2.178 is computed, not quoted. No paper, method name with an author or published result is cited. Written before
Book 15 landed (ch. 22, 23 and 26 still placeholders): the questions avoid the boxes of B11.2, B11.17, B11.18 and
B11.20, and the listing steps, staged failures and weekend-problem angles of B15.22, B15.23 and B15.26 (naive
peeking against the number of looks, always-valid tests, session-randomised analysis, the bot-filter mismatch and its
bias, the delta-method variance, weak instruments, non-parallel pre-trends, novelty, segments); the box and
originality checks must be rerun once Book 15 is written.
