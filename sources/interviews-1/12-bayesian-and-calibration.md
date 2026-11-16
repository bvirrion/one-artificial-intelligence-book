# 12. Bayesian Methods and Calibration --- brief and source ledger

## Brief

- **Kind.** questions: 20, 10 pp
- **Hook.** Posteriors and uncertainty: conjugate updates, Bayesian regression and Gaussian processes, ensembles, and calibration measured and repaired.
- **Sections.** Priors and posteriors: Beta-binomial, normal-normal, MAP against the mean (6); Bayesian regression and Gaussian processes: predictive variance, kernels, the cubic cost (5); Uncertainty: aleatoric against epistemic, ensembles, what a softmax score is not (4); Calibration: expected calibration error by hand, reliability diagrams, temperature scaling (5).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B1.19; B1.21; B2.24; B2.25; B2.26; B2.27.
- **Listing arc.** stars 6/8/5/1; tags DS, MLE, research, evals; any; keep clear of the interviewq boxes of B1.19, B2.24-27
- **Data.** exact conjugate updates; ECE and temperature fits on a seeded overconfident classifier
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.** Every number in the chapter is a conjugate update, a closed-form predictive or Gaussian-process formula, a binning computation or a seeded simulation, each recomputed in `code/interviews-1/12-bayesian-and-calibration/tests/test_solutions.py`; the 100-billion-operations rate in answer 18 is stated as an assumption.
