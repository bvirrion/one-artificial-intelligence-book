# 8. Supervised Learning Basics --- brief and source ledger

## Brief

- **Kind.** questions: 30, 12 pp
- **Hook.** The basics every ML interview checks: bias and variance, regularisation, linear and logistic models, the metrics and their denominators, and cross-validation done honestly.
- **Sections.** Bias and variance: decompositions by hand, k-NN and polynomial cases, what more data fixes (6); Regularisation: ridge and lasso geometry, sparsity, the prior behind each (6); Linear and logistic models: coefficients, odds, separable data, scaling (6); Metrics: precision, recall, F1, ROC and PR curves, log loss, MAE against MSE (7); Cross-validation: fold counts, nested search, what the best score means (5).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B2.5; B2.6; B2.7; B2.8; B2.9.
- **Listing arc.** stars 10/12/7/1; tags DS, MLE, applied, research; any; keep clear of the interviewq boxes of B2.5-9 (and quant Book 18 ch. 21, which other readers may know: our own wording, other numbers)
- **Data.** scikit-learn checks on generated tables; exact metric arithmetic
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

Every number is derived in the answer and recomputed in `code/interviews-1/08-supervised-basics/tests/test_solutions.py`, with scikit-learn on generated tables (ridge, lasso, metrics, dummy classifiers under leave-one-out) and seeded simulations of the bias, variance and optimism the answers derive.

- near-ok iq:iv1:supervised-basics:21 iq:cml:linear-regression:2: Book 2 asks which of absolute and squared error to choose for a model; ours computes the three minimising constants, including the pinball quantile, on ten values, and shows the flat minima.
