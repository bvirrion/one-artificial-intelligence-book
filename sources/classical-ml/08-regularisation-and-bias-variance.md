# 8. Regularisation and Bias-Variance --- brief and source ledger

## Brief

- **Kind.** lesson
- **Hook.** A degree-12 curve with coefficients in the thousands drops most of its test error when we add one small term to the loss. Then we refit it on 500 fresh datasets, split its error into three measured pieces, and watch them add up to the fourth decimal.
- **Sections.** Coefficients that explode; Ridge; Lasso; The prior behind the penalty; The decomposition, measured; Choosing the strength.
- **Defines.** regularisation; L2 penalty; L1 penalty; ridge regression; lasso; soft thresholding; coordinate descent; regularisation path; learner bias; learner variance; irreducible error; bias-variance decomposition.
- **Uses (defined elsewhere).** Book 1 ch. 21: maximum a posteriori estimate, bias (of an estimator); Book 1 ch. 17: variance; Book 1 ch. 7: SVD (ridge shrinks singular directions); ch. 5: capacity, hyperparameter; ch. 6: basis expansion; ch. 7: feature scaling; forward pointers: weight decay in optimisers (Book 3 ch. 11), regularising networks (Book 3 ch. 13), double descent (Book 3 ch. 27).
- **Listing arc.** s01 new file: noisy sine at degree 12, print the coefficients and test error; s02 add ridge in closed form; a path over lambda; s03 change a column's units (failure below); s04 penalise the intercept (failure below); s05 new file: lasso by subgradient descent (failure below); no coefficient reaches zero; s06 replace it by coordinate descent with soft thresholding; exact zeros; s07 new file: p > n synthetic table, ridge and lasso paths; s08 correlated pair: which one lasso keeps, over 50 resamples; s09 MAP check: ridge equals a Gaussian prior, lasso a Laplace prior; numerically for ridge; s10 new file: decomposition: 500 datasets, a grid of test points; bias squared, variance, noise; the sum must match the mean squared error (test); s11 the same across lambda: the U; s12 choose lambda by validation; how near it comes to the true minimum; s13 scikit-learn's Ridge and Lasso must agree; beware its alpha convention
- **Staged failures.** wrong: a penalty on unscaled features depends on the units: metres against kilometres changes the fit; wrong: a penalised intercept drags predictions towards zero; wrong: lasso by subgradient looks sparse only after rounding
- **Figures.** coefficient paths for ridge and lasso; bias squared, variance and noise against lambda, stacked with the measured total; the L1 and L2 balls and why corners give zeros (schematic with computed contours); fitted curves from 20 datasets at low and high lambda
- **Lab components.** none
- **Data.** synthetic
- **Weekend problem.** The decomposition audit. Prove the identity and then measure it on a learner of your choice. Named result: the lambda that minimises the measured risk, the one a 5-fold validation picks, and the excess risk between them.
- **Facts to verify.** Hoerl and Kennard 1970; Tibshirani 1996; Geman, Bienenstock, Doursat 1992; scikit-learn alpha convention, in its documentation

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

## Ledger

| # | Claim | Source | URL | Accessed | Evidence | Used in |
|---|---|---|---|---|---|---|
| F1 | Hoerl and Kennard, Ridge Regression: Biased Estimation for Nonorthogonal Problems, Technometrics 12(1), 55-67, 1970 | Crossref record | https://api.crossref.org/works/10.1080/00401706.1970.10488634 | 2026-11-05 | metadata only; paper not read | omsources |
| F2 | Tibshirani, Regression Shrinkage and Selection via the Lasso, JRSS B 58(1), 267-288, 1996 | Crossref record | https://api.crossref.org/works/10.1111/j.2517-6161.1996.tb02080.x | 2026-11-05 | metadata only; paper not read | omsources |
| F3 | Geman, Bienenstock and Doursat, Neural Networks and the Bias/Variance Dilemma, Neural Computation 4(1), 1-58, 1992 | Crossref record | https://api.crossref.org/works/10.1162/neco.1992.4.1.1 | 2026-11-05 | metadata only; paper not read | omsources |

## What the steps changed

- Hook: the largest coefficient is 410, not thousands. Said what printed.
- 500 datasets were not enough: at low strengths the variance is heavy-tailed (20 of 2,000 datasets hold 59 percent of the error, from gaps at the interval's edges). Two runs at 500 gave a different best strength, so s11 uses 4,000, and the audit 2,000.
- Sum and measurement agree to about the third decimal, not the brief's fourth.
- Audit: the 5-fold rule's mean excess at n = 25 is dominated by one dataset (77 percent), and its median is negative. Reported as such.
