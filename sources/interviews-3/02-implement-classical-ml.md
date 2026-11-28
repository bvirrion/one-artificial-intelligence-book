# 2. Implement Classical Machine Learning --- brief and source ledger

## Brief

- **Kind.** questions: 40, 40 pp
- **Hook.** Classical models written from a blank file in NumPy and checked against a brute force or a library: k-means and its edge cases, linear and logistic regression, decision trees and their ensembles, naive Bayes, and the small tools around them (nearest neighbours, PCA, metrics, cross-validation splits).
- **Sections.** k-means: Lloyd's loop, k-means++ seeding, empty clusters, the stopping rule, mini-batch updates (8); Linear and logistic regression: least squares without the normal equations, a stable log-loss and its gradient, L2, softmax regression, Newton steps (9); Decision trees and ensembles: the best split by one sorted scan, regression trees, depth and leaf limits, bagging, a boosting round of stumps (9); Naive Bayes: multinomial with smoothing, in log space, Gaussian and Bernoulli variants, unseen words (5); Around the models: loading and cleaning a table with pandas, nearest neighbours, PCA by SVD and by power iteration, ROC AUC by ranking, stratified and grouped splits (9).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B1.5; B1.6; B1.7; B1.22; B1.25; B2.5; B2.6; B2.7; B2.8; B2.9; B2.10; B2.11; B2.13; B2.14; B2.15; B2.19; B2.20; B2.21; B2.23.
- **Listing arc.** stars 10/16/10/4; tags DS, MLE, research, applied; any; languages Python (NumPy; scikit-learn only as an oracle in tests); keep clear of the interviewq boxes, exercises and weekend problems of B1.5, B1.7, B1.22, B2.5-10, B2.13-15, B2.19-21 and B2.23 (82 boxes); Book 20 ch. 8, 10, 11 ask the same topics on paper: ours ask for the code and its edge cases; and of Book 20 (interviews-1) and Book 21 (interviews-2, same run) stems; One Quant Book 20 (../one-quant-book/parts/interviews-3/), checked by a scratch script until the gate covers it
- **Data.** python/iv_*.py, one file per answer; tests against brute force, exact small cases and scikit-learn; data generated in the script or a bundled scikit-learn table
- **Facts to verify.** none expected: every claim is code run and asserted by the chapter's tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.** Every number in the answers is computed by the chapter code and asserted by `code/interviews-3/02-implement-classical-ml/tests/test_solutions.py`; machine-dependent counts (gradient-descent steps, the digits run) are in tests marked `reference`.
