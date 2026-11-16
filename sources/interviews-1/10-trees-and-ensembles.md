# 10. Trees and Ensembles --- brief and source ledger

## Brief

- **Kind.** questions: 25, 11 pp
- **Hook.** Trees from the split up: impurities, forests and why averaging works, boosting as gradient descent, what XGBoost and LightGBM add, and how far importances and SHAP values can be trusted.
- **Sections.** Splits and impurities: Gini, entropy, variance; a split by hand (5); Bagging and forests: variance of an average, correlation, out-of-bag error (5); Boosting: AdaBoost weights, residuals as gradients, shrinkage and the number of trees (6); XGBoost and LightGBM: second-order gain, leaf weights, histograms, missing values, categories (5); Importances and SHAP: impurity bias, permutation importance with correlated features, additivity (4).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B2.13; B2.14; B2.15; B2.16; B2.17; B2.18.
- **Listing arc.** stars 7/10/7/1; tags DS, MLE, applied; any; keep clear of the interviewq boxes of B2.13-18
- **Data.** hand splits checked exactly; xgboost, lightgbm and shap runs on generated tables, one thread
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

Every number is derived in the answer and recomputed in `code/interviews-1/10-trees-and-ensembles/tests/test_solutions.py`: hand splits checked exactly and against scikit-learn's trees, a Newton leaf checked against XGBoost, exact Shapley values checked against `shap.TreeExplainer`, and seeded forest, bagging and boosting runs on generated tables, one thread. Parameter names quoted in answers 24 (`min_child_weight`, `max_delta_step`) are XGBoost's; no library default is stated.
