# 12. Project: An End-to-End Tabular Classifier --- brief and source ledger

## Brief

- **Kind.** project
- **Hook.** A first attempt on a public bank-calling table reaches an AUC of 0.95 in ten lines. By the end of this project, on the same table, our honest AUC is well below that, and we can defend every point of the fall. The honest number is the project's deliverable.
- **Sections.** The goal and the prediction contract; Stage 1: reading the data's documentation; Stage 2: a baseline in a pipeline; Stage 3: splitting in time; Stage 4: the leakage audit; Stage 5: other models; Stage 6: a threshold with a cost; Stage 7: one look at the test set.
- **Defines.** sentinel value; prediction contract.
- **Uses (defined elsewhere).** ch. 6: one-hot encoding; ch. 7: logistic regression, scaling; ch. 9: metrics, cross-validation, PR curve; ch. 10: all leakage classes, pipeline, audit; ch. 11: k-NN, SVM; Book 1 ch. 21: bootstrap for the final interval; forward pointers: fairness audit (Book 15 ch. 12), production (Book 15 ch. 1 and 6), trees in the next part.
- **Listing arc.** acceptance: the audit passes on the final pipeline and flags the naive one; a mutant that keeps duration must fail the test; the test set is opened once, by a script that refuses a second run unless told; the result is reported with a bootstrap interval; s01 new file: load, shape, prevalence, and prevalence by month (Phase A: 6 percent in the first three quarters of rows, 26 percent in the rest); s02 ten-line naive model (failure below); s03 write the prediction contract: what is known before the call; remove duration; s04 Pipeline with ColumnTransformer: scaler and one-hot, logistic regression; s05 unknown category at predict time (failure below); handle_unknown; s06 pdays = 999 as a number (failure below); a was-contacted flag; s07 time-ordered CV: every number falls; s08 run ch. 10's audit: which fields are proxies for time? The macro columns: Phase A AUC 0.71 with them, 0.59 without, in time. Decide and defend; s09 k-NN and SVM on a subsample, time and score; s10 threshold from a stated invented call cost and profit, chosen on validation; s11 final test, bootstrap interval, a short model card
- **Staged failures.** wrong: duration in the features, random split: excellent score, useless before the call; crashes: a category unseen in training raises at predict time; wrong: a sentinel 999 treated as a large number of days; wrong: random split on a table whose base rate moves by a factor of four in time
- **Figures.** the AUC ladder from naive to honest, one bar per correction; prevalence over the file's order; PR curves for the models; profit against threshold
- **Lab components.** none
- **Data.** Generated campaign table, seeded, about 40,000 rows, with a planted imbalance near 1 in 9 and a planted leak; said to be generated. No download, and no real person's record.
- **Weekend problem.** The call-centre budget. A cost model with stated invented figures. Named result: profit per thousand calls at the chosen threshold, with its interval, against calling everyone and against the leaky model's promise.
- **Facts to verify.** Moro, Cortez, Rita 2014 dataset paper; dates of the campaign; ordering of the file by date, from bank-additional-names.txt; UCI's note on duration, quoted exactly

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Moro, Cortez and Rita, A data-driven approach to predict the success of bank telemarketing, Decision Support Systems 62, 22-31, 2014 | Crossref record | https://api.crossref.org/works/10.1016/j.dss.2014.03.001 | 2026-11-05 | metadata only; paper not read | omsources |
| F2 | UCI page warns that the duration is not known before a call (ch. 10, F4) | UCI Bank Marketing page | https://archive.ics.uci.edu/dataset/222/bank+marketing | 2026-11-05 | page text read; no data fetched | Stage 1 |

## What the steps changed

- All data generated (user ruling). Overall base rate 0.134, not the brief's 1 in 9; 0.07-0.08 for seven tenths, then 0.20, 0.31, 0.31.
- The macro columns add nothing under a split in time (0.608 with and without), and 11 points under random folds. The probe's 0.71/0.59 in time was a real table.
- SVC with defaults validates at 0.498 (fits 0.736). An adjusted SVC reaches 0.603, flattered by a four-setting search on the validation rows.
- The acceptance test's first permutation permuted only the training labels and failed the honest pipeline (0.557): a model fitted to noise, scored on true labels, is not at chance when the columns are informative. Fixed by permuting every label.
- On the test period (base rate 0.308) calling everyone beats every filter: 7 315 against 4 649 per thousand. The weekend problem is built on it.
- The acceptance test catches no leak planted inside an allowed column (exercise 7).
