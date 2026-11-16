# 9. Leakage and Evaluation --- brief and source ledger

## Brief

- **Kind.** questions: 20, 10 pp
- **Hook.** Spot the leak and read the suspicious result: a score that is too good, a split that shares people or time, preprocessing fitted on everything, and how to split so that the test says something.
- **Sections.** Spot the leak: target, temporal, group and preprocessing leakage in described pipelines (8); Read the suspicious result: a jump in score, a validation set better than training, a false tie (6); Split the data: grouped, time-ordered, stratified, near-duplicates and contamination across splits (6).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B2.9; B2.10; B2.12; B6.8; B11.4; B11.5.
- **Listing arc.** stars 6/9/4/1; tags DS, MLE, evals, applied; any; keep clear of the interviewq boxes of B2.10, B2.12, B6.8 and B11.4-5
- **Data.** seeded generated tables where each leak is planted, scored leaky and clean
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

Every number is derived in the answer and recomputed in `code/interviews-1/09-leakage-and-evaluation/tests/test_solutions.py`, where each leak is planted in a seeded generated table and scored leaky and clean (feature selection on noise, target encoding, a grouped data set under 1-NN and logistic regression, augmentation siblings, purged time folds, an AR(1) series).
