# 16. Regularisation --- brief and source ledger

## Brief

- **Kind.** questions: 15, 8 pp
- **Hook.** The regularisers of networks with their numbers: dropout's scaling, augmentation as an assumption, label smoothing's loss floor, early stopping and weight decay.
- **Sections.** Dropout: inverted scaling, eval mode, variance, dropout before or after a norm (5); Augmentation: what invariance it assumes, when it hurts, test-time augmentation (3); Label smoothing: the target, the loss floor, its effect on calibration (3); Early stopping and weight decay: as regularisers, patience, what decay does under Adam (4).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B2.15; B3.13; B3.11.
- **Listing arc.** stars 5/6/4/0; tags research, MLE, applied; any; keep clear of the interviewq boxes of B3.13
- **Data.** exact smoothed-loss floors; a seeded dropout mean and variance check
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.** Every number is a dropout moment, a smoothed or mixed-target entropy, a correlation formula, a prior read from a penalty or a seeded simulation, recomputed in `code/interviews-1/16-regularisation/tests/test_solutions.py`. Question 4 is reasoning only (`NONNUMERIC`).
