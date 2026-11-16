# 19. Self-Supervised Learning --- brief and source ledger

## Brief

- **Kind.** questions: 15, 8 pp
- **Hook.** Learning from the data itself: contrastive losses and their bound, temperature, collapse and how each method avoids it, and masking.
- **Sections.** Contrastive losses: InfoNCE by hand, the log N bound, temperature, batch size (6); Collapse: complete and dimensional collapse, stop-gradients, predictors, variance terms (5); Masking: masking ratio, what a masked autoencoder reconstructs, probes against fine-tuning (4).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B3.23; B3.24; B3.25; B3.26.
- **Listing arc.** stars 5/6/4/0; tags research, MLE; any; keep clear of the interviewq boxes of B3.23-26
- **Data.** exact InfoNCE values; a seeded collapse check on a tiny siamese pair
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.** Every number is derived and checked in `code/interviews-1/19-self-supervised/tests/test_solutions.py`,
including the seeded collapse run on a linear siamese encoder (invariance only, plus a variance hinge, plus a covariance
penalty). The recipes described (a negative queue, a moving-average target, the 80/10/10 masking rule, redundancy
reduction, a uniformity measure) are stated as hypotheticals with their numbers, not attributed.
