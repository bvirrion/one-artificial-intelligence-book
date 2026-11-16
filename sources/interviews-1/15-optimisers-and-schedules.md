# 15. Optimisers and Schedules --- brief and source ledger

## Brief

- **Kind.** questions: 25, 11 pp
- **Hook.** Momentum, Adam and AdamW in numbers, warmup and decay schedules, and batch size: the learning-rate scaling rules, accumulation, and when a larger batch stops helping.
- **Sections.** Momentum and SGD: effective step, heavy ball on a quadratic (5); Adam's mechanics: bias correction at step 1, epsilon, the update's size, AdamW against L2 (7); Warmup and schedules: why warmup, cosine against step decay, restarts (6); Batch size: linear scaling, gradient accumulation equivalence, critical batch size (7).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B3.11; B3.12; B6.12; B6.21; B8.5.
- **Listing arc.** stars 7/11/6/1; tags research, pretraining, MLE; any; keep clear of the interviewq boxes of B3.11-12
- **Data.** hand-computed Adam steps checked against torch.optim; accumulation equivalence asserted bit for bit or to a stated tolerance
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.** Every number is an exponential average, a schedule value, a stability condition, a quadratic-model derivation or a seeded run, recomputed in `code/interviews-1/15-optimisers-and-schedules/tests/test_solutions.py`, where the hand-computed Adam, AdamW and momentum steps are checked against `torch.optim` (torch 2.14.0+cpu) and the float16 limits against numpy.

- near-ok iq:iv1:optimisers-and-schedules:16 iq:dl:pytorch-tensors:6: the lesson box is about a weight average that stops changing in low precision; this asks for the share the initial weights keep in the average, and its bias correction.
