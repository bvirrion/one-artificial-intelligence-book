# 14. Initialisation and Normalisation --- brief and source ledger

## Brief

- **Kind.** questions: 25, 11 pp
- **Hook.** Signal scale through depth: variance propagation and the Xavier and Kaiming scales, batch norm against layer norm and RMS norm, and the train-eval faults that pass every test.
- **Sections.** Signal scale at initialisation: variance through layers, Xavier and Kaiming, residual branches (7); Batch normalisation: statistics, small batches, running averages, train against eval (6); Layer norm and RMS norm: invariances, parameter counts, pre- against post-normalisation (5); Train-eval faults: a model that scores differently in eval mode, frozen statistics, padding (7).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B3.9; B3.10; B5.8; B5.13; B6.21.
- **Listing arc.** stars 7/11/6/1; tags research, pretraining, MLE; any; keep clear of the interviewq boxes of B3.9-10, B5.8 and B5.13
- **Data.** seeded deep MLPs: activation and gradient scales per layer for each initialisation; batch-norm train/eval mismatch staged on a generated task
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.** Every number is a variance computation, a closed-form statistic or a seeded network, recomputed in `code/interviews-1/14-initialisation-and-normalisation/tests/test_solutions.py`; the one library behaviour quoted (answer 11: PyTorch 2.14 refuses a batch of one per channel in training mode) is the error that the installed torch 2.14.0+cpu raises, asserted there with `pytest.raises`.
