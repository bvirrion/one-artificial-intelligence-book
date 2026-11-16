# 3. Calculus and Matrix Calculus --- brief and source ledger

## Brief

- **Kind.** questions: 25, 11 pp
- **Hook.** Derivatives done by hand and then checked: the chain rule on graphs, Jacobians and gradients with matrix shapes, finite-difference checks and their errors, and curvature.
- **Sections.** Derivatives and Taylor expansions: limits, local models, softplus and friends (4); The chain rule on graphs: fan-out, shared parameters, forward against reverse (5); Gradients with matrix shapes: linear layers, quadratic forms, softmax with cross-entropy, log-sum-exp (7); Gradient checks: step size, central differences, float32 error, relative error thresholds (5); Hessians and curvature: saddles, Newton steps, Hessian-vector products (4).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B1.10; B1.11; B1.12; B1.13; B1.14; B1.15; B3.4.
- **Listing arc.** stars 7/11/6/1; tags research, MLE, pretraining; any; keep clear of the interviewq boxes of B1.10-15 and B3.4
- **Data.** finite-difference error against step size in float32 and float64 (the V-shaped error curve); torch.autograd checks of every hand-derived gradient
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

Every number is derived in the answer and recomputed in `code/interviews-1/03-calculus-and-matrix-calculus/tests/test_solutions.py`, hand-derived gradients against `torch.autograd` in float64. Answer 21 points to Book 3, chapter 28, for the max-margin limit.
