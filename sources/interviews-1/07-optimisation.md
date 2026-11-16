# 7. Optimisation --- brief and source ledger

## Brief

- **Kind.** questions: 25, 11 pp
- **Hook.** Optimisation reasoning: convexity and what it guarantees, step sizes and conditioning, the noise of stochastic gradients, constraints with Lagrange multipliers, and what to do when the loss misbehaves.
- **Sections.** Convexity: which losses are convex, local against global, what fails without it (5); Gradient descent and conditioning: the largest stable step, zig-zag, iterations against condition number (6); Stochastic gradients: noise and batch size, learning rate against noise floor (5); Constraints: Lagrange multipliers, maximum entropy under a mean, projections onto a ball (5); Learning-rate reasoning: divergence, plateaus, what a learning-rate sweep shows (4).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B1.25; B1.26; B1.27; B1.28; B3.11; B3.12.
- **Listing arc.** stars 7/10/7/1; tags research, pretraining, MLE; any; keep clear of the interviewq boxes of B1.25-28
- **Figures.** a contour plot of an ill-conditioned bowl with the zig-zag, from a seeded run, if it earns its place
- **Data.** gradient descent on quadratics: iterations to tolerance against step and condition number
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

Every number is derived in the answer and recomputed in `code/interviews-1/07-optimisation/tests/test_solutions.py`, which also runs the iterations the answers predict (gradient descent, heavy ball, Adam, SGD with noise and averaging, the bilinear game). The brief's optional contour figure was not drawn: question 9 describes the zig-zag in numbers, and a figure would not add a fact the answer lacks.

- near-ok iq:iv1:optimisation:8 iq:mth:the-chain-rule-on-graphs:1: shared symbols "f(x, y)" only; ours is the step limit and step count on a quadratic, Book 1's a hand gradient on a graph. The same holds for questions 9, 18 and 23 against that box (0.46, 0.54, 0.54).
- near-ok iq:iv1:optimisation:11 iq:mth:cvx:lambda: Book 1 asks what a multiplier means in general; ours solves one minimum-norm problem and checks the multiplier as a derivative of the optimal value.
