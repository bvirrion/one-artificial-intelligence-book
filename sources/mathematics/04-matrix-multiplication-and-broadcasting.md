# 4. Matrix Multiplication and Broadcasting --- brief and source ledger

## Brief

- **Kind.** lesson (15 pp)
- **Hook.** A loss written ((pred - y)**2).mean() runs without complaint, returns a plausible number, and its best fit is the wrong line. pred has shape (n, 1) and y has shape (n,).
- **Sections.** Composition; The product and its shapes; Order matters; A matrix as a batch of vectors; Broadcasting; The bug that broadcasting hides; What a product costs.
- **Defines.** matrix product; shape; broadcasting.
- **Uses (defined elsewhere).** BLAS (Book 7 ch. 12: one clause, no definition, why @ beats a Python loop); FLOP counting (Book 5 ch. 12 owns resource accounting: here operations are simply counted).
- **Listing arc.** s01 apply B then A to F point by point (recall ch. 3); s02 A @ B does both: each column of the product is A times a column of B; s03 the entry formula by triple loop against @; the rule (m, n)(n, p) gives (m, p); s04 a shape mismatch: the real message, read term by term; s05 rotate-then-shear against shear-then-rotate: no error, different pictures; s06 * against @ on square matrices: no error, different numbers; s07 (AB)^T = B^T A^T and the inverse of a product, checked; s08 rows of X as data points: X @ w as a batch of dot products; s09 broadcasting: scalar, then align right and stretch ones; a table from np.broadcast_shapes, including one that raises; s10 centring: X - X.mean(0) is right, X - X.mean(1) raises for a non-square X and is silently wrong for a square one; s11 the payoff: pairwise distances with a new axis, against the double loop; s12 the hook: pred (n, 1) minus y (n,) is an n by n matrix; print its shape and the wrong loss; s13 grid-search the slope under each loss: the buggy loss has its minimum at a different slope. Use a grid here, since gradient descent is not yet taught; report what the run shows, whichever way it goes; s14 the guard: an assert on shapes, keepdims; rerun; s15 chain order: (AB)C against A(BC) for rectangular shapes, operations counted exactly, with one laptop timing; Laptop: instant apart from s15, seconds at most; list s15 in MEASURED.txt if it prints a time
- **Staged failures.** crashes: shape mismatch with the real error; wrong: non-commuting order; wrong: * in place of @; wrong: axis confusion that only a non-square array would reveal; wrong: the (n, 1) against (n,) loss
- **Figures.** schematic: broadcasting's alignment and stretching; chart: the two pictures of s05; chart: correct and buggy loss against slope
- **Data.** Synthetic, seeded.
- **Weekend problem.** The matrix chain. Named result: the chain-order saving, the ratio of worst to best parenthesisation for a chain ending in a vector, which foreshadows why ch. 12's backward sweep is cheap.
- **Facts to verify.** NumPy broadcasting rules (docs)

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Broadcasting compares shapes from the right; two lengths are compatible when equal or one is 1; missing lengths count as 1; incompatible shapes raise ValueError; result takes the largest length | NumPy user guide, General broadcasting rules | https://numpy.org/doc/stable/user/basics.broadcasting.html | 2026-11-05 | Page quoted: "It starts with the trailing (i.e. rightmost) dimension"; "they are equal, or one of them is 1" | Definition of broadcasting |

## What the experiments changed

- The brief left open which way the grid search on the buggy loss would go. It lands on slope 0, and at slope 0 the two losses are equal. Exercise 8 proves the exact identity and the minimiser (the flat line at the mean of the targets).
- Exercise 7 (pairwise distances by expansion) produced NaN on the diagonal even on random data, not only with duplicates: tiny negative squared distances. The exercise asks for it.
- Time ratio in the chain (about 40) is far from the multiplication ratio (333.5). The solution states a hypothesis and says it was not tested.
- Smallest greedy counterexample found by search: (25, 17, 1, 23), 10 166 against 1 000.
