# 2. Linear Algebra --- brief and source ledger

## Brief

- **Kind.** questions: 30, 12 pp
- **Hook.** Linear algebra as interviews test it: shapes and products, rank and null spaces, eigenvalues of the matrices models are made of, the SVD and low rank, and conditioning in floating point.
- **Sections.** Shapes and matrix products: parameter counts, costs, broadcasting faults (6); Rank, null spaces and solving systems; least squares as a projection (6); Eigenvalues and eigenvectors: symmetric matrices, power iteration, covariance (6); The SVD and low rank: best rank-k error, LoRA-style counts, PCA through the SVD (6); Conditioning and numerics: condition numbers, normal equations, float32 (6).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B1.1; B1.3; B1.4; B1.5; B1.6; B1.7; B1.8; B1.9; B1.28.
- **Listing arc.** stars 9/12/7/2; tags research, MLE, DS, inference; any; keep clear of the interviewq boxes of B1.2-9 and B1.28
- **Figures.** one geometry figure for a projection or the SVD's ellipse, if an answer needs it
- **Data.** numpy checks of every count, rank and error; float32 against float64 for the conditioning items
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

Every number is derived in the answer and recomputed in `code/interviews-1/02-linear-algebra/tests/test_solutions.py`; the float32 summation errors come from a seeded run (seed 0), the `np.sum` one marked `reference`.
