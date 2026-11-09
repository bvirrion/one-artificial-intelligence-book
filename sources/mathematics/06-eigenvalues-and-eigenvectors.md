# 6. Eigenvalues and Eigenvectors --- brief and source ledger

## Brief

- **Kind.** lesson (16 pp)
- **Hook.** Multiply a hundred random vectors by the same matrix fifty times each. They all end up pointing the same way. That direction belongs to the matrix.
- **Sections.** Repeated multiplication; The eigenvalue equation; Why it converges, and how fast; np.linalg.eig and its traps; When power iteration fails; Symmetric matrices; Definite matrices.
- **Defines.** eigenvector; eigenvalue; power iteration; Rayleigh quotient; spectral theorem; positive definite matrix; positive semidefinite matrix.
- **Listing arc.** s01 v = A @ v for A = [[2, 1], [1, 3]]: the direction settles, the norm grows; s02 without normalising, the norm reaches inf, then nan; s03 normalise; 100 random starts reach one direction up to sign; s04 A v = lambda v; the Rayleigh quotient gives 3.618, which is (5 + sqrt 5)/2 by hand; s05 the reason: write the start as a mix of eigenvectors; the error shrinks like the ratio |lambda2/lambda1|. Measure the slope on a chart, on this matrix and on a second one; s06 np.linalg.eig returns columns: reading a row as an eigenvector gives no error and a wrong vector; s07 eigh for symmetric matrices sorts ascending: V[:, 0] is the smallest, not the largest; s08 start orthogonal to the top eigenvector: on a diagonal matrix it stays for ever; on this A rounding rescues it between steps 20 and 40 (trial: Rayleigh 1.382 until about step 30, 3.618 by step 60). Report both, since a failure that rounding repairs is the interesting result; s09 two eigenvalues of equal size: [[0, 1], [1, 0]] oscillates and a tolerance loop never exits (budgeted); s10 a rotation has no real eigenvector: eig returns complex numbers; s11 the spectral theorem on a symmetric matrix: V^T V is I, A = V L V^T rebuilt; s12 A^k through the eigenvalues against repeated multiplication; s13 deflation: subtract lambda v v^T and iterate for the second eigenvector; s14 x^T A x and its sign; X^T X has no negative eigenvalue; quadratic form contours, used by ch. 14, 18 and 25; Laptop: instant
- **Staged failures.** nolearn: no normalisation ends in inf and nan; wrong: reading rows of V as eigenvectors; wrong: taking eigh's first column as the largest; hangs: equal-magnitude eigenvalues never settle (budgeted); wrong: orthogonal start, then rescued by rounding
- **Figures.** chart: 2-D directions over iterations; chart: log error against iteration for two matrices, with the predicted slope; chart: contours of definite, semidefinite and indefinite quadratic forms
- **Data.** Synthetic.
- **Weekend problem.** The convergence budget. Named result: iterations for six digits, ln(1e6)/ln(lambda1/lambda2), predicted and measured on three matrices, including one where the prediction is pessimistic because the start lacks a component.
- **Facts to verify.** NumPy docs for eig and eigh (ordering, column convention)

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | eigh: eigenvalues in ascending order; eigenvectors in columns | NumPy reference, numpy.linalg.eigh | https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html | 2026-11-05 | "in ascending order"; "The column eigenvectors[:, i] is the normalized eigenvector" | Failures on rows and on order |
| F2 | eig: eigenvalues not necessarily ordered; columns; complex type may result | NumPy reference, numpy.linalg.eig | https://numpy.org/doc/stable/reference/generated/numpy.linalg.eig.html | 2026-11-05 | "not necessarily ordered"; "The resulting array will be of complex type, unless the imaginary part is zero" | Failures on rows and on order; rotation |

## What the experiments changed

- s02: the brief expected inf then nan. The first thing to go is the norm: at step 277 the vector is finite (1e154), `np.linalg.norm` overflows when it squares, and the direction is exactly (0, 0). The vector overflows only at step 553. The failure's title and last interview question follow.
- s08: both cases reported. Top component grows from 1e-16 to about 3e-2 at step 35, and Rayleigh 3.484 at step 40.
- s14 changed to unit vectors: raw random vectors gave a smallest value near 0 for all but the indefinite form, which said nothing. On unit vectors the range equals the eigenvalue range.
- Problem: "pessimistic" case 9 against 61.9; and an added optimistic case, a tiny top component, which takes 124 and matches a formula with e_0 kept (123.8).
