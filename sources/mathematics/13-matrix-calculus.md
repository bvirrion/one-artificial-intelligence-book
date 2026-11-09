# 13. Matrix Calculus --- brief and source ledger

## Brief

- **Kind.** lesson (16 pp)
- **Hook.** The gradient of a thousand-weight loss, 2X^T(Xw - y), in three lines of derivation. And the Jacobian of a million-wide layer would take eight terabytes, though nobody ever needs to store it.
- **Sections.** The Jacobian; Chain rule as matrix product; Shapes and conventions; The identities you will use; Gradients with respect to matrices; A two-layer linear model; Products without the Jacobian.
- **Defines.** Jacobian; vector-Jacobian product; Jacobian-vector product.
- **Uses (defined elsewhere).** backward and forward accumulation (ch. 12); matrix product and shapes (ch. 4); Frobenius norm (ch. 7); reverse mode as implemented (Book 3 ch. 4).
- **Listing arc.** s01 num_jac(f, x) with shape (m, n), on a small nonlinear f; s02 f(x) = Ax has Jacobian A; s03 chain rule: the Jacobians multiply; checked. Reversing the order raises when shapes differ and is silently wrong when they match; s04 the gradient is the transpose of a one-row Jacobian: state the book's convention once and keep it; s05 the gradient of a.x is a, checked; s06 x^T A x: (A + A^T)x. The popular 2Ax passes on a symmetric A and fails on a general one; print both; s07 ||Ax - b||^2 by the chain rule through e = Ax - b: this is ch. 12's 2e x_i with vectors, which that chapter promises; s08 a matrix input: ||XW - Y||_F^2 has gradient 2X^T(XW - Y), of W's shape; num_grad on the flattened array; a wrong transpose raises on non-square data; s09 two matrices in a row, y = ABx: each gradient by hand, checked; s10 elementwise functions: the Jacobian is diagonal, so store a vector and multiply; s11 v^T J without forming J: multiply left to right through a chain; J v right to left; s12 operations and memory for a chain of 100 layers of width 1000: full Jacobian against vector-Jacobian, counted exactly. Recall ch. 4's chain and ch. 12's sweep; s13 the arithmetic of a 1e6 by 1e6 Jacobian: 8 TB printed, nothing allocated; s14 the identities as one tested cheat-sheet file, every line against num_grad at two random points; Laptop: all under 1 s except s12, a few seconds if the chain is run instead of counted
- **Staged failures.** wrong: Jacobians multiplied in the wrong order on square matrices; crashes: the same on rectangular ones; wrong: 2Ax for a non-symmetric A; crashes: a wrong transpose in a matrix gradient
- **Figures.** schematic: shapes along a chain, from both ends; chart: operations of full Jacobian against vector-Jacobian, by depth, log axis
- **Data.** Synthetic.
- **Weekend problem.** The two-layer gradient. Named result: the update of A and B in y = ABx, one exact step by hand on 2 by 2 data, and the fall in loss it produces, compared with the predicted first-order fall.
- **Facts to verify.** The Matrix Cookbook (Petersen and Pedersen) as a pointer, checked for the identities quoted

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | The Matrix Cookbook, version of 15 November 2012, by K. B. Petersen and M. S. Pedersen. Section 2.4 holds derivatives of matrices, vectors and scalar forms; (69) gives d(a.x)/dx = a, (97) gives the gradient of x.T A x + b.T x as (A + A.T) x + b, (100) gives the derivative of Tr(XA) as A.T. | K. B. Petersen and M. S. Pedersen, The Matrix Cookbook | https://www2.imm.dtu.dk/pubdb/edoc/imm3274.pdf | 2026-11-05 | Read via pdftotext: title page, equations (69), (97), (100) and section 2.4 headings | omsources; the identities match the cheat-sheet lines, which are tested by nudging |
| F2 | Two layouts exist for matrix derivatives, differing by a transpose, and authors use either. | Wikipedia, Matrix calculus | https://en.wikipedia.org/wiki/Matrix_calculus | 2026-11-05 | "The page says no standard appears to be emerging yet, and results are transposed when switching layouts" | Shapes and conventions |

## Not from a source

All numbers are printed by the chapter's steps or scripts; the identities are derived in the text and tested by nudging. The operation counts are counted by formula, and a chain of depth 10 and width 300 is run and timed.

## What the experiments changed

- The brief expected the wrong order on rectangular Jacobians to crash. A map from 2 to 3 followed by one from 3 to 2 does not crash: the wrong product runs and is 3 by 3. The box shows this first, then a third map that does crash.
- The timed chain gives a ratio well under the count of 270, so the text separates counted growth from seconds. No multiplications-per-second figure is printed.
- The problem's flat start at zero was added when the run showed a tiny start escaping by step 100 and an exact zero staying at L = 4.
