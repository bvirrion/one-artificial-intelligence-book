# 7. The Singular Value Decomposition --- brief and source ledger

## Brief

- **Kind.** lesson (16 pp)
- **Hook.** Any matrix, even a rectangular table of counts, is a rotation, a stretch along the axes, and another rotation. On a circle you can see all three.
- **Sections.** A circle becomes an ellipse; Rotate, scale, rotate; Rectangular matrices; Rank in floating point; Low-rank approximation; Conditioning; The pseudo-inverse.
- **Defines.** singular value; singular vector; singular value decomposition; numerical rank; Frobenius norm; low-rank approximation; Eckart--Young theorem; condition number; pseudo-inverse.
- **Uses (defined elsewhere).** PCA (Book 2 ch. 20, a pointer only); word vectors from a count table (Book 5 ch. 2, a pointer only).
- **Listing arc.** s01 a unit circle under A; the longest and shortest stretch by sweeping angles; s02 np.linalg.svd; the singular values match the sweep; s03 apply V^T, then S, then U as three separate pictures; the product rebuilds A; s04 numpy returns Vh, already transposed: writing U S Vh.T gives a large error with no warning; s05 a 6 by 3 table from ch. 2's counts: the shapes, full_matrices=False; s06 full_matrices=True on a tall 5000 by 20 matrix: U takes 200 MB against 800 kB; bytes printed, one laptop time. Stay under the memory cap and do not stage a real out-of-memory; s07 rank as nonzero singular values; a duplicated column gives about 1e-16; the tolerance; s08 singular values from eig(A^T A): squaring loses the small ones, printed for a matrix of condition 1e10; s09 the sum of sigma_i u_i v_i^T; the rank-k error against k on the table; s10 Eckart--Young: a thousand random rank-k competitors never beat the truncation, and the error equals the tail of the singular values. State the theorem, prove the rank-one case or mark it admitted with a pointer to One Math Book; s11 conditioning: perturb b in A x = b and measure the amplification against the condition number; Hilbert matrices n = 2 to 12; s12 the pseudo-inverse from the SVD, against np.linalg.pinv; recall ch. 5's duplicated feature; s13 the cut-off: keeping tiny singular values amplifies noise. Sweep rcond; ch. 28 meets this for real; s14 signs are not unique: numpy against scipy, or A and a row permutation; flip and compare only the products; Laptop: instant apart from s06, about 1 s
- **Staged failures.** wrong: Vh transposed twice; crashes or heavy: full_matrices on a tall matrix, shown by byte count; wrong: squaring destroys small singular values; wrong: cut-off too small amplifies noise
- **Figures.** chart: circle, three stages, ellipse with axes; chart: singular values of the table, log axis; chart: measured amplification against condition number, log-log
- **Data.** Synthetic and ch. 2's count table.
- **Weekend problem.** How sick is this matrix? Hilbert matrices. Named result: digits lost is about log10 of the condition number, measured to n = 12, and the point where the rule stops being informative.
- **Facts to verify.** Eckart and Young 1936, Psychometrika 1(3): read the statement; NumPy docs for svd (Vh, full_matrices) and pinv (rcond)

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | svd: rows of vh are the right singular vectors; S sorted descending; full_matrices shapes | NumPy reference, numpy.linalg.svd | https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html | 2026-11-05 | "The rows of vh are the eigenvectors of A^H A"; "sorted in descending order"; shapes (..., M, M) and (..., N, N) | Definition, Vh failure, full_matrices failure |
| F2 | pinv: rcond is a relative cut-off on singular values, default 1e-15 | NumPy reference, numpy.linalg.pinv | https://numpy.org/doc/stable/reference/generated/numpy.linalg.pinv.html | 2026-11-05 | "Singular values less than or equal to rcond * largest_singular_value are set to zero" | Cut-off failure |
| F3 | Eckart and Young 1936, Psychometrika 1(3), 211-218: lower-rank approximation as least squares, through a canonical form; a solution always exists and is usually unique | Crossref record with abstract | https://api.crossref.org/works/10.1007/BF02288367 | 2026-11-05 | Abstract read. The full text is a scan without a text layer and was not read, so the print attributes only the setup to the paper | Eckart--Young section |

## What the experiments changed

- s13: at 12 columns and noise 1e-6 the cut-off changed little. Raised to 18 columns and noise 1e-4: coefficient size 3e7 falling to 6 while the residual stays 5e-4; the error off the grid is lowest at rcond 1e-6.
- s05: the small table falls into two blocks that share no context, and one context with no counts, so the singular values are readable as two pieces and a zero.
- Exercise 8 is mixed: water clearly improves at rank 50, energy and star do not. The solution says so.
- Problem: float kappa stops growing past n = 13 (3.2e18, then 6.2e17) while the exact value reaches 5.06e22 at n = 16. Digits flatten at about -1. The rule's slack is 0.5 to 1.5 digits on the pessimistic side.
- Q16 of the problem is not run; the solution says so.
