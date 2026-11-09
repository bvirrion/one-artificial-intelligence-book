# 5. Linear Systems and Least Squares --- brief and source ledger

## Brief

- **Kind.** lesson (16 pp)
- **Hook.** Fifty points, two unknowns and no exact answer. The best line turns out to be a right angle in fifty dimensions: the residual is exactly perpendicular to what the model can reach.
- **Sections.** Solving; Rank; When a solution barely exists; Projection; The normal equations; Fitting a line as a projection; Several features.
- **Defines.** linear system; linear independence; rank; column space; projection; residual; least squares; normal equations.
- **Uses (defined elsewhere).** linear regression as a model of data (Book 2 ch. 6); overfitting (Book 2 ch. 5: a pointer at the polynomial step); regularisation (Book 2 ch. 8: a pointer only).
- **Listing arc.** s01 a 2 by 2 story solved by elimination in code; s02 np.linalg.solve and the check that A x - b is small; s03 solve against inv: residuals side by side on an ill-conditioned matrix; state only what the run shows; s04 a singular system: LinAlgError; s05 rank: matrix_rank on independent and duplicated columns; column space as what the matrix can reach; s06 nudge a duplicated entry by 1e-12: solve returns huge coefficients with no error and a small residual; s07 fifty equations: solve refuses a non-square matrix; s08 projecting y on one direction (recall the dot product): the residual is orthogonal; s09 onto two directions: derive the normal equations from orthogonality; s10 the line: X = [1, x], normal equations against np.linalg.lstsq; X^T r prints about 1e-13; s11 forget the intercept column: a line forced through the origin; the residual's mean is not zero; s12 duplicate a feature: the normal equations raise or give garbage (print what happens), while lstsq returns the smallest solution; s13 the projection matrix: P P = P and P symmetric, checked; its trace is the rank; s14 a polynomial is least squares too, using np.vander, with a pointer to Book 2 ch. 5 for why high degree misleads; Laptop: instant. Real data is optional: the annual Mauna Loa mean makes the residual's curve visible, and shares its table with ch. 15
- **Staged failures.** crashes: singular system; wrong: a nearly singular system solved without complaint; crashes: non-square solve; wrong: a missing intercept; wrong: a duplicated feature in the normal equations
- **Figures.** schematic: y, its projection on a plane, the residual at a right angle; chart: points, the fit, the vertical residuals; chart: fit with and without intercept
- **Data.** Synthetic, seeded; optionally data/mathematics/ Mauna Loa annual means (see ch. 15).
- **Weekend problem.** The trace rule. A hand fit of a line through four points: normal equations, residuals, leverage. Named result: the leverages sum to the number of parameters, whichever points you pick; checked on a second dataset.
- **Facts to verify.** NumPy docs for solve and lstsq; optional history of Legendre 1805 and Gauss 1809, only if verified

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | solve needs a square full-rank matrix; raises LinAlgError if singular or not square | NumPy reference, numpy.linalg.solve | https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html | 2026-11-05 | "must be square and of full-rank"; Raises: "If a is singular or not square" | Failures on singular and tall systems |
| F2 | Among several minimisers, lstsq returns the one of smallest 2-norm; rank uses a singular-value cut-off | NumPy reference, numpy.linalg.lstsq | https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html | 2026-11-05 | "the one with the smallest 2-norm is returned" | Duplicated feature |

## Not from a source

Legendre 1805 and Gauss 1809 (optional in the brief): not used, so not verified. Mauna Loa (optional): not used here; it belongs to ch. 15.

## What the experiments changed

- s03: `solve` residual 4e-16 and x error 0.70; `inv` residual 0.054 and x error 21. Sharper than the brief's "residuals side by side": a tiny residual with a wrong x, so the chapter says that plainly.
- s12: an exact duplicate raises "Singular matrix" under the normal equations, but with `x / 3` rounding lets them through with coefficients 1.0165 and -0.7925, and the residual unchanged. Both are printed: the failure is "which you get depends on how rounding fell".
- Weekend problem: added the left-out identity r_i / (1 - h_i), checked on all four points.
- Exercise 8 is a first look at what ch. 28 owns.
