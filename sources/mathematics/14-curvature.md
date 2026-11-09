# 14. Curvature --- brief and source ledger

## Brief

- **Kind.** lesson (15 pp)
- **Hook.** Two parabolas, the same slope at the same point, and the same step. One lands near the bottom; the other leaves for infinity. The difference is a single number.
- **Sections.** The second derivative; Taylor expansions; The Hessian; Curvature in every direction; Minima, maxima and saddles; Why curvature sets the step; Newton's step; Curvature without the matrix.
- **Defines.** curvature; second derivative; Taylor expansion; Hessian; local minimum; saddle point; Newton's method; Hessian-vector product.
- **Uses (defined elsewhere).** eigenvalues, positive definite (ch. 6); gradient (ch. 11); gradient descent in one clause (owner ch. 25).
- **Listing arc.** s01 second derivative by finite differences: h = 1e-4 is fine and h = 1e-8 is noise; rounding now scales with 1/h^2; s02 Taylor orders 1, 2, 3 for exp and sin; error against distance, slope = order + 1 on a log-log chart; s03 num_hess from differences of gradients; symmetric; s04 the 2-D quadratic model against the true function; s05 eigenvalues of H are curvatures along its eigenvectors (recall ch. 6); s06 classify: min, max, saddle by eigenvalue signs. x^4 has zero curvature at its minimum, so the test says nothing; s07 stepping downhill from a point near a saddle: gradient near 0, loss far from any minimum, and it looks converged; s08 x <- x - eta c x multiplies by (1 - eta c): the regimes below 1/c, at 1/c, up to 2/c and beyond (nolearn past 2/c); s09 two curvatures in one bowl: the step is limited by the largest, and the small direction crawls. Ch. 25 takes over; s10 Newton's step: -H^-1 g solves a quadratic in one move; s11 Newton on a non-convex function runs to a maximum or saddle when started there; s12 the Hessian-vector product from two gradients, without H; checked; cost counted; s13 the top curvature of a 1000-dimensional least squares by power iteration on those products, against eigh; it sets the safe step; Laptop: instant; s13 about 1 s
- **Staged failures.** wrong: too-small h for a second derivative; wrong: a saddle that looks converged; nolearn: a step beyond 2/curvature; wrong: Newton climbs to a maximum
- **Figures.** chart: Taylor approximations, error slopes; chart: contours of minimum, maximum and saddle with Hessian eigenvectors; chart: x_t against t in the regimes of s08
- **Data.** Synthetic.
- **Weekend problem.** How big a step? Named result: the 2/curvature rule, derived in one dimension, extended to the largest eigenvalue, and tested on a 3-D quadratic where the threshold is found by bisection and agrees to several digits.
- **Facts to verify.** None external

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

## Not from a source

No external facts. Every number is printed by the chapter's steps or scripts.

## What the experiments changed

- The brief's s13 was about 1 s with 60 iterations of power iteration, but that stopped 0.4% short of eigvalsh because the top eigenvalues are close. 200 products reach 3e-4; the text says the convergence is slow.
- x^4 from a start x0: the largest stable factor is exactly 3 times what 2/curvature at the start predicts, since the step multiplies by 1 - 4 eta x^2, not 1 - 12 eta x^2. Part IV added.
- Starts on an eigenvector: on a computed H the limit reads near 0.1 because rounding seeds the unstable direction; on an exact diagonal H it reads 2. Part III added.
- The exact step takes 4 moves from (1, 1) and the same 346 as the fixed factor from (1, 0.01). The exercise shows both starts.
