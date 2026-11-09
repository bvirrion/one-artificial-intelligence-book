# 27. Convexity and Constraints --- brief and source ledger

## Brief

- **Kind.** lesson (16 pp)
- **Hook.** Run gradient descent from five starts on a bumpy curve and get five answers; on a bowl, one. The best point on a budget line is where the gradient points straight at the line. Two ideas that together make an optimisation problem small enough to be sure of.
- **Sections.** One answer or five; Convex functions and sets; Local is global; One equality constraint; The multiplier as a price; Inequalities; Projected descent; Maximum entropy; Duality.
- **Defines.** convex set; convex function; global minimum; Lagrange multiplier; Lagrangian; KKT conditions; projected gradient descent; dual problem; weak duality; strong duality; duality gap.
- **Uses (defined elsewhere).** Hessian, positive semidefinite (ch. 6, 14); entropy (ch. 23); Jensen's inequality (ch. 24); gradient descent (ch. 25); support vector machines (Book 2 ch. 11, a pointer to where duality is used); maximum-entropy RL (Book 4 ch. 22, a pointer).
- **Listing arc.** s01 five starts on a non-convex curve, five answers; one answer on a bowl; s02 convex by the chord test: a sampler searches for a violating pair and prints it, or prints none; s03 convex sets; sums stay convex; the Hessian test; least squares is convex; a product of two weights is not; s04 local is global: proof; s05 minimise on a line by substitution; s06 the same by Lagrange: gradients parallel at the answer, a linear system to solve; scipy.optimize.minimize agrees; s07 the multiplier as a price: move the budget and watch the optimum move by that much. A sign convention slip reverses it; s08 a stationary point of the Lagrangian may be the maximum: a linear objective on a circle; s09 inequalities: active or not; the KKT conditions on a small problem; a wrong multiplier sign finds the worst point; s10 a probability vector: a gradient step gives negatives; projection onto the simplex keeps it valid; s11 maximum entropy with a fixed mean: the Lagrangian gives an exponential form, numerically checked; s12 the dual function on a small quadratic; concave; below the primal everywhere (weak duality); s13 equality at the top (strong duality); solve by ascent on the dual; s14 a non-convex problem with a duality gap above 0; Laptop: instant
- **Staged failures.** wrong: a stationary point that is the maximum; wrong: a wrong multiplier sign; wrong: an unprojected step leaves the constraint set; wrong: strong duality assumed on a non-convex problem
- **Figures.** chart: curve and bowl with five runs; chart: contours and constraint line, tangent at the optimum; chart: dual function against multiplier, primal value marked; chart: maximum-entropy distribution for three means
- **Data.** Synthetic.
- **Weekend problem.** Water-filling. Split a budget across channels of differing noise to maximise total rate. Named result: the water level, derived with KKT, computed for four channels by hand, and checked with scipy; one channel gets nothing.
- **Facts to verify.** Boyd and Vandenberghe, Convex Optimization, online edition, as a reference; Karush 1939 and Kuhn and Tucker 1951 for the name, read from a reputable history if the theses aren't reachable; scipy.optimize.minimize docs

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Any locally optimal point of a convex problem is globally optimal (§4.2.2); Slater's theorem: strong duality holds for a convex problem with a strictly feasible point (§5.2.3); for a convex problem with differentiable functions satisfying Slater's condition the KKT conditions are necessary and sufficient (§5.5.3); the KKT conditions are named after Karush (unpublished 1939 master's thesis), Kuhn and Tucker (1951); water-filling is Example 5.2 | S. Boyd, L. Vandenberghe, Convex Optimization, Cambridge University Press 2004, online PDF by the authors | https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf | 2026-11-05 | §4.2.2: "A fundamental property of convex optimization problems is that any locally optimal point is also (globally) optimal."; §5.2.3: "Slater's theorem states that strong duality holds, if Slater's condition holds (and the problem is convex)."; §5.5.3: "If a convex optimization problem with differentiable objective and constraint functions satisfies Slater's condition, then the KKT conditions provide necessary and sufficient conditions for optimality"; chapter 5 notes: "The KKT conditions are named after Karush (whose unpublished 1939 Master's thesis is summarized in Kuhn [Kuh76]), Kuhn, and Tucker [KT51]."; Example 5.2 "Water-filling", x_i = max{0, 1/nu - alpha_i} | Local is global, KKT paragraph, duality, weekend problem, omsources |
| F2 | Kuhn and Tucker, "Nonlinear programming", Proceedings of the Second Berkeley Symposium on Mathematical Statistics and Probability, University of California Press 1951, pp. 481-492 | Boyd and Vandenberghe's bibliography entry [KT51]; the paper itself was not read | https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf | 2026-11-05 | "[KT51] H. W. Kuhn and A. W. Tucker. Nonlinear programming. In J. Neyman, editor, Proceedings of the Second Berkeley Symposium on Mathematical Statistics and Probability, pages 481–492. University of California Press, 1951." | omsources |
| F3 | scipy.optimize.minimize accepts bounds and equality constraints ({"type": "eq", "fun": ...}) and then uses SLSQP; scipy.optimize.fsolve finds roots of a system | Docstrings of the installed SciPy 1.15.3 (`scipy.optimize.minimize.__doc__`, `scipy.optimize.fsolve.__doc__`) | https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html | 2026-11-05 | minimize: "method : str or callable, optional ... If not given, chosen to be one of BFGS, L-BFGS-B, SLSQP, depending on whether or not the problem has constraints or bounds."; constraints: "Constraints definition. Only for COBYLA, COBYQA, SLSQP and trust-constr." with "type : str Constraint type: 'eq' for equality, 'ineq' for inequality." | Listings 27.4, 27.6, 27.9, 27.10 |

## EXCLUDED

- Karush's thesis and Kuhn's 1976 historical account were not read: the names and dates come through Boyd and Vandenberghe's notes, and the text says no more than they do.
- Fritz John's conditions, Farkas' lemma, the S-lemma for single quadratic constraints: not used.
- "Shadow price" as the economists' term is common usage, not sourced; the text attributes no inventor.
- Who first proposed the sort-based projection onto the simplex: not checked; the chapter derives it from the KKT conditions and cites no one.
- The Boltzmann distribution is named as an example of the exponential form only; no physics claim beyond the form.

## Not from a source

- The chord and Hessian tests, the proposition that local minima are global (with its proof), the envelope argument df*/dc = lambda, weak duality and the concavity of the dual, the maximum-entropy derivation, the simplex projection, the duality gap of the tilted double well and every number are derived or computed here.
- All data are invented: the curves, the triangle, the mixture (seed 9), the die, the 20 points of the support-vector exercise (seed 7).

## What the experiments changed

- The brief's s14 (a duality gap) had no example; the tilted double well of chapter 26, with x >= 0.5, gives a clean one: at mu = 0.3 the Lagrangian is (x^2 - 1)^2 + 0.15, whose two minima tie, so the dual's peak 0.15 sits at a kink, below the primal 0.2941.
- The wrong-sign failure first used a two-constraint problem whose feasible set was unbounded, with no worst point; a third constraint (y >= 0) closes the triangle, and the wrong-sign search then accepts its two highest points.
- The unprojected mixture fit reports a better loss (1.06e-4 against 3.07e-4): the failure is framed around that, the signature of a violated constraint.
- The support-vector exercise dropped the offset b: with it, the dual has an equality constraint that plain projected ascent doesn't handle exactly, and my first alternating projection gave a dual 4% below the primal. Through the origin the dual has only mu >= 0, and primal and dual agree to six digits.
- The brief's sections "Convex functions and sets" and the separate "sums stay convex" step were merged into one Hessian listing plus three composition rules in prose.
