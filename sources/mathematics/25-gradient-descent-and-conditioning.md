# 25. Gradient Descent and Conditioning --- brief and source ledger

## Brief

- **Kind.** lesson (16 pp)
- **Hook.** Two bowls with the same minimum. In one, gradient descent needs 56 steps. In the other, stretched ten times more, 674. You can watch it zig-zag across the valley, and watch each step turn at a right angle.
- **Sections.** The update; One curvature, three regimes; A stretched bowl; The rate; Least squares is a bowl; Scale, and what scaling cannot fix; When to stop; Beyond the bowl.
- **Defines.** gradient descent; learning rate; line search; preconditioning.
- **Uses (defined elsewhere).** gradient (ch. 11); Hessian, curvature, the 2/curvature rule (ch. 14); condition number (ch. 7); feature scaling (Book 2 ch. 7: described in plain words, with a pointer); momentum (Book 3 ch. 11, a pointer); learning-rate schedules (Book 3 ch. 12, a pointer).
- **Listing arc.** s01 the update: move each weight against its slope by a factor. Same wording as ch. 12's clause: the factor is the learning rate; s02 x squared: regimes, recalled from ch. 14 and now named; s03 a bowl with curvatures 1 and 10: the path printed and drawn; s04 step above 2/largest curvature: inf, then nan; s05 consecutive steps at the best fixed rate, and with exact line search at a right angle: proof, then print the angle; s06 the rate: (k - 1)/(k + 1) at the best fixed step; steps to 1e-8 are 56 at k = 10 and 674 at k = 100 (trial, worst-case start), 106 and 1341 with step 1/L. Try a second start, since a lucky one converges far sooner. Do not call it a rule until both are printed; s07 proposition and proof by diagonalising; s08 least squares: the Hessian is 2X^T X/n, so k comes from the data; s09 metres and grams: k about 1e6; the loss falls, then seems to stop; s10 rescale the columns; k falls; the same fit in a hundredth of the steps. Preconditioning named; s11 correlated features: column scaling does not help; rotating (whitening) does, recall ch. 18; s12 stopping: on a small change in loss, the run halts far from the truth; print the distance to the known answer; s13 Rosenbrock: a curved valley; fixed step against backtracking line search; s14 one sentence on momentum, and its fix for the zig-zag, with a pointer to Book 3 ch. 11. No code; Laptop: instant; the longest loops take a few thousand steps on small arrays
- **Staged failures.** nolearn: learning rate too high; nolearn: unscaled columns crawl; wrong: a stopping rule fires far from the minimum; wrong: claiming a rate from one lucky start
- **Figures.** chart: paths on contours for k = 1, 10, 100; chart: loss against step for three k, log axis, with the predicted slopes; chart: loss against step before and after rescaling; chart: Rosenbrock paths
- **Data.** Synthetic.
- **Weekend problem.** The budget of a bowl. Named result: steps about (k/2) ln(1/eps), derived from the rate and measured for three condition numbers, then translated to a dataset with stated feature scales, by hand.
- **Facts to verify.** Cauchy 1847 (Comptes rendus) and Lemarechal's 2012 note for the history; No other external fact

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Cauchy proposed the gradient method in a Compte Rendu note of 18 October 1847, "Méthode générale pour la résolution des systèmes d'équations simultanées", motivated by astronomical calculations (the orbit of a heavenly body, six unknowns); he gave two choices of step, a theta small enough that the function decreases, or the theta where the derivative along the line vanishes; convergence is "sloppily mentioned" | C. Lemaréchal, "Cauchy and the Gradient Method", Documenta Mathematica, Extra Volume: Optimization Stories (ISMP 2012), 251-254 | https://www.maths.tcd.ie/EMIS/journals/DMJDMV/vol-ismp/40_lemarechal-claude.pdf | 2026-11-05 | "of October 18, 1847"; "Cauchy is motivated by astronomic calculations ... To compute the orbit of a heavenly body, he wants to solve not the differential equations, but the [algebraic] equations representing the motion of this body, taking as unknowns the elements of the orbit themselves. Then there are six such unknowns."; "the value Θ of u ... will become smaller than u if θ is small enough. If, now, θ increases ... the value Θ of u will decrease until it vanishes, or at least until it coincides with a minimal value, ... Θ′θ = 0"; "Convergence is just sloppily mentioned"; bibliography: "Méthode générale pour la résolution des systèmes d'équations simultanées. C. R. Acad. Sci. Paris, 25:536–538, 1847." | The update (history paragraph), omsources |

## EXCLUDED

- Cauchy's Compte Rendu itself was not read: every statement about it comes through Lemaréchal. Its volume and pages (25, 536-538, from Lemaréchal's bibliography) are kept here and not printed.
- Who first proved a convergence rate for steepest descent (Kantorovich and others): not checked, not printed.
- The name of the result that the optimal diagonal scaling of a 2x2 matrix equalises its diagonal (Forsythe-Straus): not checked; the interview solution proves the 2x2 case directly instead.

## Not from a source

- The proposition (rate (k-1)/(k+1) at 2/(mu+L)), the right-angle property of exact line search, the bound |w - w*| <= |g|/mu, the step budget and the 2x2 diagonal-scaling argument are proved in the text or the solutions.
- "Adam rescales each weight separately, a diagonal preconditioner" is a one-line description of a method Book 3 owns, not a claim needing a source here.
- Rosenbrock's function, the bowls and the people data (heights, masses) are generated in the scripts with fixed seeds. No dataset is downloaded.

## What the experiments changed

- The brief's trial counts (56 and 674 at the best rate; 106 and 1341 at 1/L) were leads only and were not used. The chapter's own runs, to 1e-8 of the starting f: 46 and 461 at 2/(k+1), and 77 and 687 at 1/k from (1, 1); the worst start (1, 0) gives 88 and 917.
- The lucky start is lucky at rate 1/k, not at the best rate: at 1/k the steep direction vanishes in one step, so a start with little of the flat direction finishes in 230 steps instead of 687. At the best rate the start (0.01, 1) takes the same 46 and 461 steps.
- The metres-and-grams data gave k = 2.6e12, not the brief's 1e6: the uncentred mass column next to the intercept makes it far worse. After one step at rate 1/L the loss is flat at 104.7 for 20 000 steps.
- A rate of 0.1 on the k = 10 bowl kills y in one step and hides the zig-zag; the chapter uses 0.15. The start (10, 1) made the fixed rate turn at a right angle too, so the angle step starts from (10, 3).
- The first backtracking line search, restarted from rate 1 each step, needed 77 245 evaluations of f on Rosenbrock; warm-started from twice the last rate it needs 18 264, and still about as many steps as the best fixed rate.
- The stopping failure needed noise 1.0 for the gap between the stop and the minimum (0.105) to show.
- The brief's "x squared, three regimes" step and its "momentum, no code" step were folded into prose: chapter 14 owns the regimes.
