# 11. Gradients --- brief and source ledger

## Brief

- **Kind.** lesson (15 pp)
- **Hook.** Standing on a hillside with two numbers in hand, you know the slope in every direction. A thousand random directions never beat the one those two numbers point to.
- **Sections.** One input at a time; A gradient in code; Small changes add; The slope in any direction; The direction of fastest change; Level sets; When the rule fails; A loss and its gradient.
- **Defines.** partial derivative; gradient; linear approximation; directional derivative; level set.
- **Uses (defined elsewhere).** central difference (ch. 10); Cauchy--Schwarz inequality (ch. 2).
- **Listing arc.** s01 f(x, y) with one input held still, slopes by central differences; s02 num_grad(f, x) for any number of inputs, with x.copy() per coordinate; s03 write x_plus = x and the input itself is changed: every later slope is wrong with no error; s04 integer input: x_plus[0] = x[0] + 1e-6 truncates to the same integer, so the slope is 0 (trial: [1 2], difference [0 0]). Ch. 1's dtypes return; s05 partial derivatives by hand with the partial sign, for x^2 y + sin y, checked; s06 small changes add: f(x + dx, y + dy) - f is about f_x dx + f_y dy. The error shrinks by 4 when both steps halve. This is the rule ch. 12's forward sweep quotes: effects add, each scaled by its local slope. Try two points; s07 the slope along a unit vector is g.u: a sweep of angles against finite differences; s08 fastest change: proof by Cauchy--Schwarz, then 1000 random directions, none of which beats g; s09 contours; g is perpendicular to the level set, checked numerically; s10 a step along +g goes up and -g goes down, with a table. Forgetting the minus raises the value every step. No learning-rate vocabulary yet; s11 units: rewrite one input in other units and the steepest direction moves. Fastest depends on how you measure, which ch. 25 uses; s12 f = xy/(x^2 + y^2) with f(0, 0) = 0: both partials exist and are 0, yet along the diagonal the function jumps, so the rule of s06 fails. Name the hypothesis; s13 the line's loss on many points: the gradient by formula against num_grad, and the bill: 2n evaluations, which opens ch. 12; Laptop: instant
- **Staged failures.** wrong: aliasing x_plus = x; wrong: integer input truncates the nudge; wrong: stepping along +g; wrong: partials exist but the additive rule fails
- **Figures.** chart: surface as contours, with gradient arrows; chart: directional slope against angle, a cosine, peak at g; chart: approximation error against step, log-log, slope 2
- **Data.** None.
- **Weekend problem.** Hiking with a bad map. Named result: the random-direction penalty: a random direction in d dimensions captures a fraction about sqrt(2/(pi d)) of the gradient's gain, measured to d = 1e4, and read at d = 1e6 as a thousandfold slowdown.
- **Facts to verify.** None external

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

## Not from a source

No external facts. Everything is derived in the chapter or printed by its steps.

## What the experiments changed

- s03: with both `up = x` and `down = x`, the gradient is exactly 0, not merely wrong. Exercise 5 adds the half-gradient variant.
- s04: the brief expected a slope of 0 from a truncated nudge. The real result is larger and worse: the nudge up truncates back to 1, and the nudge down truncates to 0, so the slope prints 50 000 and 150 000 for 2 and 4.
- Hike: the random hiker's penalty is worse than the captured fraction at large d (241.7 against 39.6 at d = 1 000), since a fixed move length costs t^2. The prediction matches at d = 2 and 10. Q13's remedy was not run, and the solution says so.
- d = 1e6 is read from the formula, not measured.
