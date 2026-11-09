# 10. Derivatives You Can Check --- brief and source ledger

## Brief

- **Kind.** lesson (15 pp)
- **Hook.** To measure a slope, nudge the input by a little. A nudge of 1e-5 gets ten digits right; a nudge of 1e-13 gets three; a nudge of 1e-20 says the slope is zero.
- **Sections.** Slope as a nudge; Two ways to nudge; Why smaller is not better; The rules, each one checked; A check that can lie; Where there is no slope.
- **Defines.** derivative; differentiable; finite difference; forward difference; central difference; truncation error.
- **Uses (defined elsewhere).** machine epsilon, rounding error (ch. 1).
- **Listing arc.** s01 secant slopes of x squared at 3 for shrinking h; s02 forward_diff; the derivative as the limit; s03 central_diff: errors at h = 1e-1, 1e-2, 1e-3, by a factor of 100 per step. This is the method ch. 12 recalls: nudge up, nudge down, two evaluations; s04 error against h for both, on sin at 1: the V shape; s05 h = 1e-20: x + h == x, and the slope prints 0; s06 the reason: expand (x + h)^3 by hand for the truncation term, rounding about eps|f|/h; the best h near the cube root of eps for central. Try a second point: at x = 1e6 the best h changes, so the rule must carry the scale; s07 power, sum and product rules, each with check(f, df, x); s08 the chain rule in one variable; exp, log, sin. Ch. 12 runs this rule on a graph; s09 plant a wrong product rule: the check catches it; s10 a check that lies: df = 3x for x cubed passes at x = 1, and at x = 0 any odd slip passes. Check at non-special points, which is the seed of ch. 12's method; s11 |x| at 0: central says 0, forward says 1, and there is no derivative; s12 max(0, x), which every later book uses: what software returns at the kink, and why it rarely matters; s13 float32 with h = 1e-6: the nudge is absorbed or quantised, and the slope is garbage; s14 sympy as a second opinion on a long expression, and how large its answer gets; Laptop: instant
- **Staged failures.** wrong: h too small gives slope 0; wrong: a check at a special point passes a wrong rule; wrong: a central difference reports a slope at a kink; wrong: float32 with a float64 step size
- **Figures.** schematic: secants closing on a tangent; chart: V curve of error against h, forward and central, log-log, with predicted minima marked; chart: |x| and the two differences at 0
- **Data.** None.
- **Weekend problem.** Find the best h. Named result: the cube-root rule. Minimise E(h) = h^2|f'''|/6 + eps|f|/h, get h near 1e-5 at unit scale and an error of a few times 1e-11, and compare prediction with measurement on two functions, including one that defeats the rule of thumb because its third derivative is zero there.
- **Facts to verify.** None external. The chapter's sources item points to One Math Book for limits and differentiability

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

## Not from a source

No external facts. The cube-root rule, truncation terms and kink shares are derived in the chapter and measured by its steps. The chapter's sources item points to One Math Book for limits.

## What the experiments changed

- At x = 1 in float32, h = 1e-6 was accidentally close (error 4e-3): one point hides the failure, so s13 sweeps 1 000 points (median 0.02, worst 0.066).
- sin at pi/2, the first idea for a function that defeats the rule, was useless: every odd derivative there is 0 and the difference is exactly symmetric. Replaced by x^5 - 10 x^3 at 1, whose third derivative is 0 and fifth is not, plus x^2.
- exp at 10: the predicted error was not 5 times too high as at 1, since the formula leaves out the rounding of x + h. The problem asks about it.
- In ten million normal draws, no exact zero; within 1e-5, 73; after rounding to whole numbers, 38 per cent.
- At h = 1e-16 and x = 1, x + h == x but x - h != x, since floats are denser below 1. Printed.
