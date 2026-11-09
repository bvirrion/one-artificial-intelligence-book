# 15. Project: Fit a Curve with Hand-Derived Gradients --- brief and source ledger

## Brief

- **Kind.** project (20 pp)
- **Hook.** Sixty-eight years of monthly carbon dioxide at Mauna Loa, fitted by a five-parameter curve whose gradient you derive by hand. Plant one wrong sign, and the loss still falls by a factor of 270, stops, and the model has quietly lost the seasons.
- **Sections.** The goal and the acceptance test; Stage 1: the data and the model; Stage 2: the gradient by hand; Stage 3: the check; Stage 4: descent, and why it first explodes; Stage 5: the fit; Stage 6: one wrong sign; Stage 7: every wrong sign; Stage 8: hold-out; What this does not prove.
- **Defines.** gradient check; mutant test.
- **Uses (defined elsewhere).** central difference (ch. 10); chain rule on graphs and the method Check a gradient (ch. 12); curvature and the safe step (ch. 14); gradient descent, learning rate (one clause, owner ch. 25); overfitting and a test split (Book 2 ch. 5, a sentence).
- **Listing arc.** Acceptance: (1) the hand gradient matches central differences at five random points; (2) the fit reaches the loss of scipy.optimize.least_squares to within 1 per cent; (3) a sign flip in any one of the five entries fails the check; (4) a hold-out of the last five years is predicted better than by the trend alone; s01 load the monthly table (trial: 823 months, 1958.20 to 2026.71, last value 426.07 ppm) and print it; s02 the model a + bT + cT^2 + A sin(2 pi t + phi), with T in decades from 1990; s03 the mean squared error as a function of five numbers; s04 the three easy partial derivatives by hand; s05 A and phi by the chain rule, on the page; s06 num_grad against the hand gradient at random points (keep t in years inside the sine); s07 descent on raw years and ppm: it explodes at once, the loss goes to inf (nolearn). Instrument the reason: the curvature in c is enormous, recalled from ch. 14; s08 rescale: T in decades, y in tens of ppm from 360. Trial: step size 0.02 is stable, loss 11.2 at step 0; s09 the fit (trial: 0.605 at step 10, 0.037 at 100, 0.0098 at 3000), and the residuals with the season gone; s10 the fitted seasonal amplitude in ppm, and its phase as a month of the year; s11 plant the sign on phi (trial: 0.605 at 10, 0.042 at 100, 0.041 at 300, then rising to 0.050 at 3000, the amplitude falling towards 0.05 while phi runs away from the best phase); s12 both curves on a log axis: from a dashboard the broken one is merely a bit worse; print the amplitude to show it isn't merely that; s13 the check names the entry at the first step, before any training; s14 the mutant test: flip each of the five signs in turn, assert that the check fails each time. Trial on loss: A explodes by step 300, c at once; one sign trains for a while and the others do not. Print the table rather than assume; s15 hold out the last five years; compare fit and trend-only on it; s16 reference with scipy.optimize.least_squares; agreement in loss and in parameters up to the (A, phi) symmetry; s17 extract numeric_grad and check_grad into the project (lab/gradcheck.py, if the sync reserves it; a chapter-local module otherwise); Laptop: each step's 823-point fit runs in seconds at 3000 to 20000 iterations of NumPy; check the 5-minute rerun budget
- **Staged failures.** nolearn: unscaled inputs blow up; wrong: a phase sign bug that trains for a while, then stops short with no seasons; crashes or nolearn: other sign bugs, as measured; wrong: a fit judged by its final loss alone
- **Figures.** chart: data with the fit (monthly, 1958 to 2026); chart: loss against step, correct and sign-bugged, log axis; chart: amplitude and phase against step in the broken run; chart: residuals and the hold-out
- **Lab components.** lab/gradcheck.py (proposed for the sync): numeric_grad(f, x, h=1e-6) and check_grad(f, grad, x, tol=1e-6)
- **Data.** Generated in the script: a seeded seasonal curve, trend plus yearly cycle plus noise, and the text says so (final data ruling, 2026-11-05: no dataset is downloaded). No Mauna Loa table, whether fetched or copied.
- **Weekend problem.** The linear reparameterisation. A sin(2 pi t + phi) = p sin(2 pi t) + q cos(2 pi t) turns the model linear, so ch. 5 solves it in one step. Named result: one solve against thousands of descent steps, the same loss to several digits, and the two-fold ambiguity (A, phi) against (-A, phi + pi) explained.
- **Facts to verify.** NOAA GML data page, terms and citation for the Mauna Loa monthly mean; the seasonal cycle's biological cause, if mentioned, from NOAA or Scripps; scipy.optimize.least_squares docs

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | scipy.optimize.least_squares fits a nonlinear least-squares problem from a function returning residuals; default method trf; default jac is finite differences. | SciPy documentation | https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html | 2026-11-05 | Docs say: "Solve a nonlinear least-squares problem with bounds on the variables."; fun returns a 1-D array of residuals; method defaults to trf; jac defaults to 2-point | Stage 8, omsources |

## Not from a source

The data are generated in the script by a known formula, and the text says so. NOAA's Mauna Loa facts were dropped with the table, under the data ruling of 2026-11-05. All numbers are printed by the steps or scripts.

## What the experiments changed

- The curve is generated with known truth (340, 16, 1.2, amplitude 3, phase 1, noise 0.3), so the fit is compared with what went in, which the real table could not offer.
- Generated data, top curvature 33.5, limit 0.0596: 0.059 converges and 0.06 blows up.
- The wrong sign on phi: falls 229-fold, amplitude to 0.006, and phi settles a quarter turn from the fit (exercise 7 shows why).
- Mutant table: all five signs caught. Losses: a, b, c and A explode (A after looking good at step 100); phi never looks wrong.
- Exercise 8: dropping A from phi's entry reaches the right answer. Only the check sees it.
- Exercise 6: at A = 0 the flipped phi entry passes the check.
- The hold-out uses descent, not lstsq, since the linear form is the weekend problem.
