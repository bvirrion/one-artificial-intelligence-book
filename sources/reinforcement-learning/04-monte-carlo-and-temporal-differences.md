# 4. Monte Carlo and Temporal Differences --- brief and source ledger

## Brief

- **Kind.** lesson
- **Hook.** A commute estimate. Monte Carlo waits until you arrive to correct your guess; temporal difference corrects it at each junction, using the next guess. On a walk of five squares, with the same ten episodes, one of them is plainly closer to the truth, and which one depends on the step size. Both answers are measured against an exact solution.
- **Sections.** Prediction without a model; Learning from whole episodes; Learning from the next guess; Bias and variance, measured; n steps and lambda.
- **Defines.** first-visit Monte Carlo; every-visit Monte Carlo; temporal difference learning; TD error; bootstrapping; n-step return; lambda-return; eligibility trace.
- **Uses (defined elsewhere).** Monte Carlo estimation, law of large numbers (Book 1 ch. 20); bias (Book 1 ch. 21); variance (Book 1 ch. 17); bias-variance decomposition (Book 2 ch. 8); value function, Bellman equation (ch. 2); exact solve (ch. 2).
- **Listing arc.** s01 new file: the five-state random walk, with the exact values from a linear solve; s02 every-visit Monte Carlo with a running average, RMS error printed; s03 first-visit against every-visit on the same data; s04 constant step-size Monte Carlo, the update form that TD changes in one term; s05 TD(0): one line differs; RMS after 10 and 100 episodes; s06 step-size sweep for both over 100 runs: the error curves of the textbook example, regenerated; s07 instrument a single state: bias and variance of the Monte Carlo target and of the TD target, against the true values, at fixed V; s08 repeat s07 with a poor V: TD's bias grows with the error of V (a second point before a rule); s09 batch training on a fixed set of 8 episodes (the A/B example): the two converge to different answers; print both and explain them; s10 n-step TD for n = 1, 2, 4, 8, 16: error against n and step size on a 19-state walk; s11 lambda-return by forward view, on stored episodes; s12 eligibility traces (backward view): matches s11 offline within rounding, asserted
- **Staged failures.** wrong: the bootstrap uses V of the terminal state, which has been updated: values drift above truth and nothing crashes; nolearn: step size 1.0 for TD: the error never falls, it oscillates with the last sample; hangs: Monte Carlo on a policy that never terminates: an episode that never ends, capped by a time limit, and the reason a TD update needs no episode end
- **Figures.** backup diagrams for MC, TD, n-step (TikZ); RMS error against episode, MC and TD at three step sizes; bias squared and variance of each target at one state; error against n and step size, the U-shaped family
- **Lab components.** none
- **Data.** No data. CPU: NumPy, under 10 s per step at 100 runs. Exact values from the linear solve serve as ground truth.
- **Weekend problem.** Forecasting delivery times along a fixed route, each stop updating the arrival estimate. Named result: the best n of an n-step return, found by bias-variance decomposition on a chain, and how it moves with the chain's length.
- **Facts to verify.** Sutton 1988, Learning to Predict by the Methods of Temporal Differences, Machine Learning 3; Sutton and Barto examples 6.2 and 6.4, for what we regenerate; Singh and Sutton 1996: replacing traces; Tesauro 1995, TD-Gammon, as a one-line historic point; Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed., 2018, author-hosted PDF: section numbers and example numbers for anything we compare with

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Example 6.2: the five-state walk from C, reward +1 on the right, undiscounted, table initialised to 0.5, RMS averaged over 100 runs; "The TD method was consistently better than the MC method on this task" | Sutton and Barto, 2nd ed., Example 6.2 | http://incompleteideas.net/book/RLbook2020.pdf | 2026-11-05 | read in the PDF | Prediction without a model; sweep |
| F2 | Example 6.4: the eight episodes A, 0, B, 0; six of B, 1; one of B, 0 | Sutton and Barto, 2nd ed., Example 6.4 | http://incompleteideas.net/book/RLbook2020.pdf | 2026-11-05 | read in the PDF | Bias and variance, measured |
| F3 | Example 7.1: a 19-state walk with -1 on the left and the values initialised to 0 | Sutton and Barto, 2nd ed., section 7.1 and Figure 7.2 | http://incompleteideas.net/book/RLbook2020.pdf | 2026-11-05 | "with 19 states instead of 5 (and with a -1 outcome on the left, all values initialized to 0)" | n steps and lambda |
| F4 | Sutton 1988 separated temporal-difference learning from control, as a general prediction method | Sutton and Barto, 2nd ed., section 1.7 (primary paper not read) | http://incompleteideas.net/book/RLbook2020.pdf | 2026-11-05 | "A key step was taken by Sutton (1988) by separating temporal-difference learning from control, treating it as a general prediction method" | Learning from the next guess |
| F5 | Tesauro's TD-Gammon brought additional attention to the field, in 1992 | Sutton and Barto, 2nd ed., section 1.7 (primary paper not read) | http://incompleteideas.net/book/RLbook2020.pdf | 2026-11-05 | "In 1992, the remarkable success of Gerry Tesauro's backgammon playing program, TD-Gammon, brought additional attention to the field" | Learning from the next guess |
| F6 | Singh and Sutton 1996 distinguished every-visit and first-visit Monte Carlo and proved results about them; both converge | Sutton and Barto, 2nd ed., notes 5.1--2 and section 5.1 (primary paper not read) | http://incompleteideas.net/book/RLbook2020.pdf | 2026-11-05 | "Singh and Sutton (1996) distinguished between every-visit and first-visit MC methods and proved results" | Learning from whole episodes |
| F7 | The replacing trace is an older kind of trace | Sutton and Barto, 2nd ed., section 12.11 area | http://incompleteideas.net/book/RLbook2020.pdf | 2026-11-05 | "Earlier work often used a third kind of trace called the replacing trace" | n steps and lambda |

## What the runs changed

- alpha = 1 does not oscillate with the last sample as the brief says. The table freezes at 0, 0, x, 1, 1 and the error is exactly 0.325 at every checkpoint, because walking copies a neighbour's value. A step of 0.5 is the one that jumps about.
- TD's low variance is not a law: a steep table around C gives 0.218 against 0.25, and a flat one gives 0. Added to the brief's second point.
- Offline lambda-returns at alpha 0.2 on the 19-state walk explode (14.664), since visits add up. Explanation tested through the replacing trace (0.306 against 12.383). The trace comparison therefore moved to alpha 0.05.
- The best n in our table is 2 at step 0.4 (0.166), with 4 and 8 close behind; we say what our table shows.
- Weekend: the formula predicts the target's error exactly and only the direction in learning: at 20 episodes the best n is 20, not the formula's 12; by 400 episodes it is 1.
- The terminal mutant does not "drift a little": values reach 122 at 5,000 episodes.

## Not from a source

Everything else in the chapter is mathematics derived in the text or a number printed by a step.

## EXCLUDED

- The textbook's reference list prints Sutton's title as "the method of"; bibliographic records found by search (DOI 10.1007/BF00115009) print "the methods of", which the chapter uses. The Springer page redirected to a sign-in host, so it was not read.
- Sutton 1988, Tesauro 1995 and Singh and Sutton 1996 were not read directly. Statements about them are the textbook's, and the chapter says so.
