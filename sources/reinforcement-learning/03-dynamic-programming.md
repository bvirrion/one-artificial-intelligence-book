# 3. Dynamic Programming --- brief and source ledger

## Brief

- **Kind.** lesson
- **Hook.** Numbers spread over a grid like heat. From an all-zero table, one sweep at a time, the best route appears out from the goal; the policy stops changing many sweeps before the values do. A loop with no stopping rule never ends when the discount is 1 and a policy cycles.
- **Sections.** Evaluating a policy by sweeps; Improving a policy; Policy iteration; Value iteration; Why it converges; What it costs.
- **Defines.** Bellman backup; iterative policy evaluation; policy improvement; policy iteration; value iteration; contraction; generalised policy iteration.
- **Uses (defined elsewhere).** MDP, value functions, Bellman equations (ch. 2); norms (Book 1 ch. 2); power iteration (Book 1 ch. 6); dynamic programming as a general method (assumed; Book 2 ch. 22 uses it for Viterbi).
- **Listing arc.** s01 import the arrays of ch. 2 (rebuilt here in full): one Bellman backup for a random policy, one sweep printed as a table; s02 sweep until change below tol; compare with the linear solve of ch. 2; s03 synchronous against in-place sweeps: sweep counts printed (a suspected bug that is not one); s04 greedy policy from V: one improvement step, arrows printed; s05 check the improvement theorem: V of the new policy >= V of the old, in every state, asserted; s06 policy iteration: loop to a fixed point, count iterations; s07 value iteration: replace the expectation with a max; s08 the moment the policy stops changing against the moment the values stop changing; s09 contraction measured: ratio of successive max-norm changes against gamma; s10 sweeps against gamma for 0.5 to 0.999, with the predicted ln(1/eps)/ln(1/gamma); s11 policy iteration against value iteration: time and sweeps on growing grids (laptop timings, MEASURED); s12 an early-stopped value table: its greedy policy's real loss against the bound
- **Staged failures.** hangs: while-loop with gamma = 1 and a cycling policy: printed by a step that runs under a time limit, then the iteration-capped fix; wrong: terminal states not masked: every value inflated, the policy may still look right; nolearn: max replaced by a mean in value iteration: it evaluates the uniform policy and never improves; wrong: stopping on the policy's first repeat under ties: a tie-breaking oscillation (try before writing; a tie rule fixes it)
- **Figures.** values on the grid after 1, 5, 20 sweeps (three heat maps); max-norm error against sweep, log y, with slope gamma; sweeps against gamma, measured and predicted; policy-stable point against value-stable point on one axis
- **Lab components.** none
- **Data.** No data. CPU: NumPy, milliseconds per sweep; grids up to 50 x 50 for scaling.
- **Weekend problem.** Scheduling a warehouse robot's recharge, tiny enough to do by hand and run to check. Named result: the sweeps-to-horizon rule, sweeps about (1/(1 - gamma)) ln(1/eps), with the policy-loss bound 2 gamma eps/(1 - gamma) evaluated at printed numbers.
- **Facts to verify.** Howard 1960, Dynamic Programming and Markov Processes: policy iteration; Bellman 1957: value iteration; Banach fixed-point theorem statement, from a citable text; Williams and Baird 1993, or Singh and Yee 1994: the greedy policy loss bound 2 gamma eps/(1 - gamma); confirm who proved it and the exact form; Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed., 2018, author-hosted PDF: section numbers and example numbers for anything we compare with

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Howard's 1960 book sets out the policy-iteration method, with a value-determination operation and an improvement step | R. A. Howard, Dynamic Programming and Markov Processes, Technology Press of MIT and Wiley, 1960, chapter 4 | https://www.gwern.net/doc/statistics/decision/1960-howard-dynamicprogrammingmarkovprocesses.pdf | 2026-11-05 | chapter 4 "The Policy-Iteration Method", "Value-Determination Operation", "Iteration Cycle" | Policy iteration |
| F2 | The term dynamic programming is due to Bellman | Sutton and Barto, 2nd ed., notes to chapter 4 | http://incompleteideas.net/book/RLbook2020.pdf | 2026-11-05 | "The term dynamic programming is due to Bellman (1957a)" | Chapter opening |
| F3 | One array can be used, and it usually converges faster | Sutton and Barto, 2nd ed., section 4.1 | http://incompleteideas.net/book/RLbook2020.pdf | 2026-11-05 | "it usually converges faster than the two-array version" | Evaluating a policy by sweeps |
| F4 | The phrase curse of dimensionality is due to Bellman | Sutton and Barto, 2nd ed., notes to section 4.7 | http://incompleteideas.net/book/RLbook2020.pdf | 2026-11-05 | "The phrase curse of dimensionality is due to Bellman (1957a)" | What it costs |
| F5 | The loss from a greedy policy of an inexact table is at most 2 gamma eps / (1 - gamma); tighter by a factor of gamma than Bertsekas 1987 | S. P. Singh and R. C. Yee, An upper bound on the loss from approximate optimal-value functions, Machine Learning 16, 227--233, 1994 | https://link.springer.com/content/pdf/10.1023/A:1022693225949.pdf | 2026-11-05 | "bounded above by (2 gamma eps)/(1 - gamma)"; "the preceding bound is tighter by a factor of gamma" | What it costs |
| F6 | The Bellman optimality operator is a gamma-contraction in the max norm | Agarwal, Jiang, Kakade and Sun, working draft of January 31, 2022, Lemma 1.10 | https://rltheorybook.github.io/rltheorybook_AJKS_V3.pdf | 2026-11-05 | "Lemma 1.10. (contraction)"; the proof is also given in the text | Why it converges |
| F7 | A contraction on a non-empty complete metric space has a unique fixed point, reached by iterating from any point | Wikipedia, Banach fixed-point theorem | https://en.wikipedia.org/wiki/Banach_fixed-point_theorem | 2026-11-05 | statement read on the page | Why it converges |

## What the runs changed

- The brief's contraction ratio against gamma does not hold on the ending grid: ratio 0.58 at gamma 0.99, and about 30 sweeps at any large gamma. The ratio is gamma only on a variant in which a prize does not end things. The chapter shows both, and the predicted count applies only to the second.
- The hang needs a step cost. With zero reward on the circle, and with the default slip, the loop stops and returns a finite value. Slip 0 and a cost of 0.01 give a true hang.
- Ties: argmax never oscillates, since it takes the first best action. Random tie-breaking does: all 5 seeds reach the cap of 200 rounds, against 5 rounds when the action is kept.
- Unmasked terminals: the policy still looks right at 0.9, and is wrong at 0.99 (the start goes up).
- Timing: value iteration wins here only because our policy iteration evaluates by sweeps. Said in print.
- Weekend: with the tow at 10, the greedy policy is right from sweep 1, so the loss bound had nothing to bound. A tow of 0.4 gives one wrong sweep (loss 0.271, bound 119.6).

## Not from a source

Everything else in the chapter is mathematics derived in the text or a number printed by a step.

## EXCLUDED

- Williams and Baird 1993, NU-CCS-93-14: the Bellman-residual form of the bound. Its existence was seen only through a mailing-list post; the text was not read.
- Who first named value iteration: not read in a primary source, so not stated.
- Bellman 1957 itself: credited only through Sutton and Barto's notes.
