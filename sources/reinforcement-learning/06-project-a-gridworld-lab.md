# 6. Project: A Gridworld Lab --- brief and source ledger

## Brief

- **Kind.** project
- **Hook.** A method passes every test you can think of, and its agent walks straight off the map to end the episode early. The training curve rose and the code runs. There is one wrong line, and only comparing against an exact solution finds it. This project builds that exact solution, and a lab that compares each tabular method to it.
- **Sections.** The goal and the acceptance test; Stage 1: one environment, one interface; Stage 2: the exact answer; Stage 3: every method against it; Stage 4: seeds and intervals; Stage 5: a discount bug; Stage 6: a reward bug; Stage 7: shaping that is safe, and shaping that is not.
- **Defines.** optimality gap; reward shaping; potential-based reward shaping.
- **Uses (defined elsewhere).** all of ch. 1--5; reward hacking (Book 9 ch. 10, one-sentence pointer: the bug here is a coding slip, not the phenomenon that chapter treats); unit test as a property (Book 5 ch. 7, the habit).
- **Listing arc.** s01 acceptance test first: a file asserting that every method's greedy policy has an optimality gap below tol on each of three grids, against a stub; s02 lab/rl_envs.py: GridWorld and CliffWalk, printed; transition arrays tested against the step function by sampling; s03 exact solver wrapped: value iteration from arrays, reused as ground truth; s04 Monte Carlo control, SARSA, Q-learning, expected SARSA behind one train(env, cfg, seed) signature; s05 lab/rl_stats.py: run_seeds, iqm, bootstrap_ci; gap table over 20 seeds with intervals; s06 acceptance test passes on all methods; mutant test: a learner that returns a random Q must fail it; s07 discount bug: gamma applied twice in Q-learning's target: training curve fine, the policy short-sighted, the gap catches it; s08 reward bug: a step penalty with the wrong sign, or reward on leaving not entering: the agent ends the episode at the first cliff or loiters forever; s09 the fix and the test that prevents each; the same bugs against a learning-curve check, which passes them; s10 shaping: an arbitrary distance bonus changes the optimal policy (exact solver proves it); a potential-based one does not, asserted on all three grids; s11 report: one table of sweep counts, samples to reach the gap, wall time (MEASURED)
- **Staged failures.** wrong: gamma applied twice; the curve rises, the gap reveals it; wrong: step penalty sign; the agent walks off the grid, the return looks stable; wrong: a bonus for moving towards the goal, not potential-based: cycles that pay forever; nolearn: slip added to the environment but not to the arrays: the exact solver and learners disagree, the acceptance test fails on a correct learner
- **Figures.** architecture of the lab (TikZ); optimality gap against samples, per method, with intervals; bugged policies on the grid, arrows, three panels; shaped policy against unshaped, with the cycle marked
- **Lab components.** lab/rl_envs.py: GridWorld(rows, cols, walls, rewards, slip=0.0, start=(0, 0), limit=None), CliffWalk(); .reset(seed), .step(a), .arrays() -> (P, r, terminal); lab/rl_stats.py: run_seeds(fn, seeds), iqm(xs), bootstrap_ci(xs, stat, n, level, seed), curve_band(curves)
- **Data.** No data. CPU: under 60 s for a full table at 20 seeds, in plain Python; if over, cut grids rather than seeds.
- **Weekend problem.** Audit of a gridworld that learned to give up: a colleague's report, its arrays and a table of gaps. Named result: the shaping invariance rule, computed on a printed small MDP, that potential-based shaping shifts each Q by exactly -Phi(s).
- **Facts to verify.** Ng, Harada and Russell 1999: policy invariance under reward transformations, exact theorem; the bicycle-circling anecdote from Randlov and Alstrom 1998 only if the source confirms it; Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed., 2018, author-hosted PDF: section numbers and example numbers for anything we compare with

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Theorem 1: F = gamma Phi(s') - Phi(s) is necessary and sufficient for consistency with the optimal policy: sufficiency holds for any transitions and rewards; necessity says that if F is not of this form there exist proper transitions and a reward for which no optimal policy in the shaped MDP is optimal in the original | Ng, Harada, Russell, ICML 1999 | https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf | 2026-11-05 | read as page images (the text layer is garbled) | Stage 7 |
| F2 | Corollary 2: Q'*(s,a) = Q*(s,a) - Phi(s), V'* = V* - Phi; in the undiscounted case the absorbing state s0 has Phi(s0) = 0, and "Discounted MDPs have no corresponding absorbing state" | Ng, Harada, Russell, ICML 1999 | https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf | 2026-11-05 | read as page images | Stage 7; weekend problem |
| F3 | Randlov and Alstrom 1998: a simulated bicycle rewarded for progress towards a goal, with no penalty for riding away, learned to ride in tiny circles near the start | Ng, Harada, Russell, ICML 1999, Introduction (primary not read) | https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf | 2026-11-05 | read as page images | Stage 7 |

## What the runs changed

- The acceptance test, as first written (every method at 0.01 on every grid), is failed by correct learners: SARSA and expected SARSA reach exactly the 17-move route, and the three non-Q methods stop at the near prize. It was replaced by a table of limits, each stated.
- The planned discount of 0.9 on the cliff: SARSA never arrives (gap 2.5419, the loop's value). At 0.99 it arrives. Kept as an exercise.
- Gamma twice does not change the policy on the ledge, and passes the gap there: it needed the two prizes. On the plain two prizes the curve fell for correct on-policy learners too, so the curve check is told by a table, and a small move cost was added so that the curve rises.
- No slip in the model passes the gap on the lake and fails on the slipping ledge; the brief expected a clean failure.
- The closer bonus leaves the cliff alone and breaks two grids; the end potential was not in the plan, and it breaks two as well.
- Safe shaping speeds up the cliff and shows no measured difference on an open grid.
