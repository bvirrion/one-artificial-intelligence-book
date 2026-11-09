# 2. Markov Decision Processes --- brief and source ledger

## Brief

- **Kind.** lesson
- **Hook.** The same small grid, two discount factors, two opposite best policies: at 0.9 the robot takes the near small prize, at 0.99 it walks past it to the far big one. And at 1.0, one of the policies has no finite value at all, and the program that computes it stops with a singular matrix.
- **Sections.** Agent and environment; Returns and the discount; Policies and value functions; The Bellman expectation equation as a linear system; Optimality; What is not Markov.
- **Defines.** agent; environment; Markov property; Markov decision process; episode; trajectory; discounted return; discount factor; effective horizon; policy; state-value function; action-value function; Bellman expectation equation; Bellman optimality equation; optimal policy; terminated episode; truncated episode; partially observable Markov decision process.
- **Uses (defined elsewhere).** matrix inverse, linear systems (Book 1 ch. 5); eigenvalues of a stochastic matrix, power iteration (Book 1 ch. 6, 9); conditional expectation (Book 1 ch. 17); Markov chain (Book 1 ch. 9); bandit, regret (ch. 1).
- **Listing arc.** s01 new file: a five-by-five grid as a class with reset and step, walk with random actions, printed map; s02 add a trajectory recorder: list of (s, a, r), print one episode; s03 discounted return computed backwards along one trajectory, at gamma 0.9 and 0.99; s04 policies as an array; fixed policy roll-outs; average return over 10000 episodes from the start state; s05 slip probability added: the same policy now gives a distribution of returns, histogram printed; s06 write P and r as arrays, tested against the step function (every transition by sampling); s07 Bellman expectation as a linear system: V = solve(I - gamma P_pi, r_pi); compare with s04 within the Monte Carlo interval; s08 Q from V, then V from Q; the identity asserted; s09 gamma = 1 with a policy that never reaches the end: LinAlgError, the marker failure; s10 brute force over all deterministic policies of a four-state MDP: the best one improves every state at once (see it, then state the proposition); s11 the near prize against the far prize: sweep gamma, print the crossing; s12 terminated against truncated: time limit added, value estimate changes near the limit; s13 hide a key bit from the observation: same observation, two right actions, best memoryless return printed against the full-state return
- **Staged failures.** crashes: gamma = 1 with a loop, a singular matrix; wrong: returns summed forwards with the wrong power of gamma; numbers plausible, Monte Carlo check fails; wrong: an observation without the key bit; a policy that looks converged is the best memoryless one and far from optimal; wrong: truncation treated as termination: values drop near the time limit
- **Figures.** the MDP as a state diagram (TikZ); agent-environment loop (TikZ); best policy arrows on the grid at gamma 0.9 and 0.99; value against gamma for the two prizes, with the crossing; histogram of returns for one stochastic policy
- **Lab components.** none (ch. 6 gathers the grid into lab/rl_envs.py)
- **Data.** No data. CPU: NumPy, seconds per step. Monte Carlo checks use 10000 episodes.
- **Weekend problem.** A battery-powered delivery robot chooses between a nearby and a far charging depot. Parts: write the MDP, solve it by hand with a linear system, sweep gamma and the slip. Named result: the effective horizon rule, 1/(1 - gamma) steps, tested against the crossing point the solver gives, and where it stops being accurate.
- **Facts to verify.** Bellman 1957, Dynamic Programming: the principle of optimality wording; Puterman 1994: existence of a deterministic optimal stationary policy in discounted finite MDPs; Gymnasium's terminated and truncated API: the shape we copy, with its documentation URL and version; Sutton and Barto's reward indexing convention, so the book can state the difference; Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed., 2018, author-hosted PDF: section numbers and example numbers for anything we compare with

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Sutton and Barto write the reward due to A_t as R_{t+1}, and say that both conventions are widely used | Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed., section 3.1, footnote 4 | http://incompleteideas.net/book/RLbook2020.pdf | 2026-11-05 | "We use R_{t+1} instead of R_t to denote the reward due to A_t ... both conventions are widely used in the literature" | Agent and environment |
| F2 | Gymnasium's step returns observation, reward, terminated, truncated, info; terminated is a terminal state "as defined under the MDP of the task"; truncated a condition "outside the scope of the MDP"; changed in 0.26 | Gymnasium documentation, Env API | https://gymnasium.farama.org/api/env/ | 2026-11-05 | read on the page | dat:rl:markov-decision-processes:gymnasium |
| F3 | No bootstrap on termination, a bootstrap on truncation | Gymnasium tutorial, handling time limits (compatible with Gymnasium 1.4.0) | https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/ | 2026-11-05 | "When an episode ends due to termination we don't bootstrap, when it ends due to truncation, we bootstrap." | dat:rl:markov-decision-processes:gymnasium |
| F4 | A stationary deterministic policy simultaneously maximises the value in all states, among all non-stationary and randomised policies, in a finite discounted MDP | Agarwal, Jiang, Kakade and Sun, Reinforcement Learning: Theory and Algorithms, working draft of January 31, 2022, Theorem 1.7 | https://rltheorybook.github.io/rltheorybook_AJKS_V3.pdf | 2026-11-05 | "there exists a stationary and deterministic policy that simultaneously maximizes V pi (s) for all s" | Optimality |

## What the runs changed

- The opening numbers are 4.500 and 6.524, exact powers; the crossing is 0.9455 with no slip and 0.9500 with slip 0.1.
- gamma = 1 is singular only for a policy that can loop forever. The brief's "gamma = 1 with a loop" stands, but a policy that reaches a prize has value 7.0 at gamma 1, because prize rows are zero.
- A limit of 4 gives 0.007 rather than 0 for the far plan: slips can land on the near prize.
- Hidden key: position-only deterministic scores 0.000 and a random memoryless policy 0.159, so the "looks converged" story became "every table scores the same".
- Weekend: H* minus the rule stays near 0.5, explained by the expansion of 1/(1 - exp(-x)). Slip stretches H* by nearly 1/(1 - s).

## Not from a source

Everything else in the chapter is mathematics derived in the text or a number printed by a step.

## EXCLUDED

- Bellman's wording of the principle of optimality: not printed. The AMS copy of Bellman 1954 refused the fetch (HTTP 403) and the RAND copy returned a web page; only secondary statements were read. The chapter names neither the principle nor a date for it.
- Puterman 1994's theorem number: not read. Existence is cited to the Agarwal et al. draft, Theorem 1.7, which was read.
