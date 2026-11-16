# 22. Tabular Reinforcement Learning --- brief and source ledger

## Brief

- **Kind.** questions: 20, 10 pp
- **Hook.** The tabular core: Bellman equations solved by hand, Monte Carlo against temporal differences, Q-learning against SARSA, and exploration in bandits.
- **Sections.** Bellman equations: values of small MDPs by hand, discounting, policy against optimal values (6); Monte Carlo and TD: targets, bias and variance, n-step returns (5); Q-learning and SARSA: on- against off-policy, the cliff, update by hand (5); Exploration: epsilon-greedy, UCB, Thompson sampling, regret (4).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B4.1; B4.2; B4.3; B4.4; B4.5; B4.6.
- **Listing arc.** stars 6/8/5/1; tags research, post-training; any; keep clear of the interviewq boxes of B4.1-6
- **Figures.** a small MDP's state diagram, where an answer needs it
- **Data.** exact values by linear solve; seeded tabular runs that agree
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.** Every number is derived and checked in `code/interviews-1/22-tabular-rl/tests/test_solutions.py`:
the Bellman values by linear solve, the cliff's $\varepsilon$-greedy policies solved exactly (and the best one by policy
iteration over $\varepsilon$-greedy policies), the first-order slope against a finite difference, the seeded random walk,
bandit, lock and importance-sampling runs, and the Beta and normal integrals. The asymptotic regret lower bound is stated
as mathematics and used only for its value; no figure was needed (the outline allowed a state diagram).
