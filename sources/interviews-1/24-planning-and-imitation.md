# 24. Planning and Imitation --- brief and source ledger

## Brief

- **Kind.** questions: 15, 8 pp
- **Hook.** Search and learning from demonstrations: MCTS and AlphaZero's targets, behavioural cloning's compounding error and DAgger, and model-based methods' compounding model error.
- **Sections.** MCTS and AlphaZero: UCT and PUCT by hand, visit counts as policy targets, value targets (6); Imitation: compounding error, DAgger, when cloning is enough (5); Model-based RL: compounding model error, planning horizons, model predictive control (4).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B4.14; B4.15; B4.16; B4.17; B4.18; B4.19.
- **Listing arc.** stars 4/6/4/1; tags research, post-training; any; keep clear of the interviewq boxes of B4.14-19
- **Data.** MCTS on a tiny game with exact counts; a seeded cloning-error growth against horizon
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.** Every number is derived and checked in
`code/interviews-1/24-planning-and-imitation/tests/test_solutions.py`: the search indices, visit-count targets, Dirichlet
and binomial tails by exact distributions (scipy) with seeded samples, the cloning metrics, the tiny game searched to exact
counts, the uniform and ordered planning replays, the eight threads with and without virtual loss, the seeded bootstrap
ensemble and its three planners, and the copying clone (scikit-learn's `LogisticRegression` fitted to seeded
demonstrations, then run in closed loop with an exact filter for comparison). No game, system or published number is cited.
