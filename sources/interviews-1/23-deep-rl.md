# 23. Deep Reinforcement Learning --- brief and source ledger

## Brief

- **Kind.** questions: 25, 11 pp
- **Hook.** Deep RL details interviewers probe: replay and target networks, the policy-gradient derivation and its baselines, advantage estimation, PPO's clipping and its other details, and offline RL's overestimation.
- **Sections.** Value methods: replay, target networks, overestimation and double Q (5); Policy gradients: the derivation, REINFORCE, baselines and variance (6); Actor-critic and GAE: lambda's limits, the bias it trades (5); PPO details: the clipped ratio by hand, advantage normalisation, value clipping, KL early stopping (6); Offline RL: distribution shift, overestimation on unseen actions, conservative fixes (3).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B4.7; B4.8; B4.9; B4.10; B4.11; B4.12; B4.13; B4.20; B9.8.
- **Listing arc.** stars 6/11/7/1; tags research, post-training; frontier lab, big tech; keep clear of the interviewq boxes of B4.7-13 and B4.20
- **Data.** exact gradient and clip computations; small numpy environments (bandit, chain) for variance claims
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.** Every number is derived and checked in `code/interviews-1/23-deep-rl/tests/test_solutions.py`:
the targets, gradients, ratio statistics, the Huber loss's gradient (torch's `huber_loss`), the clipped value loss, prioritised weights and conservative penalty by hand (torch
autograd where a gradient is quoted), the two-state divergence with and without a frozen target, and the seeded runs (the
$\lambda$-return sweep, PPO on a bandit over 100 seeds, fitted Q iteration with fixed and shared offsets, the missing
$\gamma^t$, truncated traces, the optimal baseline). Practice claims were removed rather than sourced: the answers state
no default hyperparameter, no published ablation and no named method's theorem beyond what they derive.
