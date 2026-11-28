# 8. Reasoning and RL for Language Models --- brief and source ledger

## Brief

- **Kind.** questions: 30, 14 pp
- **Hook.** Reasoning and reinforcement learning on language models: what extra samples and votes buy, how a verifier can be fooled, what group-relative advantages and length do to the gradient, what rollout infrastructure costs, and how reward exploitation is caught.
- **Sections.** Chain of thought and test-time compute: majority vote, best-of-n, pass at k, budgets (7); Verifiable rewards: exact match, unit tests, partial credit, a verifier's false positives (6); Policy optimisation for language models: group-relative advantages, length bias, the KL term, entropy collapse (7); Environments and infrastructure: rollouts, stale policies, throughput (5); Reward exploitation: hacked tests, format gaming, detecting and stopping it (5).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B9.15; B9.16; B9.17; B9.18; B9.19; B9.20; B9.21; B4.9; B4.11; B11.3; B17.11.
- **Listing arc.** stars 7/12/9/2; tags post-training, research, infra, evals; frontier lab; keep clear of the interviewq boxes of B9.15-22, B11.3 and B17.11; Book 20 (interviews-1) ch. 23 (policy-gradient and PPO mechanics), ch. 4 (best-of-n as pure probability)
- **Data.** exact vote and pass-at-k probabilities with seeded simulations beside them; a seeded verifier with planted false positives and a toy policy that learns to exploit it
- **Facts to verify.** none expected: arithmetic and mechanisms derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

Every number is either given in a stem as an assumption (success rates, checker error rates, throughputs, lengths, budgets, rewards seen in a run) or computed and checked in `code/interviews-2/08-reasoning-and-rl-for-llms/tests/test_solutions.py`: exact pass at k, binomial majorities and plurality votes by seeded simulation, group-relative advantages, the cost of all-equal groups, a straggler-bound rollout on seeded log-normal lengths, sharpening over seeded Beta-distributed rates, a planted verifier with a two-action toy policy trained by REINFORCE (`python/iv_reason.py`), best-of-k through an imperfect checker exactly and simulated, adaptive sampling budgets and the noise of a benchmark's pass at 1. No firm, model, run or paper is named. No chart was needed in the stems.
