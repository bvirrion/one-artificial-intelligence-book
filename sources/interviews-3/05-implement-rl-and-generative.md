# 5. Implement Reinforcement Learning and Generative Models --- brief and source ledger

## Brief

- **Kind.** questions: 30, 40 pp
- **Hook.** Reinforcement learning and generative models in code that can be checked: tabular methods on a small grid, policy-gradient and PPO losses, a replay buffer and a target network, then a VAE's loss, DDPM's training and sampling, classifier-free guidance and flow matching, each tested against an exact answer.
- **Sections.** Tabular methods: value iteration, Q-learning and SARSA on a small grid, epsilon-greedy with ties (6); Policy gradients and PPO: REINFORCE with a baseline, GAE, the clipped loss, the value and entropy terms, masks over finished episodes (7); Deep Q-learning pieces: a replay buffer, the target network, the double-DQN target (3); Diffusion and flows: the forward process, the training loss, one sampling step, DDIM, classifier-free guidance, a flow-matching loss and an Euler sampler (10); Other generative pieces: a VAE's loss with the reparameterisation trick, the GAN losses, UCT selection in tree search (4).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B4.1; B4.3; B4.4; B4.5; B4.7; B4.8; B4.9; B4.10; B4.11; B4.12; B4.16; B12.3; B12.7; B12.12; B12.14; B12.15; B12.21.
- **Listing arc.** stars 8/12/7/3; tags research, post-training, MLE; any; languages Python (NumPy, PyTorch CPU); keep clear of the interviewq boxes, exercises and weekend problems of B4.3-11, B4.16, B12.3, B12.7, B12.12, B12.14-15 and B12.21 (96 boxes); Book 20 ch. 22-25; and of Book 20 (interviews-1) and Book 21 (interviews-2, same run) stems; One Quant Book 20 (../one-quant-book/parts/interviews-3/), checked by a scratch script until the gate covers it
- **Data.** python/iv_*.py; exact oracles: linear solves for values, lab.toy2d's exact scores and velocities, lab.diffusion and lab.flowmatch schedules, lab.rl_ppo's gae and clipped loss as second routes
- **Facts to verify.** none expected: every claim is code run and asserted by the chapter's tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.** Every number in the answers is computed by the chapter code and asserted by `code/interviews-3/05-implement-rl-and-generative/tests/test_solutions.py`; the oracles are linear solves, brute force over policies, the exact game values of `lab.rl_games`, the lab modules `rl_ppo`, `rl_replay`, `diffusion`, `flowmatch` and `vae`, and the exact denoisers and velocities of `lab.toy2d`.
- near-ok iq:iv3:implement-rl-and-generative:4 iq:gi:denoising-diffusion:1: Book 12 derives the one-step marginal; ours writes the schedule and the jump and tests them against the reference and the marginal's moments.
- near-ok iq:iv3:implement-rl-and-generative:15 iq:iv1:deep-rl:3: Book 20 computes two targets by hand; ours writes the target, the loss and the Polyak update and tests the frozen target network.
- near-ok iq:iv3:implement-rl-and-generative:16 iq:iv1:deep-rl:3: same Book 20 question; ours writes the double target and measures the overestimation bias by simulation.
- near-ok iq:iv3:implement-rl-and-generative:23 iq:gi:project-from-points-to-small-images:5: Book 12 asks why models predict v; ours writes the six conversions and tests them, including the impossible one at zero terminal SNR.
