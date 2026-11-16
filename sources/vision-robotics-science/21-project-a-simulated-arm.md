# 21. Project: A Simulated Arm --- brief and source ledger

## Brief

- **Kind.** project
- **Hook.** The task: push a block to a marked spot on the table, from any start, within 10 seconds. A controller built from the last nine chapters, inverse kinematics plus MPC on a known model, succeeds 94 times in 100. A diffusion policy trained on 300 of its demonstrations succeeds 88 times; with the block 30 % heavier, the controller drops to 70 and the policy to 41.
- **Sections.** The task and the acceptance test; A controller from models; A policy from demonstrations; The comparison; Perturbations; What neither can do.
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** forward and inverse kinematics, damped least squares, manipulator Jacobian (ch. 12); computed-torque control, PID controller (ch. 13); model predictive control (Book 4 ch. 18), direct shooting, warm start (ch. 14); Kalman filter, sensor fusion (ch. 15); contact model (ch. 16); diffusion policy, action chunking (ch. 17); domain randomisation (ch. 18); behavioural cloning, DAgger (Book 4 ch. 14); paired bootstrap, confidence interval (Book 11 ch. 2).
- **Listing arc.** s01 new file: the task and acceptance test: success within 10 s on 100 fixed starts, reported with an interval; s02 the controller: a pushing contact point from geometry, IK to it, MPC on the block's planar model; success, time; s03 the controller's failures by start: the block in a corner; s04 demonstrations from the controller (with noise for coverage), 300 episodes; a diffusion policy from images and joint states, cached; s05 the comparison on the same 100 starts, paired; intervals; s06 perturbations: heavier block, more friction, sensor noise, a camera moved by 2 cm; success table for both; s07 DAgger with the controller as expert: the policy recovers some of the gap (run decides how much); s08 randomised demonstrations (ch. 18) against the camera shift; s09 what neither can do: a block shape never seen; a second block in the way; printed
- **Staged failures.** wrong: the policy matches the controller on nominal starts and falls apart under a heavier block; wrong: a 2 cm camera shift breaks the learned policy and not the controller (which reads state); wrong: an acceptance test without paired starts calls a difference that is noise
- **Figures.** the scene with block, target and arm (TikZ from simulator state); success by method and perturbation with intervals (bars); failure starts on the table for each method (scatter); the project's two pipelines (TikZ)
- **Lab components.** uses lab/arm.py (with contact)
- **Data.** Generated demonstrations in our simulator. CPU: policy training cached, expected 10-15 min; evaluation 100 starts x 6 conditions x 2 methods, about 5 min, cached.
- **Weekend problem.** Choosing between a model-based controller and a learned policy for a packing cell. Parts: success intervals for 100 trials by hand; the paired comparison; the cost of a new block type for each method; the decision. Named result: the robustness ratio, success under each perturbation over nominal success for each method, measured, with the perturbation that separates them.
- **Facts to verify.** Chi et al. 2023, arXiv 2303.04137: push-T task (our task is analogous, said so); Ross et al. 2011 DAgger, as Book 4 ch. 14 cites it; Florence et al. 2019 / Mason 1986, Mechanics and planning of manipulator pushing operations, IJRR (for the pushing model)

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Diffusion Policy: "We benchmark Diffusion Policy across 12 different tasks from 4 different robot manipulation benchmarks"; "an average improvement of 46.9%"; Push-T: the robot must "precisely push the T- shaped block into the target region" and then "move the end-effector to the end-zone" | Chi, Xu, Feng, Cousineau, Du, Burchfiel, Tedrake and Song, "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion", arXiv 2303.04137 (v1 7 Mar 2023) | https://arxiv.org/abs/2303.04137 ; https://diffusion-policy.cs.columbia.edu/ | 2026-11-15 | quoted sentences (abstract page and project page, read as data) | omsources (Push-T as the task's cousin) |
| F2 | DAgger: "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning", AISTATS 2011, PMLR 15, pp. 627-635; "a new iterative algorithm, which trains a stationary deterministic policy", "a no regret algorithm in an online learning setting" | Ross, Gordon and Bagnell | https://proceedings.mlr.press/v15/ross11a.html | 2026-11-15 | quoted sentences (read as data) | omsources; sec. remedies |
| F3 | Mason 1986, "Mechanics and planning of manipulator pushing operations", IJRR: not read (publisher page 403, institutional page 404); not cited; the chapter's pushing model is its own one-dimensional sliding model, stated as such | - | https://journals.sagepub.com/doi/10.1177/027836498600500303 | 2026-11-15 | not read | not used |

## Changes from the brief

- The task is a one-dimensional push of a box along a table to a mark, in the vertical plane of `lab/arm_contact.py`, not a planar push: the contact scene of ch. 16 is a 2D side view.
- s03: the controller's failures are staged as a feedforward computed for the nominal block (no integral term), not as blocks in a corner; with the integral term it succeeds on every start.
- The policy: 12,000 training steps, not 4,000 (4,000 gave 16 of 100; exercise 6 compares them).
- A bug found on the way and kept in the text (s04): `record` returned rows interleaved across the lockstep episodes, so every action chunk was one label repeated; the policy then reached 29 of 100. Sorting by episode gave 45.
- The brief's staged failures did not happen as planned. The policy does not match the controller nominally (45 against 100) and does not fall apart under a heavier block or a 2 cm camera shift (43 and 43): its failures are its own imprecision (2 cm a pixel, the tolerance), shown by exercise 4 (overshoot.py). s07 is a failure box about that.
- s08: DAgger made the policy worse (45 to 4 to 0), not better; the likely cause, an expert with a hidden approach mode, is measured by exercise 5 (relabel.py, 78 % against 59 % push labels) and stated as likely, not proved.
- s09: domain randomisation of the camera cost 42 starts (3 of 100 everywhere) and bought nothing, since the fixed-camera policy loses only 2 starts at 2 cm.
- s10: the brief's unseen block shape became a block 60 % wider (controller 100, policy 13), with a block sensor 3 cm off (controller 0, policy 45) as the controller's weak point; a second block in the way was dropped.
- The paired-start failure became s06 (ten points from the choice of starts) plus exercise 7 (paired against unpaired, equal here because the controller never fails).
- Exercise scripts replaced: execute.py and noise_sweep.py by overshoot.py and relabel.py.
