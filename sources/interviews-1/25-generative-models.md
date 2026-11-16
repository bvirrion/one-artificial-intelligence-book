# 25. Generative Models --- brief and source ledger

## Brief

- **Kind.** questions: 25, 12 pp
- **Hook.** The generative families by their objectives: the VAE's ELBO, the GAN's game, diffusion's noise schedule and loss, flow matching, and guidance. Written last, after Book 12.
- **Sections.** VAEs: the ELBO, reparameterisation, posterior collapse, blurry samples (6); GANs: the minimax game, mode collapse, Wasserstein loss (5); Diffusion: forward process in closed form, noise prediction, schedules, sampling steps (7); Flow matching: probability paths, the conditional target, straight paths (4); Guidance: classifier-free guidance by formula, the guidance scale's trade (3).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B2.21; B4.12; B12.1; B12.3; B12.7; B12.8; B12.12; B12.14; B12.15; B12.21; B12.24.
- **Listing arc.** stars 6/11/7/1; tags research, applied; frontier lab, big tech; keep clear of the interviewq boxes of Book 12's chapters, read once Book 12 has landed
- **Data.** closed-form forward process and ELBO terms; a seeded 2-D diffusion or flow-matching check
- **Facts to verify.** paper dates and results named in answers, through the ledger, only where an answer cites one

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.** Every number in the answers is derived in the answer and asserted in
`code/interviews-1/25-generative-models/tests/test_solutions.py`: closed-form KL and Bernoulli terms (with a seeded
Monte Carlo check), the linear schedule's products, the conjugate model's ELBOs and seeded importance-weighted bounds,
the linear VAE's optimum by numerical maximisation of its likelihood, GAN losses, Wasserstein distances (scipy) and a
seeded linear critic, the inception score, diffusion target conversions, the Gaussian and two-point loss floors
(seeded), the leftover terminal signal, the two-point and four-point marginal velocities with seeded Euler runs, the
Gaussian guidance closed form, and the guided probability-flow ODE on the mixture (Heun, seeded) against the tilted
density by quadrature. No paper, model or published result is cited. Written before Book 12 landed (4 of its 26
chapters existed): the questions avoid the interview angles and staged failures listed in Book 12's briefs; the box
and originality checks must be rerun once Book 12 is written.
