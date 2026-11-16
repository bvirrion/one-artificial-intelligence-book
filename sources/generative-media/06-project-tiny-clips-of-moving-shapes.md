# 6. Project: Tiny Clips of Moving Shapes --- brief and source ledger

## Brief

- **Kind.** project, 20 pp
- **Hook.** Build, from an empty file, a model that writes 16-frame clips of two shapes that move, bounce and pass behind a bar, conditioned on a short caption (``red square right, blue disc up''), on a laptop in under an hour of training, and measure what it cannot do.
- **Sections.** The task and its acceptance test; Data and captions; The model; Training run; Acceptance, metric by metric; A planted bug; What the model cannot do.
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** everything of ch. 1-5; classifier-free guidance (B12 ch. 21); text conditioning (B12 ch. 21); acceptance suite (B9 ch. 5); checkpoint, reproducible run (B6 ch. 13, 17); run log (B6 ch. 14).
- **Listing arc.** s01_spec: the acceptance test written first: track error, caption agreement (a program reads direction and colour), FVD band, flicker, return rate; s02_data: lab.clips with captions; held-out caption combinations; s03_model: latent spacetime denoiser with caption tokens by cross-attention (lab.videogen parts); s04_train: the cached training run (CLI first, about 30-45 min, one thread), loss curve; s05_sample: 64 clips per held-out caption; acceptance table; s06_guidance: guidance weight sweep: caption agreement against diversity; s07_bug: planted bug: captions shuffled within the batch at training time: loss fine, agreement at chance; s08_bug_test: the test that catches it before training (caption-swap sensitivity on a tiny model); s09_held_out: held-out combinations (a colour never seen moving up): composition measured; s10_limits: what it cannot do: three objects, rotation, 32 frames, unseen shapes (each measured)
- **Staged failures.** wrong: captions misaligned with clips in the batch: the denoising loss is unaffected, conditioning is lost; wrong: guidance too strong: caption agreement rises, motion diversity collapses
- **Figures.** image grid: one clip per held-out caption; chart: training loss and acceptance metrics against steps; chart: caption agreement and diversity against guidance weight; schematic: the whole model, from caption and noise to frames
- **Lab components.** none new: lab.videogen, lab.clips
- **Data.** lab.clips: generated clips of moving shapes, seeded, said so in print; no download; Book 12's frozen diffusion and flow-matching core (code/lab, frozen in its lab stint; fallback in PROGRESS.md)
- **Weekend problem.** The acceptance sheet: every criterion of s01 with its value and band, and the named result, the held-out caption agreement of the model against the in-distribution agreement. Interview angles: how you would scale this to real video; what you would measure first.
- **Facts to verify.** GPU tier is not needed; state the laptop time of the cached run from MEASURED.txt

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Classifier-free guidance (Ho, Salimans), arXiv:2207.12598, 2022: "we jointly train a conditional and an unconditional diffusion model"; guidance can "trade off mode coverage and sample fidelity in conditional diffusion models post training", "a trade-off between sample quality and diversity" | J. Ho and T. Salimans, "Classifier-Free Diffusion Guidance", arXiv:2207.12598 | https://arxiv.org/abs/2207.12598 | 2026-11-15 | abstract | s06 guidance paragraph (Ho and Salimans describe a trade-off between sample quality and diversity); iq 4; omsources |
