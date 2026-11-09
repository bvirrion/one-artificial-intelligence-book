# 16. Evaluating During Training --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** Pick the best checkpoint by a small validation set and you will pick noise. Run your evaluation with the training generator, and changing how often you evaluate changes the weights. Evaluation during training is cheap only if you know what each signal costs and how far to trust it.
- **Sections.** What it costs; How much noise a validation number has; Held-out domains; Signals other than loss; Picking a checkpoint; How far to trust it.
- **Defines.** training-time evaluation; cheap signal; held-out domain; selection noise (of a checkpoint).
- **Uses (defined elsewhere).** validation set, test-set reuse (B2 ch. 5); standard error (B1 ch. 20); score_ladder (lab.baseline, B5 ch. 6); per-domain loss (B5 ch. 25); bracket balance rate, parse rate (B5 ch. 26); repetition penalty (B5 ch. 11); last-position loss (B5 ch. 10); contamination (ch. 8); evals engineering in depth (B11, forward); fingerprint (ch. 13).
- **Listing arc.** s01_cost: eval fraction of wall clock at several cadences and window counts; s02_noise: val with 16 to 1024 windows: standard deviation against the full val, the 1/sqrt law checked; s03_same: fixed windows against fresh windows: differences between checkpoints are cleaner when fixed; s04_ladder: score_ladder on the same scale: the run crossing each rung; s05_domain: leave one subject out completely: held-out chapter against held-out domain; s06_signals: generated-text signals: repetition, bracket balance, types per 1000 tokens, recitation on a small set; cost and noise of each; s07_rank: rank correlation of each cheap signal with the full validation over checkpoints; s08_where_fail: a run past its best: which signals see it first, which never do; s09_pick: best checkpoint by small val against full val: selection noise: expected optimism by simulation, then measured; s10_rng: an evaluation that draws from the training generator: fingerprint changes with cadence; s11_fix: its own generator, no training state touched; test that cadence does not change weights; s12_lab: lab/runlog.py: eval hook; an eval that costs under 5% of the run
- **Staged failures.** wrong: evaluation drawing from the training generator: the fingerprint depends on eval cadence, and comparisons between runs get noise from it; wrong: best checkpoint on 16 windows is optimistic by more than the gap you are comparing; wrong: near-duplicate chapters across the split: validation is too kind; a held-out domain shows how much; wrong: dropout left on during evaluation (recall, B3 ch. 10; base model has none, so stage on a small variant, keep short)
- **Figures.** chart: val noise against window count; chart: signals over a run past its best; chart: rank correlation per signal; chart: selection optimism against window count
- **Lab components.** lab/runlog.py: EvalHook(windows, every, seed)
- **Data.** Base corpus. One G3 run with frequent checkpoints (60 s), read many times; held-out domain needs per-domain slices of the corpus.
- **Weekend problem.** The eval budget: given a run's length, a cost per window and the noise law, choose window count and cadence to detect a 0.01 nat change within a 5% budget. Named result: the cadence rule. Interview angles: how often should you evaluate; why can picking the best checkpoint mislead; what is a useful signal apart from the loss. Roles pretraining, evals.
- **Facts to verify.** Kept mostly measured. If any public run's eval cadence is cited: its source; dated

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | torch.randint: "Returns a tensor filled with random integers generated uniformly between low (inclusive) and high (exclusive)"; its keyword argument generator is "a pseudorandom number generator for sampling" | PyTorch documentation, torch.randint (2.15 page; installed 2.14.0) | https://docs.pytorch.org/docs/2.15/generated/torch.randint.html | 2026-11-07 | read (web page) | s. How far to trust it; omsources |
| F2 | torch.manual_seed: "Sets the seed for generating random numbers on all devices. Returns a torch.Generator object." | PyTorch documentation, torch.manual_seed (2.15 page; installed 2.14.0) | https://docs.pytorch.org/docs/2.15/generated/torch.manual_seed.html | 2026-11-07 | read (web page) | s. How far to trust it; omsources |
