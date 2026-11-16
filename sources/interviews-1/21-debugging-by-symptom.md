# 21. Debugging by Symptom --- brief and source ledger

## Brief

- **Kind.** questions: 30, 13 pp
- **Hook.** Read a curve, a gradient or an output and name the most likely fault: the loss that will not fall, the spike, the perfect score, the model that is worse in production. Every symptom comes from a real run.
- **Sections.** Loss curves: flat, diverging, spiking, falling too fast, a gap between train and validation (8); Gradients and activations: norms by layer, dead units, saturation, NaN at step N (6); Outputs: constant predictions, repeated tokens, one class only, a metric that ignores a bug (6); Data and pipeline: shuffling, labels shifted by one, augmentation on the test set, duplicated rows (5); Evaluation against production: preprocessing mismatch, eval mode, thresholds, stale features (5).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B3.14; B3.15; B6.13; B6.14; B8.24; B11.9; B15.3; B15.10.
- **Listing arc.** stars 7/13/8/2; tags research, pretraining, MLE, applied, infra; any; keep clear of the interviewq boxes of B3.14-15 and B6's run-debugging chapters
- **Figures.** up to six symptom charts in stems, each from a seeded run (figdata/interviews-1/21-*/), with numbers also stated in words so the stem is complete
- **Data.** one seeded script per symptom, staging the fault and its fix; numbers asserted, curves to CSV
- **Facts to verify.** none expected; B15 ch. 3 and 10 recalled in prose once written

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.** Every symptom is staged in a seeded run, with its fault and its fix, in
`code/interviews-1/21-debugging-by-symptom/tests/test_solutions.py`. The library behaviours the answers rely on are
asserted there, not cited: a plain Python list of layers is not registered while `ModuleList` is; the gradients of
`x / sqrt(sum x^2)`, `sqrt`, `norm` and `F.normalize` at a zero row; float16 underflow and subnormals (`finfo.tiny`,
$2^{-24}$, overflow at 65,536); `F.cross_entropy` on probabilities; `clip_grad_norm_`; Adam's default $\varepsilon$ and
its first step after a rebuild; bfloat16's machine epsilon. No figures: the outline allowed up to six symptom charts, and
every stem states its curve in numbers instead.
