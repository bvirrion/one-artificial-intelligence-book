# 10. Training the First GPT --- brief and source ledger

## Brief

- **Kind.** lesson, 16 pp
- **Hook.** A one-character slip in the targets and the loss falls to almost nothing in a hundred steps. assert_causal passes. The model predicts the token it has just been given.
- **Sections.** Windows and shifted targets; The loss, shapes and all; The first number to check; The loop; Measuring honestly; Learning rate, by experiment; When the corpus runs out.
- **Defines.** block size; shifted targets; context window; last-position loss.
- **Uses (defined elsewhere).** cross-entropy (B3 ch. 8); training step and epoch (B1 ch. 26, B3); AdamW (B3 ch. 11); overfit one batch (B3 ch. 14); learning-rate range test (B3 ch. 12); transformer block (ch. 8); perplexity (ch. 1); bigram baseline (ch. 6).
- **Listing arc.** s01_windows: lab.trainer.split and windows on the sample, one batch decoded to text; s02_targets: x and y side by side for one window; s03_loss: logits (B, T, n_v), reshape, cross_entropy; s04_first_loss: untrained loss equals ln n_v within a margin: lab/invariants.assert_first_loss; s05_no_shift: y = x: the failure; s06_shift_test: assert_shifted: a tiny model trained for 50 steps on a repeated window must not score well on x -> x; s07_loop: the loop itself (equal to lab.trainer.train with the prints), N=2 GPT; s08_overfit: one fixed batch to near zero in 300 steps: the method; s09_evaluate: why fixed windows; a noisy random-window eval against a fixed one; evaluate from lab; s10_last_position: why the second column exists: the sampler uses only the last position; s11_lr: 3e-1, 3e-2, 3e-3, 3e-4: 30 s each: nan, stall, good, slow; s12_gap: 6000 steps on the sample, about 2 min: train 2.53 against val 2.97 (Phase A scratch): this corpus runs out at 26 epochs; split into a shorter step or an exercise if over budget; s13_zero_grad: leave out zero_grad, what really happens; s14_default_block: lab.trainer.train with a T=64 model and the default block_size=32: the silent trap
- **Staged failures.** wrong: predicting the current token: loss near zero, garbage samples, assert_causal passes; crashes: cross_entropy on (B, T, n_v) against (B, T), the real message; then the channel-dimension confusion; nolearn: lr = 0.3: NaN or a stall, as it really happens; wrong: passing the wrong block_size to the frozen trainer: a longer-context model silently trains on short windows; nolearn or wrong: no zero_grad: report what it does
- **Figures.** schematic: a window, x and y shifted by one; chart: lr sweep curves, log y if a run diverges; chart: train and val against epochs on the sample
- **Lab components.** lab/invariants.py: assert_first_loss(model, vocab_size), assert_shifted(train_fn), assert_overfits_batch(model, x, y, steps=300), assert_block_limit(model). Teaches frozen lab/trainer.py as it stands
- **Data.** sample corpus (lab.data.load_sample)
- **Weekend problem.** The first-run checklist: from a run log to the named result, the expected first loss and the overfit bound, each stated as a test. Interview angles: first number to check, why evaluate on fixed windows, how to tell overfit from leak.
- **Facts to verify.** Nothing external beyond the methods other books own; any published training recipe named gets a row

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | PyTorch 2.14 `torch.nn.functional.cross_entropy`: input of shape (C), (N, C) or (N, C, d_1, ..., d_K); class-index targets of shape (), (N) or (N, d_1, ..., d_K): the class dimension is the second | PyTorch documentation, version 2.14 (the version in requirements) | https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.cross_entropy.html | 2026-11-05 | Shape section | section 2, failure box |
| F2 | PyTorch 2.14 `Tensor.backward` accumulates gradients in the leaves; `.grad` must be zeroed or set to None before calling it | PyTorch documentation, 2.14 | https://docs.pytorch.org/docs/2.14/generated/torch.Tensor.backward.html | 2026-11-05 | "This function accumulates gradients in the leaves" | section 4, zero_grad |
| F3 | PyTorch 2.14 `Optimizer.zero_grad(set_to_none=True)`: by default sets the gradients to None rather than to zero | PyTorch documentation, 2.14 | https://docs.pytorch.org/docs/2.14/generated/torch.optim.Optimizer.zero_grad.html | 2026-11-05 | "set_to_none ... Default: True" | section 4 |
| F4 | PyTorch 2.14 `torch.optim.AdamW`: weight_decay default 1e-2 | PyTorch documentation, 2.14 | https://docs.pytorch.org/docs/2.14/generated/torch.optim.AdamW.html | 2026-11-05 | parameter list | section 7, s15 |

## Not from a source

Every loss, count, spread and timing is printed by a step or exercise in `code/language-models/10-training-the-first-gpt/` and tested in its `tests/`. The reading of the zero_grad run through Adam's normalisation (steps of about the learning rate in the direction of the early gradients) is our derivation (exercise 7), not a quoted result. The 9.30 cross-entropy of a unigram-initialised head on random tokens is computed in the solution script from the sample's counts.

## What the runs changed from the brief

- The brief's lead of a 2.53/2.97 gap at 6,000 steps (Phase A scratch, other settings) is not what the lab GPT gives: 2.75 on training windows against 3.05 on validation. Validation stops improving at 21.6 epochs and doesn't rise by 26; it rises only with half the text (exercise 8: best 3.55 at 17.3 epochs, 3.79 at 51.8).
- The lab GPT with two blocks scores 3.15 at 3,000 steps, worse than ch. 7's one block (3.11); it reaches 3.11 only at 3,500 steps. Said in section 7.
- A rate of 0.3 does not give a nan: it stalls at the unigram's loss (5.3). 0.03 stalls a little lower (about 5.0). The failure box is the stall.
- Leaving out zero_grad doesn't diverge to nan either: the loss climbs steadily, 22 at step 1,000 and 109 at 3,000.
- Evaluation: five random draws of 256 windows spread over 0.032; the fixed windows give 3.146 twice; every window 3.153. The 256-window last-position column has a standard error of 0.12, so ch. 9's apparent rise at the last positions was noise of those windows; every window gives 3.08 at position 31 and no rise. Position 0 scores 4.08, worse than the bigram (3.69).
- Step arc: the crash (s03) and the loss (s04) are separate steps; a fixed-window evaluation step (s10) and a last-position step (s11) replace the brief's s09/s10; s15 measures the block-size trap as the movement of the untrained rows (0.0012, weight decay only, against 0.2575 with the right block size).
- No external paper is needed; the four rows are PyTorch 2.14 docs.
