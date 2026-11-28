# 2. The Transformer in Depth --- brief and source ledger

## Brief

- **Kind.** questions: 40, 16 pp
- **Hook.** The decoder-only transformer known to the number: the mask and the shifted target, positions, norms and the residual stream, whole-model parameter counts, the memory and FLOPs of a training step, and the output layer.
- **Sections.** The causal mask and the shifted target: leaks, off-by-ones, what the loss reveals (7); Positions: learned, sinusoidal and rotary; extrapolation; what a model without positions can compute (6); Normalisation and the residual stream: pre- against post-norm, RMSNorm, growth along depth, the final norm (7); Parameter counts of whole models: embeddings, blocks, tied heads, gated feed-forward layers (7); Memory and FLOPs of a training step: activations per token, the 6N rule, attention's share, recomputation (7); The output layer: vocabulary-size costs, logit growth and z-loss, the softmax over a large vocabulary (6).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B3.19; B3.20; B5.7; B5.8; B5.9; B5.10; B5.12; B5.13; B5.14; B6.10.
- **Listing arc.** stars 10/16/11/3; tags research, pretraining, MLE, inference; any, frontier lab; keep clear of the interviewq boxes of B3.19-20 and B5.7-14; Book 20 (interviews-1) ch. 18, all 30 (shapes, head parameter counts, cache per token, rotary wavelengths, linear biases, padding side, the blockwise softmax merge, the triu offset) and ch. 14 (norms): go to whole models, the residual stream and the step's budget instead
- **Figures.** a residual-stream norm against depth for pre- and post-norm, from a seeded run, if an answer needs it
- **Data.** torch checks of every count against built modules (lab.accounting as a second route); seeded tiny models for the mask, shift and position questions, under 20 s
- **Facts to verify.** none expected: arithmetic and mechanisms derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.**

Every number is derived in the answer and recomputed in `code/interviews-2/02-transformer-depth/tests/test_solutions.py`: exact counts (with a GPT-2-style model built on torch's meta device and the lab's `accounting` as second routes), autograd's saved tensors counted on the lab's `Block` and on a gated, grouped-head block (`python/iv_transformer.py`) at four shapes each, float64 checks of rotary positions, document masks, norm folding and prefix equivalence on the lab's `GPT`, and precision checks in float16 and bfloat16. Question 24's peak of $10^{15}$ FLOP/s per accelerator is stated as an assumption.
