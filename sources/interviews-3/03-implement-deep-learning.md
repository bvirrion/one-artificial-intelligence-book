# 3. Implement Deep Learning --- brief and source ledger

## Brief

- **Kind.** questions: 40, 45 pp
- **Hook.** The machinery of deep learning from a blank file: reverse-mode autodiff, an MLP and its losses with the backward pass by hand, optimisers, normalisation and dropout, convolution and attention, in NumPy, and the same pieces in PyTorch and JAX idiom, each checked by a gradient test.
- **Sections.** Autodiff from scratch: a scalar and a tensor engine, topological order, fan-out, broadcasting in the backward pass, a gradient check (8); An MLP and its losses by hand: forward and backward in NumPy, stable softmax with cross-entropy, initialisation, a training loop that overfits one batch (8); Optimisers: momentum, Nesterov, Adam and AdamW with bias correction, gradient clipping, a warmup and cosine schedule (7); Normalisation and regularisation: batch norm with running statistics and its backward pass, layer and RMS norm, inverted dropout, train against eval mode (7); Convolution, pooling and attention: conv2d by im2col, pooling's backward pass, scaled dot-product attention with masks, multi-head attention (6); Framework idiom: a custom autograd function in PyTorch, nn.Module parameters and buffers, jax.grad, vmap and jit, einsum (4).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B1.10; B1.12; B1.13; B1.15; B3.1; B3.2; B3.3; B3.4; B3.5; B3.6; B3.7; B3.8; B3.9; B3.10; B3.11; B3.12; B3.13; B3.16; B3.18; B3.19; B5.14.
- **Listing arc.** stars 10/16/10/4; tags research, MLE, pretraining; any; languages Python (NumPy, PyTorch CPU, JAX CPU); keep clear of the interviewq boxes, exercises and weekend problems of B1.10-13, B3.1-14, B3.16, B3.19 and B5.14 (121 boxes; Book 3 ch. 4-6 build the same engine step by step: ours ask for a new piece of it under a constraint, not the engine again); Book 20 ch. 13-18; and of Book 20 (interviews-1) and Book 21 (interviews-2, same run) stems; One Quant Book 20 (../one-quant-book/parts/interviews-3/), checked by a scratch script until the gate covers it
- **Data.** python/iv_*.py; every backward pass checked against finite differences and against torch.autograd or jax.grad; seeded tiny training runs that must overfit a batch
- **Facts to verify.** none expected: every claim is code run and asserted by the chapter's tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.** Every number in the answers is computed by the chapter code and asserted by `code/interviews-3/03-implement-deep-learning/tests/test_solutions.py`; the machine-dependent digits of the digits run are in a test marked `reference`.
