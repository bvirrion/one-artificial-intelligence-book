# 18. Attention --- brief and source ledger

## Brief

- **Kind.** questions: 30, 13 pp
- **Hook.** Attention from first principles: the soft lookup, shapes and heads, the costs in time and memory, masks and positions, and the numerics that break it.
- **Sections.** From first principles: a lookup by hand, the softmax's temperature, what the scale does (6); Shapes and heads: Q, K, V shapes, head splits, parameter counts, grouped heads (6); Costs: FLOPs and memory in T and d, the score matrix, what decoding with a cache changes (6); Masks and positions: causal and padding masks, permutation equivariance, rotary relative positions (6); Numerics and variants: stable softmax, masking values, cross-attention, linearised attention (6).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B3.19; B3.20; B5.7; B5.8; B5.9; B5.12; B10.2.
- **Listing arc.** stars 8/12/8/2; tags research, pretraining, inference, MLE; any; keep clear of the interviewq boxes of B3.19-20, B5.7-9 and B5.12 (the closest neighbours of the whole book: every stem is checked by hand against them)
- **Figures.** a mask pattern or a score-matrix sketch, if an answer needs it
- **Data.** numpy and torch checks of every shape and count; the softmax entropy against the scale, measured
- **Facts to verify.** none expected: mathematics derived and checked by the tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.** Every number is derived and checked in `code/interviews-1/18-attention/tests/test_solutions.py`.
The library and format behaviour the answers state is asserted there against torch 2.14, not ledgered: the parameter
count of `nn.MultiheadAttention(768, h)` for any h; float16's largest finite value 65,504 and `exp(11)` = 59,872 in
float16; a softmax over a row of `-inf` returning nan; `-1e9` cast to float16 becoming `-inf`; bfloat16 and float16
machine epsilons and the stalled chain sums.
