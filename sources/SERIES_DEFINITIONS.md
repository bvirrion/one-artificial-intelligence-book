# Series definitions: who owns each term

Each term is defined once in the series, with `\emph{term}\index{term}` inside a `definition`, in its owner's chapter. Everyone else uses it, in the owner's wording, with a prose pointer. Ties go to the lower book number. Owned by the main session; agents read this file and never edit it. The rulings below are binding, and each book's own map is `sources/<slug>/DEFINITIONS.md`.

## Rulings at the sync

The nine definition maps hold 1,499 terms, and every term claimed in a Phase A report is granted as claimed unless ruled here.

| Term(s) | Owner | The others |
|---|---|---|
| Vector-Jacobian product | B1.13 | B3.4 teaches it, without the pair |
| Noise floor | B1.26 | B5 calls its own thing the accept rule |
| Markov chain, residual, effective sample size | B1 | B2 yielded; B2 keeps *learner bias* and *learner variance* |
| Poisson process | B1.17 | B8.14's problem uses it |
| Additive smoothing, cosine similarity | B1 | B5 yields |
| Early stopping | B2.15 | B3.13 keeps the practice for networks, without the pair |
| Huber loss | B2.6 | B3.8 |
| Explained variance | B2.20 | B4.13 |
| Hoeffding's inequality | B2.28 | B1.20 stops at Chebyshev; B4.1 recalls |
| Data leakage and its kinds | B2.10 | B5 ch. 7 keeps `leak` |
| Distribution shift | B2.27 | B15 ch. 7 keeps covariate, label and concept shift |
| Perplexity | B5.1 | B2.20 indexes `perplexity (t-SNE)` |
| Generative classifier, discriminative classifier | B2.23 | *generative model* stays for B12 ch. 1 |
| Transformer, feed-forward layer, encoder and decoder layer | B3.20 | B5 yields |
| Transformer block, GPT, pre- and post-normalisation | B5.8, 13 | B3 recalls |
| Position embeddings, sinusoidal and rotary | B5.9 | B3.20 recalls; the pilot says ch. 9 owns position |
| Attention, query, key, value, multi-head, cross-attention, padding mask | B3.19 | B5 ch. 7 keeps the causal mask |
| Linear probe | B3.24 | B17 ch. 2 owns probes on activations |
| PPO, TRPO, GAE, policy gradient, importance ratio, clipped objective | B4 | B9.8 owns token action, response mask, reference policy |
| Learned reward function, pairwise preference likelihood | B4.15 | B9.7 owns *reward model*; B9.6 *RLHF*; B9.10 *reward hacking*, *Goodhart's law* |
| Self-play | B4.17 | B9.21 recalls and owns *curriculum learning* |
| Reparameterisation trick, model predictive control, Nash equilibrium, ablation study | B4 | Books 11, 12, 14 recall |
| Checkpoint, gradient accumulation, effective batch size, contamination, model card, synthetic data, shard | B6 | Books 5, 8, 9, 11 recall |
| **Fingerprint, bit-identical, atomic replacement, complete training state** | **B6.13** | **Moved from pilot B8.14**: the reader meets ch. 13 first, and ties go to the lower book. Book 8's first writing stint replaces those four pairs with recalls in the pilot, then reruns its gates. *Young's interval* stays in B8.14 |
| Collective, all-reduce, broadcast, all-gather, ring, latency-bandwidth model | B8.2 | Book 7 ch. 22 will recall them |
| Tail latency, Little's law, exponential backoff, rollback | B8 | B10 gives each a one-sentence recall, as its reading path skips Book 8; B10 uses *version rollback* |
| Canary rollout, rolling update, blue-green, version skew; constrained decoding; prompt caching; SLO, error budget, load shedding, circuit breaker; KV cache; quantisation, pruning; cost per token | B10 | Books 7, 13, 15, 16, 18 recall. B8.20 uses SLO without the pair |
| Knowledge distillation, teacher, student, soft target | B9.27 | B10 recalls |
| Tool call, trajectory dataset | B9.26 | B16 recalls |
| **Backpressure** | B9.20 | B10.19 recalls (the one exact clash across the nine maps) |
| Arithmetic intensity, FLOP, resource accounting | B5.12 | Book 7 ch. 5 recalls |
| Arithmetic coding | B5.25 | B1.24 uses code length only |
| Loss scaling | Book 7 | B6.12 prints ``the forgotten division'' |
| Maximal update parametrisation (muP) | B6.21 | Added 2026-11-07 (no owner in the outline; found by Book 3's writer). B3.29 names it in prose only |

A homograph to keep apart: B1.21's *bootstrap* (resampling) and B4.4's *bootstrapping* (learning from one's own estimates). Curate the links. A *kernel* has three senses across Books 2, 7 and 10, and *calibration* has two (B2.27 keeps the term; B10.3 says ``quantisation calibration'').

## Reserved for Book 7 (skipped for now)

Book 7 will own these, so no other book defines them. Use them with a short recall and a prose pointer by the outline's chapter number (`outline/llm-training.md`), and list the pointer in your `PROGRESS.md`.

| Terms | Book 7 chapter |
|---|---|
| memory hierarchy, cache line, SIMD, vectorisation (as hardware) | 2 |
| GPU, GPU core, GPU memory, command queue | 3 |
| TPU, systolic array, accelerator | 4 |
| memory wall, memory bandwidth, roofline plot | 5 |
| float16, bfloat16, mixed precision, loss scaling | 6 |
| sampling profiler, tracing profiler, timeline | 8 |
| CUDA, Triton, FlashAttention | 9–11 |
| micro-kernel, blocking (cache), BLAS | 12 |
| tracing (of programs), computation capture, XLA, fusion | 15–16 |
| MLIR, lowering | 17 |
| rematerialisation | 18 |
| NVLink, RDMA, InfiniBand, RoCE | 21 |
| fat tree, network topology | 22 |
| NUMA, huge page, core pinning | 23 |
| performance model | 24 |

Book 5 ch. 12 owns *arithmetic intensity* and the resource-accounting terms, since it comes first; Book 7 ch. 5 recalls them.
