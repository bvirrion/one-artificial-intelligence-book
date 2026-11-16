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

## Rulings at the sync of Books 11, 16, 17, 18 and 19 (2026-11-13)

Every term claimed in the five Phase A maps is granted as claimed unless it is ruled here. Ties go to the lower book.

| Term(s) | Owner | The others |
|---|---|---|
| Hypothesis test, p-value, power, minimum detectable effect, paired test, McNemar, multiple comparisons, FWER, Holm, FDR, clustered standard error | B11.2 | B15 ch. 22 keeps the A/B test, peeking and sample-ratio mismatch, and recalls power. B16 and B18 recall |
| pass@k, BLEU, token F1 | B11.3 | B5 and B9 used pass@k undefined; pass^k goes to B11.11 |
| Benchmark, item response theory, saturation; contamination tests (ordering, completion, perturbed twin, dynamic benchmark) | B11.4, 5 | B6.8 keeps *contamination*, *eval overlap*, *canary string* |
| Model grader, rubric, pairwise grading, grader biases, grader audit | B11.7 | B9 keeps *grader* and raters; B16 writes *model grader*, not ``model-graded evaluation'' |
| Golden set, regression suite, slice | B11.9 | Distinct from B8's *golden output* and B10's *golden vector* |
| Sandbagging, evaluation awareness, capability elicitation, adaptive overfitting, reusable holdout | B11.13 | B17.12 keeps *situational awareness*; B18.14 recalls and owns *capability decomposition*, *elicitation gap*, *proxy task*, *uplift study* |
| Confounder | B11.20 | B15 ch. 23 keeps the causal-inference toolkit |
| Reproduction, replication, equivalence margin, TOST | B11.24 | |
| AI research agent, evaluator tampering | B11.27 | B17.16 keeps automated alignment research; B17.11 keeps *reward tampering* |
| Emergent ability | B19.3 | B11 discusses the metric critique (Schaeffer 2023) without the pair |
| Top-k error | B19.2 | B11.3 recalls |
| BM25, hybrid retrieval, MRR, nDCG | B15 ch. 18 (unwritten, reserved) | B16 recalls them in a sentence and implements BM25 without the pair; B16.7 owns *rank fusion* |
| Two-stage retrieval, query rewriting, multi-query retrieval | B16.8 | *Reranker* stays B5.22 |
| Tool schema, tool description, tool registry, actionable error, tool selection | B16.14 | *Tool call* stays B9.26 |
| Structured output, output schema, schema validation, repair loop, semantic check | B16.4 | *Constrained decoding* stays B10.7 |
| Trust boundary | B16.15 | B18.1 and B18.4 recall |
| Sandbox, least privilege, permission policy, approval gate, approval fatigue, capability probe | B16.20 | B18 recalls; attacks stay in B18 |
| Prompt injection, threat model, untrusted content | B18.4, 1 | B16 points forward |
| Stop condition, agent loop, transcript, step budget | B16 | *Agent* stays B4.2; *stopping rule* stays B6.23 |
| Proxy metric, impact metric | B16.27 | |
| Applied AI engineer, forward-deployed engineer | B19.21 | B16.26 uses them with a pointer |
| Backdoor, trigger, payload, blind audit | B17.9 | B18.9 recalls |
| Data poisoning, poison count, clean-label poisoning, spectral signature, trigger search | B18.9 | B6's *poison batch* is another sense; curate the links |
| Activation probe, control task, selectivity, directional ablation, activation steering, linear representation | B17.2 | *Linear probe* stays B3.24 |
| Zero, mean and resample ablation (of activations) | B17 | *Ablation study* stays B4.8; recipe ablations B11.20 |
| Chain-of-thought monitor, monitorability, obfuscation (of reasoning), faithful chain of thought | B17.13 | B18.6's abuse monitoring and B15 ch. 8's production monitoring are other senses |
| Acceptable-use policy | B18.6 | B19.6 recalls (lower book) |
| Safety classifier | B18.2 | B9.25's prompt gate was not a defined term |
| System card, third-party evaluation, AI safety institute, voluntary commitment | B19.16 | B18.13 owns *frontier safety framework* and recalls these |
| Right to erasure | B19.15 | B18.11–12 recall |
| Open-weight model, staged release | B19.6 | B18.10 recalls |
| Capital expenditure, useful life, total cost of ownership, remaining performance obligation, final-run cost, programme cost | B19.7, 11 | Book 7 ch. 27 will recall them |
| Foundry, advanced packaging, Herfindahl–Hirschman index, export control | B19.8 | |
| Perceptron (single-layer), expert system, forward chaining, AI winter, common task framework | B19.1, 2 | Books 2 and 3 do not define them |
| Portfolio project, public record | B19.22 | B11.28 recalls |

Homographs to curate: *feature* (B2.5) against *feature (of a representation)* (B17); *probe* in B9 (reward-model, triage) and B10 (probe prompt) against B17's *activation probe*; *untrusted content* (B18) against *untrusted model* (B17); *canary* has three senses, so B18 writes *planted secret*.

### Reserved for unwritten books (added 2026-11-13)

| Terms | Book and chapter |
|---|---|
| PUE, data-centre power | Book 7 ch. 26 |
| cost per run (hardware view) | Book 7 ch. 27 |
| FID, measuring image models | Book 12 ch. 24 |
| watermarking, provenance | Book 13 ch. 26 |
| vision-language model | Book 13 ch. 22 (moved from ch. 28 at the 2026-11-14 sync; the project of ch. 28 builds on it) |
| saliency map, model-randomisation sanity check | Book 14 ch. 5 |
| covariate, label and concept shift | Book 15 ch. 7 |
| production monitoring | Book 15 ch. 8 (*label delay* moved to ch. 4 at the 2026-11-14 sync) |
| BM25, hybrid retrieval, MRR | Book 15 ch. 18 (*DCG*, *nDCG* moved to ch. 16 at the 2026-11-14 sync) |
| A/B test, peeking, sample-ratio mismatch | Book 15 ch. 22 |
| difference-in-differences, causal-inference toolkit | Book 15 ch. 23 |

## Rulings at the sync of Books 12, 13, 14, 15 and 20 (2026-11-14)

Each book's own map is `sources/<slug>/DEFINITIONS.md` (Books 12–15; Book 20 defines nothing). Across the four maps, 729 terms, the only exact clash was *U-Net*. The rulings:

| Terms | Owner | Others |
|---|---|---|
| U-Net | B12.20 | B14.3 recalls it in two sentences with a prose pointer (lower book, first in series order) |
| Patch embedding | B12.20 | B13.20 keeps *vision transformer*, *class token*, *tubelet embedding*, *inductive bias*; B14 recalls B12 (its brief's pointer to B13 is wrong) |
| Transposed convolution, checkerboard artefact | B12.7 | B3.23 used them without a definition; B14.3 recalls |
| Vector quantisation, codebook, commitment loss, straight-through estimator, codebook collapse, dead code | B12.4 | B13.18 owns *residual vector quantisation*, *neural audio codec* |
| Feature-matching loss | B12.8 | B13.10 recalls |
| Exposure bias | B12.2 (no written book defines or names it) | B13 recalls |
| Feature extractor (of a metric), FID | B12.24 | B13.5 recalls it and owns *Fréchet video distance*; B12 ch. 14–23 use a Fréchet distance on our features with a forward pointer |
| Energy-based model, partition function, Langevin dynamics | B12.9–10 | B14 recalls or qualifies its physics senses |
| Text encoder, classifier-free guidance, conditional generative model | B12.21 | B13 recalls |
| Discrete, absorbing-state, uniform-noise and masked diffusion | B12.17 | B5.23 named them in prose only |
| Amortised inference, amortisation gap | B12.3 | B2.25 keeps *variational inference*; B4.12 keeps the *reparameterisation trick* |
| Signal-to-noise ratio | qualified in both: B12.12 *(of a diffusion step)*, B13.7 *(of a signal)* | curate the links on the base name |
| Resampling | qualified in both: B12.23 *(in inpainting)*, B13.7 *(of a signal)* | |
| Precision, recall (of a generative model) | B12.24 | B2.9 keeps the classifier sense; curate |
| DFT, FFT, STFT, spectrogram, window function, Nyquist frequency, aliasing, sampling theorem | B13.7–9 | B14.29 writes *spectral window (of a sampling schedule)* |
| Optical flow, brightness constancy | B13.1 | B14.4 recalls |
| Vision-language model, image token, vision encoder | B13.22 | B13.28 builds the project on them; every printed pointer to ch. 28 stays true |
| Watermark (of generated content), content provenance, weight watermark | B13.26 | B6 keeps *fingerprint* and *data provenance* |
| Dual encoder | B13.21 | B15.15 owns *two-tower model* and says once that it is a dual encoder used for retrieval |
| Latency budget | qualified: B13.17 *(of a voice turn)*; B15.27 plain | |
| Saliency map, model-randomisation sanity check, and the attribution methods of ch. 5 | B14.5 | B17 recalls |
| Equivariance, invariance, symmetry group (general) | B14.23 | B3 keeps translation and permutation equivariance; the linker prefers the longer match |
| PSNR, Hungarian algorithm, Kalman filter, specificity | B14.9, 2, 15, 27 | |
| World model, latent dynamics model, imagined rollout, latent planning | B14.20 | B4.18 keeps *dynamics model*, *value-equivalent model*, *model predictive control* |
| MPC side: constraints, QP, terminal cost, recursive feasibility, direct shooting and collocation, iLQR, warm start | B14.14 | B4.18 owns MPC and *random shooting* |
| Diffusion policy, action chunking, multimodal action distribution | B14.17 | B4.14 keeps behavioural cloning and compounding error |
| Persistence forecast, lead time | B14.26 | B15.24 owns *naive forecast*, *forecast horizon*; each says once that they are the same rule under the field's name |
| Label from process | B14.27 | B15.8's *proxy label* is a different notion; keep both |
| Position bias (of clicks) | B15.16 | B11.7 keeps the grader sense; curate the links |
| Cold-start problem | B15.14 | B10.14 keeps *cold start* (serving) |
| Implicit feedback | B11.10 | B15.14 recalls |
| Label delay | B15.4 | B15.8 recalls |
| DCG, nDCG | B15.16 | MRR, BM25, hybrid retrieval stay B15.18 |
| Matrix factorisation, ALS, logQ correction, propensity, CUPED, interleaving, tf-idf, auctions (first-price, second-price, GSP), feature store, as-of join, shadow deployment, model registry, time-based split, fairness metrics | B15 | free in the harvest |

