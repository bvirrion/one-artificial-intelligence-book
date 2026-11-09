# Books 19–21 — The interview books

Questions first, with long linked answers at the back and no lessons, as in One Quant Books 18–20. New questions only: no leaked questions, and an originality test against Books 1–18 and against the harvest of public questions. Fresh expert readers check every answer before a book closes. Claims about interview formats go through the ledger, and no lab's process is stated without a public source.

Reports of interviews are third-party and they conflict on rounds and order, so these books train topics, not a particular sequence (see `../sources/COVERAGE_AUDIT.md`).

A count of 0 is a chapter of text with no questions. Pages are all-in; question counts are targets.

## interviews-1

One Artificial Intelligence Book 19, Interviews I: Fundamentals. About 320 pp. Parts: Getting ready (1), Mathematics (2-7), Classical ML (8-12), Deep learning (13-21), RL (22-24), Generative and vision (25-26), Applied and data science (27-28), Timed tests (29-30).

| No. | Slug | Questions | Pages | Brief |
|---|---|---|---|---|
| 1 | how-to-train | 0 | 8 | Text: what the interviews test by role, the formats publicly reported, how to train with these three books. Facts through the ledger |
| 2 | linear-algebra | 30 | 12 | Rank, eigenvalues, SVD, conditioning, shape reasoning |
| 3 | calculus-and-matrix-calculus | 25 | 11 | Chain rule, Jacobians, deriving gradients by hand, gradient checks |
| 4 | probability | 35 | 13 | Conditioning, expectations, Gaussians, estimation by reasoning |
| 5 | statistics | 30 | 12 | Estimators, intervals, tests, power, multiple comparisons, bootstrap |
| 6 | information-theory | 20 | 10 | Entropy, cross-entropy, KL, mutual information, compression bounds |
| 7 | optimisation | 25 | 11 | Convexity, conditioning, SGD noise, Lagrange multipliers, learning-rate reasoning |
| 8 | supervised-basics | 30 | 12 | Bias-variance, regularisation, metrics, cross-validation |
| 9 | leakage-and-evaluation | 20 | 10 | Spot the leak, read the suspicious result, split the data |
| 10 | trees-and-ensembles | 25 | 11 | Splits, forests, boosting, XGBoost, importances, SHAP |
| 11 | unsupervised | 20 | 10 | Clustering, PCA, EM, graphical models |
| 12 | bayesian-and-calibration | 20 | 10 | Posteriors, uncertainty, calibration |
| 13 | backprop-and-autodiff | 25 | 11 | Backward passes by hand, autodiff mechanics, in-place traps |
| 14 | initialisation-and-normalisation | 25 | 11 | Signal scale, batch norm against layer norm, train/eval faults |
| 15 | optimisers-and-schedules | 25 | 11 | Momentum, Adam against AdamW, warmup, batch size |
| 16 | regularisation | 15 | 8 | Dropout, augmentation, smoothing, early stopping |
| 17 | cnns-and-rnns | 20 | 10 | Receptive fields, residuals, gradients through time |
| 18 | attention | 30 | 13 | Attention from first principles, costs, shapes |
| 19 | self-supervised | 15 | 8 | Contrastive losses, collapse, masking |
| 20 | why-it-works | 15 | 9 | Double descent, implicit bias, neural tangent kernel |
| 21 | debugging-by-symptom | 30 | 13 | Read a curve or output and name the most likely fault |
| 22 | tabular-rl | 20 | 10 | Bellman equations, TD, Q-learning, exploration |
| 23 | deep-rl | 25 | 11 | Policy gradients, actor-critic, PPO details, offline RL |
| 24 | planning-and-imitation | 15 | 8 | MCTS, AlphaZero, cloning, model-based methods |
| 25 | generative-models | 25 | 12 | VAE, GAN, diffusion, flow matching, guidance |
| 26 | vision-and-audio | 15 | 9 | Detection, ViT, CLIP, spectrograms, vocoders |
| 27 | experiments-and-causal | 25 | 11 | A/B tests, peeking, causal reasoning |
| 28 | recommendation-and-ranking | 20 | 10 | Retrieval, ranking, bias, feedback loops |
| 29 | timed-test-1 | 15 | 12 | Mixed fundamentals under time, 60 minutes |
| 30 | timed-test-2 | 15 | 12 | Mixed fundamentals under time, 60 minutes |

## interviews-2

One Artificial Intelligence Book 20, Interviews II: LLMs, Systems and Research. About 340 pp. Parts: LLM depth (1-11), Scaled systems (12-15), ML system design (16-20), Research (21-23), Behaviour and fit (24-25).

| No. | Slug | Questions | Pages | Brief |
|---|---|---|---|---|
| 1 | tokenisers-and-embeddings | 20 | 10 | BPE, tokeniser bugs, embeddings, retrieval |
| 2 | transformer-depth | 40 | 16 | Causal masks, positions, normalisation, parameter and memory counts |
| 3 | modern-architectures | 25 | 12 | GQA, MoE, long context, alternatives to attention |
| 4 | pretraining-data | 25 | 12 | Filtering, deduplication, mixes, contamination |
| 5 | scaling-laws | 20 | 10 | Fitting, compute-optimal choices, extrapolation |
| 6 | training-runs | 30 | 14 | Read loss and gradient charts, spikes, resume bugs |
| 7 | post-training | 35 | 15 | RLHF, reward models, DPO, constitutional methods, sycophancy |
| 8 | reasoning-and-rl-for-llms | 30 | 14 | Verifiable rewards, RL environments, reward exploitation |
| 9 | evaluation | 35 | 15 | Benchmarks, grading, contamination, comparing two models |
| 10 | interpretability-and-alignment | 30 | 14 | Probes, patching, SAEs, oversight, monitoring |
| 11 | safeguards-and-security | 25 | 12 | Jailbreaks, prompt injection, poisoning, privacy; no hazardous content |
| 12 | hardware-and-kernels | 30 | 14 | Rooflines, GPU limits, FlashAttention, mixed precision |
| 13 | distributed-training | 30 | 14 | Collectives, sharding, failures, checkpoints |
| 14 | inference | 35 | 15 | KV cache, batching, quantisation, speculative decoding, cost |
| 15 | back-of-envelope | 25 | 12 | Estimate memory, step time, run cost and serving cost |
| 16 | design-method | 0 | 8 | Text: how to run a design conversation |
| 17 | design-llm-systems | 12 | 18 | Long worked prompts: a training pipeline, a serving fleet, an eval platform |
| 18 | design-applied-systems | 12 | 18 | Long worked prompts: RAG, agents, customer deployments |
| 19 | design-classic-ml | 12 | 18 | Long worked prompts: recommendation, search, ads, moderation |
| 20 | design-multimodal | 8 | 12 | Long worked prompts: voice, image and video products |
| 21 | paper-discussion | 20 | 18 | How to read and defend a paper, with original short papers invented for practice, so no real paper's answer is recycled |
| 22 | project-deep-dive | 25 | 14 | Questions an interviewer asks about your own work; how to prepare from this series' projects |
| 23 | research-judgement | 25 | 14 | Choose the next experiment, interpret a strange result, kill or continue |
| 24 | behaviour-and-collaboration | 25 | 12 | Disagreement, failure, ownership: how to answer truthfully, with no scripted stories |
| 25 | safety-and-mission-views | 15 | 8 | Know the debates and state your own view; never a position to imitate |

## interviews-3

One Artificial Intelligence Book 21, Interviews III: Implement and Debug. About 380 pp. Every answer is run as tested code. Reported lab interviews lean on practical implementation and on debugging, so this book centres on those, with general algorithms as a shorter part.

| No. | Slug | Questions | Pages | Brief |
|---|---|---|---|---|
| 1 | how-to-practise | 0 | 8 | Text: working in a live coding environment, testing as you go, talking while you code |
| 2 | implement-classical-ml | 40 | 40 | k-means, logistic regression, a decision tree, naive Bayes, from a blank file |
| 3 | implement-deep-learning | 40 | 45 | Autodiff, an MLP, optimisers, norms, attention, in NumPy, PyTorch or JAX |
| 4 | implement-llm-parts | 50 | 55 | BPE, causal attention, KV cache, samplers, a training loop, a DPO loss |
| 5 | implement-rl-and-generative | 30 | 40 | Q-learning, PPO's loss, DDPM training, classifier-free guidance |
| 6 | debug-ml-code | 60 | 60 | Broken transformers, leaks and silent training bugs; find and fix with tests |
| 7 | distributed-and-systems-coding | 40 | 45 | `all_gather`, data sharding, checkpoint state, key-value serialisation, rate limiters, concurrency in Python, C++ and Rust |
| 8 | performance-coding | 30 | 35 | Vectorise, profile, reduce memory; a Triton kernel; a fast serving loop |
| 9 | algorithms | 60 | 50 | General algorithms and data structures at the level these interviews report, in new problems |
