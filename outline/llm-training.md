# Books 5–8 — Language Models, Pretraining, Hardware, Distributed Training

Pages are all-in (chapter + its share of solutions). Each book adds ~20 pages of front and back matter. Bracketed numbers are planned paper files. Each part closes with a project chapter. A project marked GPU tier needs a rented GPU for its reference run and has a small CPU version.

---

## One Artificial Intelligence Book 5 — Language Models (~451 pp)

The running project starts here: its tokeniser, model and corpus are fixed in this book.

**Part I — Text as data**

1. **From n-grams to language models** (15 pp) — Counting, smoothing, perplexity, and what the simplest model already does.
2. **Word vectors** (15 pp) — Co-occurrence, word2vec, and analogies that work less often than advertised. [2]
3. **Tokenisers** (16 pp) — BPE from scratch, tokens against characters, how tokenisation bugs reach the model. [1]
4. **Many languages and scripts** (15 pp) — Unicode, normalisation, tokeniser fairness across languages, measured on the eight-language corpus.
5. **Embeddings and vector search** (16 pp) — This book owns retrieval: embedding text, exact search, approximate nearest neighbours and what recall costs. [1]
6. **Project: tokeniser and baseline** (20 pp) — Train a tokeniser on the One Course corpus and set the n-gram score every later model must beat.

**Part II — GPT from scratch**

7. **Causal self-attention** (18 pp) — Pilot chapter: self-attention on one sentence, the causal mask, and removing the mask to get an excellent loss from a useless model. [1]
8. **The transformer block** (16 pp) — Pre-norm, residuals and the feed-forward layer, added one at a time. [1]
9. **Position** (15 pp) — Learned and sinusoidal embeddings, RoPE, and a model with position removed. [1]
10. **Training the first GPT** (16 pp) — Batching, shifted targets, loss, and the bug of predicting the current token.
11. **Sampling** (15 pp) — Greedy, temperature, top-k, top-p, and repetition. [1]
12. **Resource accounting** (15 pp) — Counting parameters, FLOPs, memory and arithmetic intensity before you run anything.
13. **Project: GPT from scratch** (20 pp) — The complete model of the running project, trained on a laptop, with every part tested.

**Part III — Modern architectures**

14. **Norms and activations** (15 pp) — RMSNorm, gated units, weight tying, measured one change at a time. [1]
15. **Choosing hyperparameters** (15 pp) — Depth, width, heads and vocabulary; the regularities across published models.
16. **Cheaper attention** (15 pp) — Multi-query and grouped-query attention, sliding windows. [2]
17. **Attention alternatives** (16 pp) — State-space and recurrent models, hybrids, and where each loses. [2]
18. **Mixture of experts** (16 pp) — Routing, load balancing, why training is harder than the idea. [2]
19. **Reading an open model** (15 pp) — Go from a published config and code to its design decisions, then to a parameter count that matches.
20. **Project: modernise your GPT** (20 pp) — Add the modern parts one by one, keeping only those that earn their cost on your data.

**Part IV — Beyond the plain language model**

21. **Long context** (16 pp) — What grows with length, sparse and compressed attention, position limits. [2]
22. **Encoder models** (15 pp) — Masked language models and their uses today. [1]
23. **Non-autoregressive language models** (15 pp) — Diffusion and other parallel decoders for text, and what they trade. [1]
24. **Chat templates and special tokens** (15 pp) — How roles, tools and stops become tokens; template bugs that silently damage a model.
25. **Perplexity and what it hides** (15 pp) — Language modelling as compression, why the same score can mean different models.
26. **Modelling code and mathematics** (15 pp) — What changes when the text must be exact. [1]
27. **Hallucination and what a model knows** (16 pp) — Finding facts in the outputs, confidence against truth, knowledge and its cutoffs. [2]
28. **Project: a long-document model** (20 pp) — Compare architectures on recall over long documents from the corpus.

---

## One Artificial Intelligence Book 6 — Pretraining (~418 pp)

**Part I — Data**

1. **Anatomy of a pretraining run** (15 pp) — The stages, their budgets, and which ones fail most; recorded from a real small run.
2. **Where training text comes from** (15 pp) — Web crawls, books, code, licences and what each one brings. [2]
3. **Extracting clean text** (15 pp) — HTML, PDFs, boilerplate; extraction bugs that show up months later in the model.
4. **Filtering and quality** (16 pp) — Language, quality classifiers, toxicity; what filters remove that you wanted. [2]
5. **Deduplication** (16 pp) — Exact and near duplicates, MinHash and LSH at scale, what duplicates do to memorisation. [1]
6. **Mixing, shards and streams** (15 pp) — Domain mixtures, shuffling at scale, a sampling bug visible only in late epochs. [1]
7. **Synthetic data for pretraining** (15 pp) — When generated text helps, and how to measure it instead of assuming. [2]
8. **Privacy and contamination in the corpus** (15 pp) — Finding personal data and eval leakage before training. [1]
9. **Project: from raw crawl to training data** (20 pp) — Turn a public crawl sample into shards with a full filter, deduplication and mix report.

**Part II — The run**

10. **Initialisation and weight decay for language models** (15 pp) — What changes at depth, and what to exclude from decay. [1]
11. **Optimisers and schedules in practice** (15 pp) — Recalling Book 3: what large language-model runs commonly use and how to test a change. [1]
12. **Clipping, accumulation and batch size** (15 pp) — Effective batch size, clipping interactions, a loss-scale bug.
13. **Checkpoints and determinism** (16 pp) — What must be saved, restart tests, and a resume that silently changes the data order.
14. **Reading a training run** (18 pp) — Loss, gradient norms, activations, per-domain losses; learning what healthy looks like from your own runs.
15. **When a run goes wrong** (18 pp) — Spikes, NaNs, divergence, stalls: each staged, then diagnosed from its charts alone.
16. **Evaluating during training** (15 pp) — Cheap signals, held-out domains, and how far to trust them.
17. **Project: a reproducible training run** (20 pp) — The running project's full run: logged, resumable, with a model card and a rerun that matches.

**Part III — Scaling**

18. **Scaling laws** (16 pp) — Loss against parameters and data; the power laws and their limits. [2]
19. **Compute-optimal training** (16 pp) — Balancing model size and tokens for a fixed budget. [2]
20. **Fitting a scaling law** (16 pp) — Design the small runs, fit, and quantify the uncertainty.
21. **From small to large** (15 pp) — What transfers from small experiments, what does not, and how to check. [1]
22. **Data size and data quality** (15 pp) — Their effects measured separately on your corpus. [1]
23. **Diminishing returns** (15 pp) — Reading the curve to decide when to stop scaling and what to change instead. [1]
24. **Planning a large run** (16 pp) — Capacity, budget, risk, and the decisions to freeze early.
25. **What public logbooks teach** (15 pp) — Reading published records of large runs; what they got wrong and fixed. [2]
26. **Project: predict a bigger run** (20 pp) — Fit a law on small runs, predict a larger one, then run it and score the prediction.

---

## One Artificial Intelligence Book 7 — Hardware, Kernels and Compilers (~453 pp)

**Part I — The machine**

1. **What a training step costs** (15 pp) — Profile one step and attribute every millisecond.
2. **CPUs, caches and SIMD** (16 pp) — Memory hierarchy measured with loop order and vectorisation.
3. **GPU architecture** (16 pp) — Cores, memory, scheduling, and why a GPU is fast at some work and not other work.
4. **TPUs and other accelerators** (15 pp) — Systolic arrays and alternatives, what the design assumes, in `dated` boxes for current parts. [1]
5. **Memory bandwidth and arithmetic intensity** (15 pp) — The memory wall, roofline plots, predicting a kernel's limit.
6. **Number formats and mixed precision** (16 pp) — float16, bfloat16, loss scaling, and an overflow that looks like a learning problem. [1]
7. **Project: speed up a training step and prove it** (20 pp) — Find the bottleneck, fix it, and measure before and after honestly.

**Part II — Profiling and kernels**

8. **Profilers** (15 pp) — Sampling and tracing, GPU timelines, and common ways to mislead yourself.
9. **CUDA basics** (16 pp) — Your first kernels, memory transfers, synchronisation. GPU tier.
10. **Triton** (16 pp) — Writing GPU kernels in Python, with the compiler doing the batching. GPU tier.
11. **FlashAttention** (18 pp) — The algorithm, why tiling saves memory traffic, the kernel. GPU tier. [2]
12. **Matrix-multiply kernels** (16 pp) — Blocking, micro-kernels, BLAS-level thinking on the CPU you own.
13. **Quantised and sparse operations** (15 pp) — What changes in a kernel when the numbers shrink or vanish; deployment methods stay in Book 10.
14. **Project: a fast attention kernel** (20 pp) — A Triton FlashAttention kernel, benchmarked against the default. GPU tier.

**Part III — Compilers**

15. **Graphs and tracing** (15 pp) — How frameworks capture programs, and the Python that breaks tracing.
16. **XLA and JAX** (16 pp) — Reading what the compiler did, fusion, recompilation traps. [1]
17. **MLIR and lowering** (15 pp) — Levels of representation, down to accelerator code. [1]
18. **Scheduling and memory allocation** (15 pp) — Ordering operations to fit in memory, rematerialisation.
19. **Inside an ML framework** (16 pp) — Dispatch, operator registries, the eager and compiled paths.
20. **Project: a tiny tensor compiler** (20 pp) — From a small graph language to fused loops, measured against the naive interpreter.

**Part IV — Systems around the chip**

21. **Interconnects** (16 pp) — NVLink-style links, RDMA, InfiniBand and RoCE, taught with a network simulator and `dated` boxes.
22. **Topology and collective cost** (15 pp) — Rings, trees and fat trees; predicting the cost of a collective. [1]
23. **Linux for accelerators** (15 pp) — NUMA, drivers, huge pages, pinning, and the kernel settings that show up in training speed.
24. **Performance modelling** (16 pp) — Modelling hardware you do not have well enough to choose between designs. [1]
25. **Chip design for ML engineers** (15 pp) — From RTL to silicon at a level for working with hardware teams, and where ML helps design. [2]
26. **Data centres and power** (15 pp) — Power, cooling and siting as limits on training, using public figures in `dated` boxes.
27. **Cost per run and per token** (15 pp) — A public-data cost model for both.
28. **Project: a performance model** (20 pp) — Predict step time on an accelerator you cannot run, then check against published benchmarks.

---

## One Artificial Intelligence Book 8 — Distributed Training (~420 pp)

Distributed logic runs across CPU processes on a laptop. Scaling numbers come from rented time, or from cited public records marked as not reproduced.

**Part I — Parallel training**

1. **Why parallel training is hard** (15 pp) — Amdahl's law applied to a real step, and the communication you did not plan for.
2. **Collectives from scratch** (16 pp) — `all_gather`, `all_reduce` and `broadcast` over sockets; ring and tree algorithms.
3. **Data parallelism** (16 pp) — DDP and what it does at each step.
4. **Sharding the model** (18 pp) — FSDP, tensor parallelism, activation checkpointing. [2]
5. **Sharding in JAX** (15 pp) — Meshes, named shardings, and the same model mapped two ways.
6. **Keeping workers consistent** (16 pp) — Seeds, samplers, buffers; a desynchronisation that trains and is wrong.
7. **Project: DDP from scratch** (20 pp) — Distributed training over your own collectives on CPU processes, verified against one process.

**Part II — Scale**

8. **Large batches and learning rates** (15 pp) — Linear scaling, where it breaks, how to test it. [2]
9. **Reducing communication** (15 pp) — Accumulation, gradient compression, asynchronous methods and what they cost. [2]
10. **Data loading at scale** (15 pp) — Shard assignment, stalls, streaming and caching.
11. **Storage** (15 pp) — Object stores and parallel file systems, read patterns, the storage bill.
12. **Distributed checkpoints** (16 pp) — Sharded saving, atomicity, resharding on restart.
13. **Elastic and fault-tolerant training** (16 pp) — Losing a worker, restart policies, and designing for failure.
14. **Project: a fault-tolerant trainer** (20 pp) — Kill workers on a schedule and prove the final model matches an unbroken run.

**Part III — The cluster**

15. **Slurm** (15 pp) — Queues, allocations, and job scripts that behave.
16. **Kubernetes for training** (15 pp) — Pods, gangs, and what it adds and costs for ML.
17. **Scheduling a shared cluster** (15 pp) — Priorities, preemption, fragmentation, utilisation numbers that mislead.
18. **Failure modes at scale** (16 pp) — Stragglers, flaky links, silent data corruption; finding the one bad machine. [2]
19. **Observability** (15 pp) — Metrics, logs and traces for a thousand workers.
20. **Keeping a large run healthy** (16 pp) — Runbooks, alerts, and time-sensitive decisions during a run.
21. **Project: a cluster simulator** (20 pp) — Simulate failures across a virtual cluster and compare checkpoint policies by lost compute.

**Part IV — Research infrastructure**

22. **Experiment tracking** (15 pp) — Recording what ran so a result can be found and trusted later.
23. **Configs and reproducibility** (15 pp) — Environments, lockfiles, data versions, and an unreproducible result traced to its cause.
24. **Testing ML code** (15 pp) — Unit tests for model code, invariants, and CI that fits ML.
25. **Many clusters, many teams** (15 pp) — Multi-cluster runs, shared code, research productivity tooling.
26. **Project: a small research platform** (20 pp) — Launch, track and compare runs in the running project from one tool.
