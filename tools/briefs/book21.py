"""Phase A briefs of One Artificial Intelligence Book 21, Interviews II: LLMs, Systems and Research. Read by
tools/make_briefs.py.

An interview book: questions first, long linked answers at the back, no lessons and no definitions (rules:
sources/INTERVIEW_BOOKS.md, which defers to ../one-quant-book/sources/INTERVIEW_BOOKS.md; run file
sources/BATCH_BOOKS_7_21-22.md). So the usual fields mean what they meant for Book 20 (tools/briefs/book20.py):

  kind      "questions: N, P pp" (or "text, P pp" for a chapter with no questions: ch. 16 here);
  hook      the draft of the chapter's ivtrains block (two or three lines: what the chapter trains);
  sections  the question families, with the number of questions each gets (they sum to N);
  defines   always empty: this book defines nothing (no \\emph{..}\\index{..} pair, no \\omterm);
  uses      the owner chapters the questions draw on (book.chapter, the outline's numbers); terms keep their
            owner's wording, and an answer may point to the owner in prose ("Book 10, chapter 2");
  arc       the star plan (1/2/3/4 stars), the tags most questions carry, and what the chapter must keep clear of:
            the lesson chapters' interviewq boxes (and their exercises and weekend problems, read by hand), and
            Book 20's questions on the same ground (listed by label);
  figures   schematics or charts planned (answers only, except where a stem shows a seeded-run chart or an invented
            paper, which a stem may \\cref as a figure);
  data      the seeded scripts under code/interviews-2/<NN>/python/ that back experimental answers;
  facts     external facts to verify through the ledger (a chapter with none has a ledger saying so);
  failures, papers, lab, problem: unused.

Everything here is a plan: what a script prints decides what an answer says, and every external fact is a lead until a
ledger row says otherwise. Nothing below was taken from a model's memory into print.

Tags (fixed by the sync of 2026-11-14): stars by target time ($\\star$ 2-3 min, $\\star\\star$ about 7,
$\\star\\star\\star$ about 10, $\\star\\star\\star\\star$ 15 or more), non-decreasing in a chapter; \\iqroles{} from
research, pretraining, post-training, inference, infra, evals, safety, applied, DS, MLE; \\iqfirm{} from frontier lab,
big tech, applied AI, data team, or `any` alone; \\iqlevel{} junior, experienced, or both.

Order of writing: ch. 1-11, then 13-25, then ch. 12 (hardware and kernels) last, once Book 7's terms are fixed and as
many of its chapters 1-14 as possible are written (run file, "Dependencies inside this run").

Split with Book 22 (proposed at Phase A): this book asks the candidate to reason, estimate, read a chart or a log,
design and defend; Book 22 asks them to write or fix code. A topic both books touch (KV cache, collectives, a Triton
kernel, a training bug) is asked here as a number, a diagnosis or a decision, never as "implement".
"""

SLUG = "interviews-2"
PFX = "iv2"
HEAD = "One Artificial Intelligence Book 21 --- Interviews II: LLMs, Systems and Research"

B20 = "Book 20 (interviews-1) "


def ch(num, slug, title, questions, pages, trains, families, uses, stars, tags, avoid, figures=(), runs=(),
       facts=("none expected: arithmetic and mechanisms derived and checked by the tests; ledger says so",)):
    if questions:
        assert sum(n for _, n in families) == questions, (slug, sum(n for _, n in families), questions)
        assert sum(stars) == questions, (slug, stars)
        kind = f"questions: {questions}, {pages} pp"
        sections = [f"{name} ({n})" for name, n in families]
        arc = ["stars " + "/".join(map(str, stars)), f"tags {tags}", "keep clear of " + avoid]
    else:
        kind = f"text, {pages} pp"
        sections = list(families)
        arc = [tags]
    return dict(slug=f"{num:02d}-{slug}", title=title, kind=kind, hook=trains, sections=sections, defines=[],
                uses=list(uses), arc=arc, figures=list(figures), data="; ".join(runs) or "none (exact answers)",
                facts=list(facts), questions=questions, pages=pages)


LLM = [
    ch(1, "tokenisers-and-embeddings", "Tokenisers and Embeddings", 20, 10,
       "Tokenisers and embeddings as numbers and as bugs: what a merge buys, what a vocabulary costs, how a "
       "tokenisation fault reaches the model, how scripts fare in a shared vocabulary, and what vector search "
       "trades for its speed.",
       [("Byte-pair encoding by hand and its costs: merges, vocabulary size against sequence length and "
         "embedding parameters", 5),
        ("Tokeniser bugs that reach the model: leading spaces, digit splitting and arithmetic, normalisation, "
         "special tokens and templates", 5),
        ("Many scripts in one vocabulary: tokens per byte, cost and context per language", 3),
        ("Embeddings: tied input and output, cosine geometry, anisotropy, rows that never trained", 3),
        ("Retrieval with embeddings: exact against approximate search, recall at k against cost, index memory", 4)],
       ["B5.2", "B5.3", "B5.4", "B5.5", "B5.24", "B5.14 (weight tying)", "B16.7", "B15.18"],
       (6, 8, 5, 1), "research, pretraining, applied, MLE, inference; any (a few frontier lab, applied AI)",
       "the interviewq boxes of B5.2-6 and B5.24 (and their exercises and weekend problems), B16.7-8; "
       + B20 + "ch. 6 q4 (perplexity conversions)",
       runs=("a byte-level BPE trained in the script on a fixed paragraph of our own text, merges and counts printed "
             "by the test", "exact and IVF-style approximate search on seeded vectors: recall at k against probes"),
       ),
    ch(2, "transformer-depth", "The Transformer in Depth", 40, 16,
       "The decoder-only transformer known to the number: the mask and the shifted target, positions, norms and the "
       "residual stream, whole-model parameter counts, the memory and FLOPs of a training step, and the output layer.",
       [("The causal mask and the shifted target: leaks, off-by-ones, what the loss reveals", 7),
        ("Positions: learned, sinusoidal and rotary; extrapolation; what a model without positions can compute", 6),
        ("Normalisation and the residual stream: pre- against post-norm, RMSNorm, growth along depth, the final norm",
         7),
        ("Parameter counts of whole models: embeddings, blocks, tied heads, gated feed-forward layers", 7),
        ("Memory and FLOPs of a training step: activations per token, the 6N rule, attention's share, "
         "recomputation", 7),
        ("The output layer: vocabulary-size costs, logit growth and z-loss, the softmax over a large vocabulary", 6)],
       ["B3.19", "B3.20", "B5.7", "B5.8", "B5.9", "B5.10", "B5.12", "B5.13", "B5.14", "B6.10"],
       (10, 16, 11, 3), "research, pretraining, MLE, inference; any, frontier lab",
       "the interviewq boxes of B3.19-20 and B5.7-14; " + B20 + "ch. 18, all 30 (shapes, head parameter counts, "
       "cache per token, rotary wavelengths, linear biases, padding side, the blockwise softmax merge, the triu "
       "offset) and ch. 14 (norms): go to whole models, the residual stream and the step's budget instead",
       figures=("a residual-stream norm against depth for pre- and post-norm, from a seeded run, if an answer "
                "needs it",),
       runs=("torch checks of every count against built modules (lab.accounting as a second route)",
             "seeded tiny models for the mask, shift and position questions, under 20 s")),
    ch(3, "modern-architectures", "Modern Architectures", 25, 12,
       "What changed since the first GPT, and what each change costs: shared key-value heads, windows, experts and "
       "their routers, long contexts, models with a fixed state instead of attention, and reading a published "
       "configuration.",
       [("Shared key-value heads and sliding windows: what they save and what they lose", 5),
        ("Mixture of experts: active against total parameters, routing, load balance, capacity and dropped tokens, "
         "expert parallelism", 7),
        ("Long context: what grows with length, position interpolation, retrieval tests, sparse and compressed "
         "attention", 5),
        ("Alternatives to attention: state-space and linear recurrent models, hybrids, what a fixed state cannot "
         "recall", 5),
        ("Reading a configuration: from its numbers to a parameter count and to the design decisions", 3)],
       ["B5.15", "B5.16", "B5.17", "B5.18", "B5.19", "B5.21", "B5.28", "B10.2"],
       (6, 10, 7, 2), "research, pretraining, inference; frontier lab, any",
       "the interviewq boxes of B5.14-23 and B5.28; " + B20 + "ch. 18 q12 (a grouped-head count), q17 "
       "(linearised attention FLOPs), q22 (linear biases), q27 (sliding window reach)",
       runs=("seeded routers for load balance and dropped tokens", "a linear recurrent toy that fails an "
             "associative-recall task attention solves, under 20 s"),
       facts=("a configuration quoted from a published open model: only with a ledger row to its config file; "
              "otherwise the stem gives the numbers as given",)),
    ch(4, "pretraining-data", "Pretraining Data", 25, 12,
       "The corpus as an engineering object: what each source brings, what quality filters remove, how "
       "near-duplicates are found and what they do, how a mix is weighted and repeated, and how contamination and "
       "personal data are caught.",
       [("Sources and extraction: what each source brings, extraction failures that surface late", 4),
        ("Filtering and quality classifiers: thresholds, what a filter removes that you wanted, a filter's bias", 6),
        ("Deduplication: exact and near-duplicate, MinHash and banding by the numbers, what duplicates do", 6),
        ("Mixtures, epochs and repetition: domain weights, upsampling a small source, the value of repeated data", 5),
        ("Contamination and privacy in the corpus: overlap tests, canary strings, personal data", 4)],
       ["B6.2", "B6.3", "B6.4", "B6.5", "B6.6", "B6.7", "B6.8", "B6.22", "B11.5"],
       (7, 10, 7, 1), "pretraining, research, evals, MLE; frontier lab, any",
       "the interviewq boxes of B6.1-9, B6.22 and B11.5; " + B20 + "ch. 9 (leakage) where a question is a "
       "split leak rather than a corpus one",
       runs=("exact banding probabilities for MinHash with a seeded check on shingled text",
             "a seeded quality-filter simulation with a planted bias"),
       facts=("public facts about a named crawl or corpus, if any: ledger rows; none planned",)),
    ch(5, "scaling-laws", "Scaling Laws", 20, 10,
       "Scaling laws as a tool and as a trap: fitting a power law with an irreducible term, compute-optimal model "
       "and data sizes, how far a fit may be extrapolated, and what the loss law does not say about sizing for use.",
       [("Power laws and their fits: log-log slopes, the irreducible term, fitting with few points", 5),
        ("Compute-optimal choices: the 6ND budget, tokens per parameter, isoFLOP curves", 5),
        ("Extrapolation and its risks: error bars on a fit, breaks, small-scale artefacts, hyperparameter transfer",
         5),
        ("Beyond the loss: sizing for inference, running out of data, downstream metrics against the loss", 5)],
       ["B6.18", "B6.19", "B6.20", "B6.21", "B6.22", "B6.23", "B6.24", "B19.4"],
       (5, 8, 6, 1), "research, pretraining; frontier lab",
       "the interviewq boxes of B6.18-26 and B19.4; " + B20 + "timed test 1 q11 (6ND compute of one run)",
       figures=("one log-log fit with its extrapolation band, from seeded points, if a stem needs it",),
       runs=("power-law fits with scipy on seeded synthetic points, bootstrap bands; lab.scaling.fit_law as a "
             "second route on the same rows"),
       facts=("a published fitted law's coefficients, if an answer quotes them: ledger row to the paper",)),
    ch(6, "training-runs", "Training Runs", 30, 14,
       "Reading a run from its logs: what the loss and the gradient norm say, how spikes start and are stopped, what "
       "a learning-rate or batch change shows, the resume and determinism bugs that hide in curves, and numerics "
       "that drift.",
       [("Reading the loss of a language model: plateaus, slopes, noise, train against validation", 6),
        ("Spikes and divergence: loss and gradient-norm spikes, Adam's second moment, what each fix does", 7),
        ("Learning rate, batch and warmup in a live run: what the curves say", 5),
        ("Resume and determinism: data order after a restart, optimiser and scheduler state, random streams", 6),
        ("Numerics: low-precision drift, tracing a NaN, logit growth, attention entropy collapse", 6)],
       ["B6.1", "B6.10", "B6.11", "B6.12", "B6.13", "B6.14", "B6.15", "B6.16", "B6.25", "B8.18", "B8.20", "B3.14"],
       (7, 12, 9, 2), "pretraining, research, infra; frontier lab, any",
       "the interviewq boxes of B6.10-17, B6.25 and B8.18-20; " + B20 + "ch. 15 (schedules, AdamW, batch "
       "scaling) and ch. 21 (q9 warmup divergence, q10-11 periodic dips and a NaN step, q13 float16 underflow, q24 "
       "resume without optimiser state, q27 clipping): ask about language-model runs and their logs instead",
       figures=("stems may show a seeded-run chart (loss or gradient norm), with the numbers also given in words, "
                "as the 2026-11-14 sync allowed for Book 20 ch. 21",),
       runs=("seeded tiny transformer or MLP runs in python/iv_*.py that stage each symptom with its fault and fix, "
             "each test under about 20 s, processor-sensitive digits as reference tests")),
    ch(7, "post-training", "Post-Training", 35, 15,
       "Turning a base model into an assistant, by the numbers and by the failure: what supervised fine-tuning "
       "masks and forgets, what a reward model's accuracy means, what the KL term costs, what DPO's loss does to "
       "likelihoods, and how sycophancy and over-refusal are measured.",
       [("Supervised fine-tuning: loss masks over prompts, packing, templates, forgetting", 7),
        ("Reward models: the pairwise likelihood by hand, margins, accuracy against usefulness, overoptimisation", 7),
        ("RLHF with PPO: the KL penalty and the reference model, per-token rewards, the memory of four models", 6),
        ("DPO and its relatives: the derivation, beta, what the loss does to both likelihoods, offline against "
         "online", 7),
        ("Constitutional and synthetic methods, distillation, sycophancy and refusals", 8)],
       ["B9.1", "B9.2", "B9.3", "B9.6", "B9.7", "B9.8", "B9.9", "B9.10", "B9.11", "B9.13", "B9.25", "B9.27",
        "B9.29", "B4.15"],
       (9, 14, 10, 2), "post-training, research, applied, safety; frontier lab, any",
       "the interviewq boxes of B9.1-14 and B9.23-29 (and B4.15); " + B20 + "ch. 6 q13 (distillation cross-"
       "entropy) and q16 (a KL penalty's size), ch. 23 (PPO details)",
       runs=("exact Bradley-Terry and DPO computations with torch autograd; a seeded toy policy over a few "
             "responses showing the likelihoods both falling under DPO")),
    ch(8, "reasoning-and-rl-for-llms", "Reasoning and RL for Language Models", 30, 14,
       "Reasoning and reinforcement learning on language models: what extra samples and votes buy, how a verifier "
       "can be fooled, what group-relative advantages and length do to the gradient, what rollout infrastructure "
       "costs, and how reward exploitation is caught.",
       [("Chain of thought and test-time compute: majority vote, best-of-n, pass at k, budgets", 7),
        ("Verifiable rewards: exact match, unit tests, partial credit, a verifier's false positives", 6),
        ("Policy optimisation for language models: group-relative advantages, length bias, the KL term, entropy "
         "collapse", 7),
        ("Environments and infrastructure: rollouts, stale policies, throughput", 5),
        ("Reward exploitation: hacked tests, format gaming, detecting and stopping it", 5)],
       ["B9.15", "B9.16", "B9.17", "B9.18", "B9.19", "B9.20", "B9.21", "B4.9", "B4.11", "B11.3", "B17.11"],
       (7, 12, 9, 2), "post-training, research, infra, evals; frontier lab",
       "the interviewq boxes of B9.15-22, B11.3 and B17.11; " + B20 + "ch. 23 (policy-gradient and PPO "
       "mechanics), ch. 4 (best-of-n as pure probability)",
       runs=("exact vote and pass-at-k probabilities with seeded simulations beside them", "a seeded verifier with "
             "planted false positives and a toy policy that learns to exploit it")),
    ch(9, "evaluation", "Evaluation", 35, 15,
       "Evaluating language models so that a claim survives questioning: what a benchmark measures, how graders "
       "fail, how contamination is detected, how two models are compared on shared items, and what agent and "
       "production evaluations add.",
       [("Benchmarks and what they measure: saturation, item quality, construct validity", 6),
        ("Grading: exact match, model graders and their biases, rubrics, agreement", 7),
        ("Contamination: detection tests, perturbed twins, what a clean score needs", 6),
        ("Comparing two models: clustered items, prompt and seed variance, grader noise, how many items", 8),
        ("Agents, long tasks and production: success rates over trials, Goodhart, regression suites", 8)],
       ["B11.1", "B11.2", "B11.3", "B11.4", "B11.5", "B11.6", "B11.7", "B11.9", "B11.10", "B11.11", "B11.12",
        "B11.13", "B11.18", "B5.25", "B6.8"],
       (9, 14, 10, 2), "evals, research, post-training, applied; frontier lab, applied AI, any",
       "the interviewq boxes of B11.1-16 and B11.18; " + B20 + "ch. 5 (q10-13 paired and unpaired comparisons and "
       "power, q19 sign test, q26 rank correlation, q29 tasks of items, q30 reweighting): go to clustered items, "
       "graders, prompts and agents instead",
       runs=("seeded simulations of clustered benchmarks, grader noise and pass^k; lab.evalstats as a second route"),
       ),
    ch(10, "interpretability-and-alignment", "Interpretability and Alignment", 30, 14,
       "Interpretability and alignment as an interviewer probes them: what a probe can and cannot show, what "
       "patching and ablations measure, what sparse autoencoders trade, what the evidence on misbehaviour says, and "
       "how monitors and control protocols are scored.",
       [("Probes and their controls: selectivity, linear representations, what a probe cannot show", 6),
        ("Patching and ablation: activation patching, zero, mean and resample ablation, circuits", 6),
        ("Superposition and sparse autoencoders: features against neurons, reconstruction against sparsity, dead "
         "latents", 6),
        ("Alignment problems: reward hacking at scale, the evidence on deceptive behaviour, specification", 6),
        ("Oversight and control: chain-of-thought monitoring, scalable oversight, control protocols, monitor error "
         "rates", 6)],
       ["B17.1", "B17.2", "B17.3", "B17.4", "B17.5", "B17.6", "B17.8", "B17.10", "B17.11", "B17.12", "B17.13",
        "B17.14", "B17.15", "B3.24"],
       (7, 12, 9, 2), "safety, research, evals; frontier lab",
       "the interviewq boxes of B17.1-17 and B3.24",
       runs=("seeded synthetic activations with planted features for probes and dictionaries", "exact monitor "
             "and protocol arithmetic with seeded simulations"),
       facts=("results of published studies an answer cites (deception evidence, monitorability): ledger rows, "
              "stated as what the paper reports",)),
    ch(11, "safeguards-and-security", "Safeguards and Security", 25, 12,
       "Defending models and the systems around them, with no hazardous content: classifiers at real base rates, "
       "measuring attacks honestly, prompt injection as a trust-boundary problem, poisoning and extraction, and "
       "privacy measured and bounded.",
       [("Threat models and safety classifiers: base rates, thresholds, layered defences", 6),
        ("Jailbreaks and red-teaming: measuring attack success, adaptive attacks, what a pass rate hides", 5),
        ("Prompt injection and agent security: trust boundaries, least privilege, what filtering cannot fix", 6),
        ("Poisoning, backdoors and extraction", 4),
        ("Privacy: memorisation, membership inference, differential privacy accounting", 4)],
       ["B18.1", "B18.2", "B18.3", "B18.4", "B18.5", "B18.6", "B18.9", "B18.10", "B18.11", "B18.12", "B16.15",
        "B16.20", "B17.9"],
       (6, 10, 7, 2), "safety, applied, research, inference; frontier lab, applied AI, any",
       "the interviewq boxes of B18.1-15, B16.15 and B16.20; no attack text against a real product, graded by "
       "planted markers only (run file hazards)",
       runs=("exact cascade and base-rate arithmetic; seeded membership-inference and DP-accounting checks"),
       facts=("published attack or defence results an answer cites: ledger rows",)),
]

SCALED = [
    ch(12, "hardware-and-kernels", "Hardware and Kernels", 30, 14,
       "Hardware and kernels from the model's side: whether an operation is limited by compute or by memory, how a "
       "GPU runs a kernel, why fused attention moves less data, what each number format can hold, and what "
       "compilers fuse. Written last, after Book 7's terms are fixed.",
       [("Rooflines and arithmetic intensity: is this operation bound by compute or by memory", 7),
        ("GPU execution: memory hierarchy, occupancy, coalescing, launch overhead", 6),
        ("Fused attention and other fused kernels: tiling, memory traffic, recomputation", 6),
        ("Number formats and mixed precision: ranges of bfloat16, float16 and float8, loss scaling, accumulation", 6),
        ("Matrix-multiply and quantised kernels, compilers and fusion", 5)],
       ["Book 7 ch. 1-28 (terms as ruled at the 2026-11-27 sync)", "B5.12", "B10.3", "B10.23"],
       (7, 12, 9, 2), "infra, inference, pretraining, research; frontier lab, big tech",
       "Book 7's interviewq boxes, exercises and weekend problems (once written), B5.12 and B10.23; " + B20 +
       "ch. 18 q6 (tiles skipped by a mask), q24 (low-precision accumulation), q29 (the blockwise softmax merge) "
       "and ch. 21 q13, q22, q23 (float16 underflow, int8 outliers, bfloat16 serving)",
       runs=("exact roofline and traffic arithmetic; float formats checked in torch; access counts on lab.gpusim "
             "once frozen (counts, never times)"),
       facts=("every GPU figure (bandwidth, FLOP/s, memory sizes) from a public source in a dated box with a "
              "ledger row, or given in the stem as an assumption; nothing measured on a GPU (there is none)",)),
    ch(13, "distributed-training", "Distributed Training", 30, 14,
       "Training across many accelerators, in numbers: what a collective costs, what each sharding stage saves, "
       "where pipeline and tensor parallelism spend their time, how often a large job fails and how often it should "
       "save, and what a large batch changes.",
       [("Collectives and their cost: ring all-reduce bytes, the latency-bandwidth model, topology", 7),
        ("Data parallelism and sharding: the stages of optimiser and parameter sharding, memory per rank, overlap", 7),
        ("Tensor, pipeline, sequence and expert parallelism: bubbles, communication per layer", 7),
        ("Failures and checkpoints: failure rates at scale, the checkpoint interval, checkpoint cost, stragglers", 5),
        ("Large batches and consistency: critical batch size, nondeterminism across ranks", 4)],
       ["B8.1", "B8.2", "B8.3", "B8.4", "B8.6", "B8.8", "B8.9", "B8.12", "B8.13", "B8.18", "B8.20",
        "Book 7 ch. 21-22 (recall only)"],
       (7, 12, 9, 2), "infra, pretraining, research; frontier lab, big tech",
       "the interviewq boxes of B8.1-26; " + B20 + "ch. 15 q5 and q17 (the linear scaling rule)",
       runs=("latency-bandwidth arithmetic; lab.clustersim.exact_overhead and young() as a second route for the "
             "checkpoint interval; a seeded failure simulation"),
       facts=("published failure counts of large runs, if an answer quotes them: ledger rows, dated",)),
    ch(14, "inference", "Inference", 35, 15,
       "Serving a language model, in numbers: why decode is memory-bound, what the cache costs and how it is paged "
       "and shared, what batching does to latency and throughput, what quantisation keeps, and what speculative "
       "decoding and a token really cost.",
       [("Prefill against decode: memory-bound decoding, time to first token, intensity per batch", 7),
        ("The KV cache: size, paging, prefix sharing, eviction", 7),
        ("Batching and scheduling: continuous batching, latency against throughput, queueing", 7),
        ("Quantisation and sparsity: weight-only against activation quantisation, outliers, accuracy checks", 6),
        ("Speculative decoding and the cost of a token: acceptance rates, speed-ups, price per million tokens", 8)],
       ["B10.1", "B10.2", "B10.3", "B10.4", "B10.6", "B10.9", "B10.10", "B10.11", "B10.12", "B10.13", "B10.15",
        "B10.24", "B5.11"],
       (9, 14, 10, 2), "inference, infra, applied, MLE; frontier lab, applied AI, big tech",
       "the interviewq boxes of B10.1-26 and B5.11; " + B20 + "ch. 18 q8 (cache per token), q13 (recompute "
       "without a cache), q28 (padding side) and ch. 21 q22-23 (int8 outliers, bfloat16 serving)",
       runs=("exact acceptance and speed-up formulas with seeded checks (lab.speculative.verify as a second "
             "route); queueing on lab.servesim with a fitted cost; seeded quantisation errors"),
       facts=("any published price or hardware figure: dated box and ledger row; otherwise given in the stem",)),
    ch(15, "back-of-envelope", "Back-of-the-Envelope Estimates", 25, 12,
       "Estimates an interviewer expects in a minute or two: the memory of a model in training and in serving, the "
       "time of a step and of a run, the cost of a run, and the cost and capacity of a serving fleet.",
       [("Memory: weights, optimiser states, activations, the cache", 6),
        ("Step time and run time: FLOPs, utilisation, tokens per second", 6),
        ("The cost of a run: accelerator-hours, failures, what the bill includes", 6),
        ("Serving cost and capacity: tokens per second per accelerator, cost per million tokens, a fleet for a "
         "traffic level", 7)],
       ["B5.12", "B6.24", "B8.11", "B10.24", "B19.7", "B19.11", "Book 7 ch. 24 and 27 (recall only)"],
       (6, 10, 7, 2), "infra, pretraining, inference, research, applied; any, frontier lab",
       "the interviewq boxes of B5.12, B6.24, B10.24, B19.7 and B19.11; " + B20 + "timed test 1 q11; ch. 12 "
       "and 14 of this book (no repeated sizing)",
       runs=("every estimate recomputed exactly and against lab.accounting where it applies"),
       facts=("stems state hardware speeds and prices as assumptions; an answer quoting a real price or speed uses "
              "a dated box and a ledger row",)),
]

DESIGN = [
    ch(16, "design-method", "The Design Conversation", 0, 8,
       "No questions: how to run a design interview on a machine-learning system, from the first clarifying "
       "question to the trade-offs, and how chapters 17 to 20 lay out their worked prompts.",
       ["What a design round asks for, as public accounts report it (ledger, low confidence stated, no firm named)",
        "The steps: requirements and numbers, a first design end to end, the model and its data, evaluation, the "
        "bottleneck, failures and their cost, what you would build first; recalls Book 15 ch. 27 without "
        "repeating it",
        "Estimating aloud: the few numbers to keep in mind, stated as assumptions",
        "How the worked prompts read: rounds, the stop marks, the interviewer's interruptions, what a weak answer "
        "does, and how to practise with a partner"],
       ["B15.27", "B15.28", "B16.25", "B19.17", "B19.18", "B19.19", "B19.20", "B19.21"],
       (), "a dated box on reported design-round formats", "none",
       facts=("reported formats of ML and LLM system-design rounds, from third-party guides and practitioners' "
              "accounts (several agreeing sources per claim, no firm named, dated box)",
              "what interviewers say they score, only as reported, with the sources")),
    ch(17, "design-llm-systems", "Designing LLM Systems", 12, 18,
       "Long worked prompts on the systems around a language model: a training pipeline and its cluster, a serving "
       "fleet, an evaluation platform and a rollout system for reinforcement learning. Each answer is a "
       "conversation with its numbers computed.",
       [("Training: a pretraining data pipeline, a large run's job and its checkpoints, a fine-tuning service, a "
         "research cluster shared by teams", 4),
        ("Serving: a chat fleet for a traffic level, multi-model routing, long-context serving, a batch API", 4),
        ("Evaluation and research platforms: an eval platform, an RL rollout system, a regression gate before "
         "release, an experiment tracker at scale", 4)],
       ["B6.9", "B6.17", "B8.10", "B8.11", "B8.13", "B8.17", "B8.26", "B9.20", "B10.13", "B10.14", "B10.15",
        "B10.16", "B11.15", "B11.9"],
       (0, 0, 3, 9), "infra, pretraining, inference, evals, research; frontier lab, big tech",
       "the interviewq boxes, exercises and weekend problems of B8.10-26, B10.13-16 and B11.15-16; ch. 13-15 of "
       "this book (a design prompt reuses no sizing question)",
       runs=("every number in an answer (capacity, memory, cost, failure arithmetic) computed by a tested script"),
       facts=("none expected: the stems state their assumptions; any real figure gets a dated box",)),
    ch(18, "design-applied-systems", "Designing Applied Systems", 12, 18,
       "Long worked prompts on products built on models: retrieval over documents, agents with tools, and "
       "deployments for a customer with real constraints of cost, latency, privacy and evaluation.",
       [("Retrieval-augmented systems: documents of a company, a support knowledge base, search over code", 3),
        ("Agents with tools: a coding agent, a browsing research assistant, an operations agent with approvals, "
         "a multi-step workflow", 4),
        ("Customer deployments: an extraction service, a support assistant, a regulated customer, a deployment on "
         "a cost limit, an on-premises model", 5)],
       ["B16.3", "B16.5", "B16.7", "B16.8", "B16.9", "B16.13", "B16.17", "B16.20", "B16.22", "B16.23", "B16.24",
        "B16.25", "B16.26", "B16.27", "B16.28", "B10.20", "B18.4"],
       (0, 0, 3, 9), "applied, inference, evals, safety; applied AI, frontier lab, big tech",
       "the interviewq boxes, exercises and weekend problems of B16.1-28 and B18.4",
       runs=("latency, cost and recall budgets of each answer computed by a tested script"),
       facts=("none expected; a real price gets a dated box",)),
    ch(19, "design-classic-ml", "Designing Classic ML Systems", 12, 18,
       "Long worked prompts on the systems big technology companies have run for years: recommendation, search, "
       "advertising and content moderation, with candidate generation, ranking, feedback loops and evaluation.",
       [("Recommendation: a feed, a marketplace, a cold-start-heavy catalogue", 3),
        ("Search: product search, document search with a language model in the loop, query understanding", 3),
        ("Advertising: click prediction and calibration, an auction's inputs, budget pacing", 3),
        ("Moderation: a classifier cascade at a base rate, human review queues, an appeals loop", 3)],
       ["B15.14", "B15.15", "B15.16", "B15.17", "B15.18", "B15.19", "B15.20", "B15.22", "B15.27", "B15.28",
        "B18.2", "B18.6"],
       (0, 0, 3, 9), "MLE, DS, applied, safety; big tech, applied AI",
       "the interviewq boxes, exercises and weekend problems of B15.14-28 and B18.2, B18.6; " + B20 +
       "ch. 27-28 (experiments, recommendation and ranking)",
       runs=("traffic, candidate counts, latency budgets and base-rate arithmetic computed by a tested script; "
             "lab.rankmetrics and lab.expsim as second routes where they apply"),
       facts=("none expected",)),
    ch(20, "design-multimodal", "Designing Multimodal Products", 8, 12,
       "Long worked prompts on products that see, speak or draw: a voice assistant on a latency budget, image "
       "generation and visual search services, and video understanding or generation.",
       [("Voice: a real-time voice assistant, a transcription service, a voice agent for calls", 3),
        ("Images: a text-to-image service, visual search over a catalogue, document understanding", 3),
        ("Video: a video understanding pipeline, a short-clip generation service", 2)],
       ["B13.17", "B13.21", "B13.22", "B13.23", "B13.25", "B13.26", "B12.21", "B12.24", "B12.25", "B10.21"],
       (0, 0, 2, 6), "applied, inference, research; frontier lab, big tech, applied AI",
       "the interviewq boxes, exercises and weekend problems of B13.17-28 and B12.21-26; " + B20 + "ch. 26",
       runs=("latency budgets per stage and compute per request computed by a tested script"),
       facts=("none expected",)),
]

RESEARCH = [
    ch(21, "paper-discussion", "Paper Discussion", 20, 18,
       "Reading, criticising and defending a paper aloud. The papers are short ones invented for practice, each "
       "with a planted strength and a planted flaw, so no real paper's answer is recycled.",
       [("Reading in ten minutes: the claim, the evidence, the baseline, the missing experiment", 4),
        ("Finding the flaw in an invented paper: seeds, baselines, leakage, metrics, scale", 8),
        ("Defending and extending, as the author: the hardest question, the next experiment", 4),
        ("A research talk: five minutes on your own work, questions from a sceptical panel", 4)],
       ["B11.17", "B11.18", "B11.20", "B11.21", "B11.23", "B11.24", "B11.25"],
       (2, 6, 6, 6), "research, evals, safety, post-training, pretraining; frontier lab, any",
       "the interviewq boxes, exercises and weekend problems of B11.17-28; every real paper (no paper file of "
       "Books 1-19 is reused as a practice paper)",
       figures=("each invented paper printed as a figure (abstract, method, results table, one chart), which "
                "the stems \\cref; about six papers, three or four questions each",),
       runs=("each invented paper's results generated by a seeded simulation with its planted flaw, so that the "
             "answer's critique is checked against the truth the simulation knows")),
    ch(22, "project-deep-dive", "Your Project in Depth", 25, 14,
       "The depth round on your own work: the walk-through, the evaluation and the baselines, the trade-offs, the "
       "numbers under questioning, and how to prepare a project from this series so that it survives.",
       [("The walk-through: the problem, your part, the result, in five minutes", 5),
        ("Evaluation and baselines: why that metric, which baseline, how many seeds", 6),
        ("Trade-offs and hindsight: what you would change, what did not work", 5),
        ("Numbers under questioning: a gain within the noise, a cost you did not measure", 5),
        ("Preparing from this series' projects: turning a project chapter into a defended result", 4)],
       ["B19.22", "B19.24", "B11.18", "B11.20", "B11.25", "the project chapters of Books 1-19"],
       (8, 10, 6, 1), "research, every engineering role; any",
       "the interviewq boxes of B19.22-24 and B11.25; One Quant Book 19 ch. 20's questions (same family, "
       "different field)",
       runs=("the numeric questions (seed noise, a gain's interval, a cost) checked by seeded simulations; the rest "
             "NONNUMERIC, with placeholders for the reader's own facts"),
       facts=("reported formats of depth or project rounds: ledger rows, no firm named",)),
    ch(23, "research-judgement", "Research Judgement", 25, 14,
       "Judgement under uncertainty: which experiment to run next, how to read a strange result, when to stop a "
       "line of work, and how to spend a fixed compute budget.",
       [("Choosing the next experiment: the cheapest test that would change your mind", 6),
        ("Interpreting a strange result: too good, too flat, a seed that disagrees", 7),
        ("Kill or continue: stopping rules, sunk cost, partial evidence", 6),
        ("Prioritising under a compute budget: small runs first, what transfers, when to scale", 6)],
       ["B11.17", "B11.18", "B11.19", "B11.20", "B11.21", "B11.26", "B6.23", "B6.21"],
       (5, 10, 8, 2), "research, pretraining, post-training, evals; frontier lab, any",
       "the interviewq boxes, exercises and weekend problems of B11.17-28 and B6.23; " + B20 + "ch. 21 "
       "(debugging a single run by symptom)",
       runs=("seeded simulations of experiments whose seeds flip a conclusion, expected-value arithmetic for "
             "stopping decisions")),
]

BEHAVIOUR = [
    ch(24, "behaviour-and-collaboration", "Behaviour and Collaboration", 25, 12,
       "The questions with no number to check: why this work, disagreement, failure, ownership and pressure, "
       "working in a research team, and what to ask. The answers give a plan and an illustration with blanks for "
       "your own true facts, never a story to borrow.",
       [("Motivation and the role: why this field, this team, this role", 5),
        ("Disagreement and conflict: with a manager, a peer, a reviewer", 5),
        ("Failure and mistakes: a result that did not hold, an error you shipped", 5),
        ("Ownership and pressure: a deadline, an incident, a decision with partial data", 5),
        ("Research teams and the questions you ask: credit, publication, priorities", 5)],
       ["B19.17", "B19.18", "B19.19", "B19.20", "B19.21", "B19.23"],
       (12, 10, 3, 0), "every role; any",
       "One Quant Book 19 ch. 19's questions (same family): new prompts set in machine-learning work",
       runs=("none: every question NONNUMERIC with its reason"),
       facts=("reported formats of behavioural rounds, if chapter 16 or an answer states them: ledger rows",)),
    ch(25, "safety-and-mission-views", "Safety and Mission Views", 15, 8,
       "Questions about your views on the field: why this work matters to you, what the main debates are, and how "
       "to state and defend your own view. The answers give the strongest published evidence on each side and no "
       "position to imitate.",
       [("Why this work: motivation, the risks you take seriously, what you would not work on", 3),
        ("The debates: whether scaling continues, open against closed weights, forecasts, whether current "
         "alignment methods will hold, what evaluations can show", 8),
        ("Your own view under questioning: changing your mind, uncertainty, disagreeing with your employer", 4)],
       ["B17.10", "B17.12", "B18.13", "B18.14", "B19.3", "B19.4", "B19.6", "B19.16", "B6.23"],
       (4, 7, 4, 0), "safety, research, every role; frontier lab, any",
       "the interviewq boxes of B17.10, B17.12, B18.13-14, B19.3-6 and B19.16",
       runs=("none: NONNUMERIC with reasons"),
       facts=("each debate's strongest published evidence on each side: papers, reports and public statements "
              "with ledger rows, stated as what the source says, dated where volatile; the book takes no side",
              "neutrality: every lab held to the same sourcing standard; no firm named in a question")),
]

PARTS = [
    ("part.iv2.llm", LLM),
    ("part.iv2.scaled", SCALED),
    ("part.iv2.design", DESIGN),
    ("part.iv2.research", RESEARCH),
    ("part.iv2.behaviour", BEHAVIOUR),
]

assert sum(c["questions"] for _, cs in PARTS for c in cs) == 589
assert sum(c["pages"] for _, cs in PARTS for c in cs) == 339
