"""Phase A briefs of One Artificial Intelligence Book 22, Interviews III: Implement and Debug. Read by tools/make_briefs.py.

An interview book of code: questions first, long linked answers at the back, no lessons and no definitions (rules:
sources/INTERVIEW_BOOKS.md, which defers to ../one-quant-book/sources/INTERVIEW_BOOKS.md; run file
sources/BATCH_BOOKS_7_21-22.md). Every answer is run as tested code. So the usual fields mean:

  kind      "questions: N, P pp" (or "text, P pp" for a chapter with no questions);
  hook      the draft of the chapter's ivtrains block (two or three lines: what the chapter trains);
  sections  the question families, with the number of questions each gets (they sum to N);
  defines   always empty: this book defines nothing (no \\emph{..}\\index{..} pair, no \\omterm);
  uses      the owner chapters the questions draw on (book.chapter, the outline's numbers); terms keep their
            owner's wording, and an answer may point to the owner in prose ("Book 5, chapter 3");
  arc       the star plan (1/2/3/4 stars), the tags most questions carry, the languages, and what the chapter must
            keep clear of: the lesson chapters' interviewq boxes, exercises and weekend problems, Book 20, Book 21
            (written in the same run) and One Quant Book 20 (sources/interviews-3/PROGRESS.md, "Keeping clear");
  failures  unused (an interview book has no failure boxes; the debugging chapter's bugs live in its scripts);
  figures   schematics or charts planned (answers only, unless a stem needs one to be complete);
  data      the seeded code under code/interviews-3/<NN>/python|cpp|rust/ that every answer is printed from and
            tested by; datasets are generated in the script, or our own text, or a scikit-learn table;
  facts     external facts to verify through the ledger (a chapter with none has a ledger saying so);
  problem   unused (no weekend problem).

Everything here is a plan: what a script prints decides what an answer says, and every external fact is a lead
until a ledger row says otherwise. Nothing below was taken from a model's memory into print.

Tags (the sync of 2026-11-14): stars by target time ($\\star$ 2-3 min, $\\star\\star$ about 7, $\\star\\star\\star$
about 10, $\\star\\star\\star\\star$ 15 or more; in a coding round a star is a little longer, as the code is written);
\\iqroles{} from research, pretraining, post-training, inference, infra, evals, safety, applied, DS, MLE; \\iqfirm{}
from frontier lab, big tech, applied AI, data team, or `any` alone; \\iqlevel{} junior, experienced, or both.

Order of writing (run file): ch. 1-7 and 9 in order, ch. 8 last, after Book 7's lab/gpusim.py is frozen and its
ch. 10 conventions for Triton are known.
"""

SLUG = "interviews-3"
PFX = "iv3"
HEAD = "One Artificial Intelligence Book 22 --- Interviews III: Implement and Debug"

AVOID_ALWAYS = ("Book 20 (interviews-1) and Book 21 (interviews-2, same run) stems; One Quant Book 20 "
                "(../one-quant-book/parts/interviews-3/), checked by a scratch script until the gate covers it")


def ch(num, slug, title, questions, pages, trains, families, uses, stars, tags, langs, avoid, figures=(), runs=(),
       facts=("none expected: every claim is code run and asserted by the chapter's tests; ledger says so",)):
    if questions:
        assert sum(n for _, n in families) == questions, (slug, sum(n for _, n in families), questions)
        assert sum(stars) == questions, (slug, stars)
        kind = f"questions: {questions}, {pages} pp"
        sections = [f"{name} ({n})" for name, n in families]
        arc = ["stars " + "/".join(map(str, stars)), f"tags {tags}", f"languages {langs}",
               "keep clear of the interviewq boxes, exercises and weekend problems of " + avoid + "; and of "
               + AVOID_ALWAYS]
    else:
        kind = f"text, {pages} pp"
        sections = list(families)
        arc = [tags]
    return dict(slug=f"{num:02d}-{slug}", title=title, kind=kind, hook=trains, sections=sections, defines=[],
                uses=list(uses), arc=arc, figures=list(figures), data="; ".join(runs) or "none",
                facts=list(facts), questions=questions, pages=pages)


READY = [
    ch(1, "how-to-practise", "How to Practise", 0, 8,
       "No questions: what implementation, debugging and algorithm rounds are reported to look like; how to work in "
       "a live coding environment, testing as you go and talking while you code; and how to use this book's code, "
       "its tests and its tiers (CPU, the Triton interpreter, compiled but not run).",
       ["The coding rounds as reported: algorithms, applied ML coding (implement a model or a loss from a blank "
        "file), debugging someone else's code, systems and concurrency, performance; take-home work; what the "
        "environment allows (a plain editor, a notebook, documentation, or not). No firm named, low confidence "
        "stated, recalls Book 20 ch. 1 without repeating it",
        "Working live: restate the task and its inputs, write the signature and one test first, a brute force before "
        "the clever version, small inputs you can check by hand, asserts as you go, naming what you skip",
        "Talking while you code: say the plan, the invariant and the cost; announce a test before running it; "
        "what to do when stuck or when a test fails in front of the interviewer",
        "Debugging as a method: reproduce, shrink, bisect, write the test that fails, then fix; reading a "
        "traceback; checks for silent ML bugs (overfit one batch, shapes, a known loss at initialisation)",
        "How to use this book: the code layout under code/interviews-3/, running one chapter's tests, the "
        "languages (Python by default; C++20 and Rust in ch. 7; Triton under its interpreter in ch. 8), what the "
        "laptop's timings and the interpreter can and cannot show, and a practice plan per role"],
       ["B20.1", "B19.17", "B19.18", "B19.19", "B19.20", "B19.21", "B3.14", "B8.24", "B11.21"],
       (), "a dated box on reported coding-round formats; the tracks table generated by "
           "tools/make_interview_tracks.py",
       "", "none",
       facts=("reported formats of coding rounds (algorithms, ML implementation, debugging, take-home), from "
              "third-party guides and public accounts: several agreeing sources per claim, low confidence stated, "
              "no firm named, in a dated box",
              "what live coding environments are reported to allow (editor, documentation, running code, AI "
              "assistants): volatile, dated, sources or 'reports conflict'",
              "public statements by employers about their own coding interviews, if any are found; else say none "
              "was found")),
]

IMPLEMENT = [
    ch(2, "implement-classical-ml", "Implement Classical Machine Learning", 40, 40,
       "Classical models written from a blank file in NumPy and checked against a brute force or a library: "
       "k-means and its edge cases, linear and logistic regression, decision trees and their ensembles, naive "
       "Bayes, and the small tools around them (nearest neighbours, PCA, metrics, cross-validation splits).",
       [("k-means: Lloyd's loop, k-means++ seeding, empty clusters, the stopping rule, mini-batch updates", 8),
        ("Linear and logistic regression: least squares without the normal equations, a stable log-loss and its "
         "gradient, L2, softmax regression, Newton steps", 9),
        ("Decision trees and ensembles: the best split by one sorted scan, regression trees, depth and leaf "
         "limits, bagging, a boosting round of stumps", 9),
        ("Naive Bayes: multinomial with smoothing, in log space, Gaussian and Bernoulli variants, unseen words", 5),
        ("Around the models: loading and cleaning a table with pandas, nearest neighbours, PCA by SVD and "
         "by power iteration, ROC AUC by ranking, stratified and grouped splits", 9)],
       ["B1.5", "B1.6", "B1.7", "B1.22", "B1.25", "B2.5", "B2.6", "B2.7", "B2.8", "B2.9", "B2.10", "B2.11", "B2.13", "B2.14",
        "B2.15", "B2.19", "B2.20", "B2.21", "B2.23"],
       (10, 16, 10, 4), "DS, MLE, research, applied; any", "Python (NumPy; scikit-learn only as an oracle in tests)",
       "B1.5, B1.7, B1.22, B2.5-10, B2.13-15, B2.19-21 and B2.23 (82 boxes); Book 20 ch. 8, 10, 11 ask the same "
       "topics on paper: ours ask for the code and its edge cases",
       runs=("python/iv_*.py, one file per answer; tests against brute force, exact small cases and scikit-learn; "
             "data generated in the script or a bundled scikit-learn table",)),
    ch(3, "implement-deep-learning", "Implement Deep Learning", 40, 45,
       "The machinery of deep learning from a blank file: reverse-mode autodiff, an MLP and its losses with the "
       "backward pass by hand, optimisers, normalisation and dropout, convolution and attention, in NumPy, and "
       "the same pieces in PyTorch and JAX idiom, each checked by a gradient test.",
       [("Autodiff from scratch: a scalar and a tensor engine, topological order, fan-out, broadcasting in the "
         "backward pass, a gradient check", 8),
        ("An MLP and its losses by hand: forward and backward in NumPy, stable softmax with cross-entropy, "
         "initialisation, a training loop that overfits one batch", 8),
        ("Optimisers: momentum, Nesterov, Adam and AdamW with bias correction, gradient clipping, a warmup and "
         "cosine schedule", 7),
        ("Normalisation and regularisation: batch norm with running statistics and its backward pass, layer and "
         "RMS norm, inverted dropout, train against eval mode", 7),
        ("Convolution, pooling and attention: conv2d by im2col, pooling's backward pass, scaled dot-product "
         "attention with masks, multi-head attention", 6),
        ("Framework idiom: a custom autograd function in PyTorch, nn.Module parameters and buffers, jax.grad, "
         "vmap and jit, einsum", 4)],
       ["B1.10", "B1.12", "B1.13", "B1.15", "B3.1", "B3.2", "B3.3", "B3.4", "B3.5", "B3.6", "B3.7", "B3.8", "B3.9", "B3.10",
        "B3.11", "B3.12", "B3.13", "B3.16", "B3.18", "B3.19", "B5.14"],
       (10, 16, 10, 4), "research, MLE, pretraining; any", "Python (NumPy, PyTorch CPU, JAX CPU)",
       "B1.10-13, B3.1-14, B3.16, B3.19 and B5.14 (121 boxes; Book 3 ch. 4-6 build the same engine step by step: "
       "ours ask for a new piece of it under a constraint, not the engine again); Book 20 ch. 13-18",
       runs=("python/iv_*.py; every backward pass checked against finite differences and against torch.autograd "
             "or jax.grad; seeded tiny training runs that must overfit a batch",)),
    ch(4, "implement-llm-parts", "Implement the Parts of a Language Model", 50, 55,
       "A language model's parts written and tested one at a time: a byte-pair tokeniser, causal attention and a "
       "transformer block, a KV cache that must agree with the uncached model, samplers, a training loop with "
       "its masks and accumulation, and the losses of post-training up to DPO.",
       [("Tokenisers: training byte-pair merges, encoding with ranked merges, bytes and decoding, special tokens, "
         "pre-tokenisation", 8),
        ("Causal attention and the block: the mask, heads, rotary positions, grouped-query attention, a "
         "pre-normalised block, counting parameters in code", 9),
        ("The KV cache and decoding: prefill and decode, positions under a cache, equality with the uncached "
         "model, a sliding window, a paged block table", 8),
        ("Samplers: greedy, temperature, top-k, top-p, repetition penalty, stop tokens, beam search, batches of "
         "unequal length", 8),
        ("The training loop: shifted targets, loss masks, gradient accumulation, clipping, the schedule, resume "
         "from a checkpoint, perplexity on a held-out set", 9),
        ("Post-training losses: SFT on the assistant's tokens only, a Bradley-Terry reward loss, sequence "
         "log-probabilities, the DPO loss, a KL penalty, group-relative advantages", 8)],
       ["B5.3", "B5.7", "B5.8", "B5.9", "B5.10", "B5.11", "B5.12", "B5.13", "B5.14", "B5.16", "B5.24", "B6.12",
        "B6.13", "B9.2", "B9.7", "B9.8", "B9.9", "B9.16", "B9.17", "B10.1", "B10.2", "B10.6",
        "B10.10"],
       (12, 20, 13, 5), "research, pretraining, post-training, inference, MLE; any, frontier lab, big tech",
       "Python (PyTorch CPU, NumPy)",
       "B5.3, B5.7-14, B5.16, B5.24, B6.12-13, B9.2, B9.7-9, B9.16, B10.2, B10.6 and B10.10 (129 boxes); Book 20 "
       "ch. 18; Book 21 ch. 1-3, 7-8 and 14 (theirs reason on paper, ours write the code)",
       runs=("python/iv_*.py; oracles in tests: lab.tokenizer, lab.gpt, lab.kv, lab.sampling, lab.accounting, "
             "torch.nn.functional; tiny seeded runs on our own corpus (lab.corpus) under a CPU budget",)),
    ch(5, "implement-rl-and-generative", "Implement Reinforcement Learning and Generative Models", 30, 40,
       "Reinforcement learning and generative models in code that can be checked: tabular methods on a small "
       "grid, policy-gradient and PPO losses, a replay buffer and a target network, then a VAE's loss, DDPM's "
       "training and sampling, classifier-free guidance and flow matching, each tested against an exact answer.",
       [("Tabular methods: value iteration, Q-learning and SARSA on a small grid, epsilon-greedy with ties", 6),
        ("Policy gradients and PPO: REINFORCE with a baseline, GAE, the clipped loss, the value and entropy "
         "terms, masks over finished episodes", 7),
        ("Deep Q-learning pieces: a replay buffer, the target network, the double-DQN target", 3),
        ("Diffusion and flows: the forward process, the training loss, one sampling step, DDIM, classifier-free "
         "guidance, a flow-matching loss and an Euler sampler", 10),
        ("Other generative pieces: a VAE's loss with the reparameterisation trick, the GAN losses, UCT "
         "selection in tree search", 4)],
       ["B4.1", "B4.3", "B4.4", "B4.5", "B4.7", "B4.8", "B4.9", "B4.10", "B4.11", "B4.12", "B4.16", "B12.3", "B12.7", "B12.12",
        "B12.14", "B12.15", "B12.21"],
       (8, 12, 7, 3), "research, post-training, MLE; any", "Python (NumPy, PyTorch CPU)",
       "B4.3-11, B4.16, B12.3, B12.7, B12.12, B12.14-15 and B12.21 (96 boxes); Book 20 ch. 22-25",
       runs=("python/iv_*.py; exact oracles: linear solves for values, lab.toy2d's exact scores and velocities, "
             "lab.diffusion and lab.flowmatch schedules, lab.rl_ppo's gae and clipped loss as second routes",)),
]

DEBUG = [
    ch(6, "debug-ml-code", "Debug Machine-Learning Code", 60, 60,
       "Someone else's code, with a bug that does not crash: read the listing, name the fault, prove it with a "
       "test that fails, and give the smallest fix. Shapes and broadcasting, broken transformers, training loops, "
       "data leaks and numerics, each bug planted in a seeded script whose test fails before the fix and passes "
       "after.",
       [("Shapes and broadcasting: the wrong axis, (B,) against (B, 1), view against transpose, a reduction "
         "that hides a mismatch", 10),
        ("Broken transformers: masks off by one or applied too late, a missing scale, positions under a cache, "
         "a residual or a norm in the wrong place, tied weights", 12),
        ("Training loops: gradients never zeroed, eval mode forgotten, a scheduler stepped at the wrong rate, "
         "accumulation not divided, parameters missing from the optimiser, a graph kept alive", 12),
        ("Data and leaks: labels shifted, a shuffle that separates inputs from labels, statistics fitted on all "
         "the data, duplicates across splits, padding on the wrong side", 10),
        ("Numerics: log of a softmax, the gradient of a norm at zero, float16 overflow, integer overflow in an "
         "index, in-place updates under autograd, seeds and workers", 10),
        ("Test first: write the test that catches a described bug, shrink a failing case, bisect a regression", 6)],
       ["B1.1", "B2.10", "B3.14", "B3.15", "B5.7", "B5.13", "B6.13", "B6.14", "B6.15", "B8.24", "B10.2",
        "B11.21", "B15.3", "B15.10"],
       (15, 25, 15, 5), "MLE, research, pretraining, applied, evals, infra; any", "Python (NumPy, PyTorch CPU)",
       "B1.1, B2.10, B3.14-15, B5.7, B5.13, B6.13-15, B8.24, B11.21, B15.3 and B15.10 (59 boxes, and Book 3 ch. "
       "14's staged failures); Book 20 ch. 21 above all (symptoms in words there; here the code, the test and the "
       "fix)",
       runs=("python/bug_*.py printed in the stem, python/fix_*.py in the answer; each test runs both and must "
             "fail on the bug and pass on the fix; symptoms stated in the stem in words and numbers, asserted",)),
]

SYSTEMS = [
    ch(7, "distributed-and-systems-coding", "Distributed and Systems Coding", 40, 45,
       "The code around a training run and a server: collectives written from point-to-point messages, data "
       "sharding that survives a resume, checkpoint state, serialising tensors and records, rate limiters and "
       "backpressure, and concurrency in Python, C++20 and Rust, each tested under failure, not only on the "
       "happy path.",
       [("Collectives: ring all-reduce, all-gather and reduce-scatter over processes, bytes per rank, buckets", 8),
        ("Data sharding: a deterministic sampler per rank and epoch, resuming mid-epoch, uneven shards, sequence "
         "packing", 6),
        ("Checkpoint state: an atomic save, the complete training state, a sharded checkpoint with a manifest, "
         "resharding to another world size", 6),
        ("Serialisation: length-prefixed framing, varints, a tensor file with a header, byte order, checksums", 6),
        ("Rate limiters and backpressure: a token bucket, a sliding window, a bounded queue, retries with "
         "backoff and jitter, a circuit breaker", 6),
        ("Concurrency: a dynamic batching loop for a model server, a thread-safe cache, a bounded "
         "producer-consumer queue in C++20, the same in Rust, a lock-free single-producer ring, a deadlock", 8)],
       ["B6.13", "B8.2", "B8.3", "B8.4", "B8.6", "B8.10", "B8.12", "B8.13", "B9.20", "B10.9", "B10.11", "B10.16",
        "B10.18", "B10.19"],
       (8, 16, 11, 5), "infra, inference, pretraining, MLE; any, frontier lab, big tech",
       "Python (threads, processes, sockets on port 0, torch.distributed gloo), C++20 (g++ 11.4, -Werror, "
       "sanitizers), Rust (rustc 1.97, cargo test, clippy)",
       "B6.13, B8.2-4, B8.6, B8.10, B8.12-13, B9.20, B10.9, B10.16 and B10.18-19 (69 boxes); One Quant Book 20 "
       "ch. 1 (its rate limiter, ring buffer), ch. 4 and ch. 5 (OS and concurrency): ours are set in a training "
       "run or a model server",
       runs=("python/, cpp/ and rust/ per answer; oracles in tests: lab.collectives and lab.ddp (all-gather, "
             "all-reduce), lab.distckpt and lab.checkpoint (manifests, resume); C++ under ASan, UBSan and TSan "
             "(setarch -R), Rust under cargo test; a failure injected in every test that claims robustness",)),
    ch(8, "performance-coding", "Performance Coding", 30, 35,
       "Making correct code fast and small, and proving it: vectorising loops, profiling before guessing, "
       "cutting peak memory, a Triton kernel run under its interpreter, and a serving loop that batches. Timings "
       "are the laptop's and are quoted as ratios; a Triton kernel shows behaviour, never speed.",
       [("Vectorise: pairwise distances, one-hot and scatter-add, segment sums, gathers, einsum instead of loops", 8),
        ("Profile: time a step honestly (warm-up, repeats, the median), find the hot spot with a profiler, "
         "read what the profile hides", 5),
        ("Reduce memory: chunked cross-entropy over a large vocabulary, in-place updates, recomputation instead "
         "of storage, the bytes of each tensor", 6),
        ("Triton under the interpreter: masked loads, a fused row softmax, a tiled matrix product, an online "
         "softmax for attention, each tested against PyTorch with a mutant the test catches", 6),
        ("A fast serving loop: preallocated cache, batching requests of unequal length, avoiding recompilation, "
         "a continuous-batching scheduler", 5)],
       ["B1.4", "B1.8", "B3.1", "B5.12", "B7.2", "B7.5", "B7.8", "B7.10", "B7.11", "B7.12", "B7.18", "B8.4",
        "B10.9", "B10.23"],
       (6, 12, 8, 4), "inference, infra, pretraining, MLE; any, frontier lab, big tech",
       "Python (NumPy, PyTorch CPU, torch.compile on CPU), Triton 3.8 under TRITON_INTERPRET=1",
       "B1.4, B1.8, B3.1, B5.12, B8.4, B10.9, B10.23 (41 boxes) and every Book 7 chapter it uses, whose boxes "
       "exist only once Book 7 is written: this chapter is written last",
       runs=("python/iv_*.py; tests assert equality with the slow version and memory counts, never a time; "
             "timings in answers are measured on the laptop, named as such, quoted as ratios; Triton tests under "
             "the interpreter on tiny shapes; lab.gpusim counters if Book 7 freezes it and an answer needs one",),
       facts=("a GPU figure, if an answer needs one (bandwidth, a kernel's published speed-up), only from a "
              "public source, labelled as published, in a dated box",)),
]

ALGORITHMS = [
    ch(9, "algorithms", "Algorithms", 60, 50,
       "General algorithms and data structures at the level these rounds report, in new problems: arrays and "
       "hashing, stacks, queues and heaps, trees and graphs, dynamic programming, binary search and sorting, and "
       "small designs. Settings come from the work where they fit (token streams, logs, job graphs, shards), "
       "never at the cost of a clear problem.",
       [("Arrays, hashing and windows: prefix sums, two pointers, sliding windows, counting", 10),
        ("Stacks, queues and heaps: monotonic stacks, merging sorted streams, top-k with updates, scheduling", 8),
        ("Trees and graphs: traversals, topological order of a job graph, shortest paths, union-find, tries", 12),
        ("Dynamic programming: sequences and alignments, intervals, knapsack-like choices, decoding a lattice", 10),
        ("Binary search and sorting: search on the answer, selection, merging runs that do not fit in memory", 8),
        ("Small designs: caches with an eviction rule, an autocomplete index, rolling hashes, interval stores, "
         "an iterator over shards", 12)],
       ["none in this series: the series assumes them (OUTLINE.md, open points); the One Computer Science Book "
        "series teaches them"],
       (12, 24, 16, 8), "MLE, infra, inference, applied, research, DS; any", "Python (C++20 where a stem asks)",
       "every lesson book (whole-text eight-word test); One Quant Book 20 ch. 1 (80 classic algorithm questions: "
       "LRU, window maximum, running median, two-sum, reservoir sampling, top-k, intervals, union-find, "
       "Dijkstra, edit distance and more), whose problems are not repeated",
       runs=("python/iv_*.py; every solution against a brute force on seeded random cases, plus the edge cases "
             "the stem names; costs checked by operation counts where an answer states one",)),
]

PARTS = [
    ("part.iv3.ready", READY),
    ("part.iv3.implement", IMPLEMENT),
    ("part.iv3.debug", DEBUG),
    ("part.iv3.systems", SYSTEMS),
    ("part.iv3.algorithms", ALGORITHMS),
]

assert sum(c["questions"] for _, cs in PARTS for c in cs) == 350
assert sum(c["pages"] for _, cs in PARTS for c in cs) == 378
