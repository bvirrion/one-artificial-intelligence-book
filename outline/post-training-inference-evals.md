# Books 9–11 — Post-training, Inference, Evaluation and Research Craft

Pages are all-in (chapter + its share of solutions). Each book adds ~20 pages of front and back matter. Bracketed numbers are planned paper files. Each part closes with a project chapter.

---

## One Artificial Intelligence Book 9 — Post-training (~488 pp)

The largest book of the LLM core: the audit found RL, post-training and reasoning in a large share of research postings.

**Part I — From base model to assistant**

1. **What a base model does** (15 pp) — Continue a text, not answer it: seeing the gap the rest of the book closes.
2. **Supervised fine-tuning** (16 pp) — Instruction data, loss masks, how much data actually moves behaviour. [2]
3. **Parameter-efficient fine-tuning** (15 pp) — LoRA and adapters, measured against full fine-tuning. [1]
4. **Conversations and mid-training** (15 pp) — System prompts, multi-turn data, and the training stage between base and assistant. [1]
5. **Project: your first assistant** (20 pp) — Turn the running project's base model into a small assistant with SFT alone.

**Part II — Learning from preferences**

6. **RLHF end to end** (18 pp) — The pipeline run on a tiny model, step by step. [2]
7. **Reward models** (16 pp) — Pairwise preferences, training a scorer, its blind spots. [1]
8. **PPO for language models** (16 pp) — Recalling Book 4: what changes when actions are tokens. [1]
9. **DPO and its relatives** (16 pp) — Skipping the separate reward model, and what you pay for that. [3]
10. **Reward hacking and sycophancy** (16 pp) — Watch a tiny model game its reward, then look for the same shape in larger models. [2]
11. **Constitutional and self-critique methods** (16 pp) — Principles as a data source, model-written critiques and revisions. [2]
12. **Human data** (16 pp) — Rater instructions, agreement, expert data, and how bad annotation looks in a metric. [1]
13. **Synthetic preferences** (15 pp) — Model-generated training data, and how to detect it degrading quality. [1]
14. **Project: RLHF on a tiny model** (20 pp) — A complete preference pipeline, with a planted reward bug to find.

**Part III — Reasoning**

15. **Chain of thought** (15 pp) — Why letting a model write first changes the answer. [2]
16. **RL with verifiable rewards** (18 pp) — Learning from checkable answers, on arithmetic you can train on a laptop. [2]
17. **Policy optimisation at scale** (16 pp) — Group-relative baselines and related objectives, sampling batches, variance. [2]
18. **Rewards for code and proofs** (15 pp) — Tests and checkers as graders, and how models exploit a weak test. [2]
19. **Building RL environments** (16 pp) — Tasks, graders, resets, and catching an environment that can be gamed. [1]
20. **Scaling RL infrastructure** (16 pp) — Sampling, grading and training as a distributed system.
21. **Long-horizon tasks and curricula** (15 pp) — Rewarding work that spans many steps, curricula, self-play. [2]
22. **Project: a reasoning model** (20 pp) — Teach the running project arithmetic with verifiable rewards, and plot what it learns to do.

**Part IV — Model behaviour**

23. **Specifying behaviour** (15 pp) — Written specifications and how they become training data, using published examples. [2]
24. **Personality and character** (15 pp) — How a stable voice is trained, measured and lost.
25. **Calibrating refusals** (15 pp) — Over-refusal against under-refusal, measured on the same model.
26. **Agent post-training** (16 pp) — Training on tool trajectories and computer use, from recorded episodes. [1]
27. **Distillation** (15 pp) — Teacher and student for language models, and what transfers. [2]
28. **Updating a model over time** (15 pp) — Continuous retraining, regressions, and behaviour drift between versions.
29. **Diagnosing post-training failures** (16 pp) — A staged set of failures and how to tell a data fault from a reward fault.
30. **Project: spec to assistant** (20 pp) — Write a short spec, train to it, and test whether the model follows it.

---

## One Artificial Intelligence Book 10 — Inference (~414 pp)

**Part I — Making one request fast**

1. **Anatomy of a request** (15 pp) — Time to first token, inter-token latency, throughput; measure them on your model.
2. **The KV cache** (16 pp) — Build it, measure the gain, then introduce the off-by-one that still gives plausible text.
3. **Quantisation** (18 pp) — Formats, calibration, and accuracy lost per bit, measured. [2]
4. **Pruning and sparsity** (15 pp) — What can be removed, and when it really saves time. [2]
5. **Architecture search and efficient design** (15 pp) — Searching for small models, and what has outlasted the search methods. [2]
6. **Speculative decoding** (16 pp) — Draft models and verification, acceptance rates, when it does not help. [2]
7. **Structured decoding** (15 pp) — Grammars and schema constraints at the token level, at low cost. [1]
8. **Project: a fast model on a laptop** (20 pp) — Apply each method to the running project and report the combined result.

**Part II — Serving many requests**

9. **Continuous batching** (18 pp) — Static against continuous, the scheduling loop, measured under load. [1]
10. **Memory management for KV caches** (16 pp) — Paged caches, eviction, sharing prefixes. [1]
11. **Scheduling and fairness** (15 pp) — Preemption, priorities, starvation, one customer's long prompt against everyone else. [1]
12. **Prompt caching** (15 pp) — Prefix hashing, routing to cached state, and the economics.
13. **Disaggregated serving** (15 pp) — Splitting prefill and decode, when it pays. [1]
14. **Routing and multi-model serving** (15 pp) — Load-aware routing, adapters, model pools.
15. **Autoscaling and capacity** (15 pp) — Forecasting demand, slow model loads, utilisation against latency.
16. **Project: a small serving engine** (20 pp) — A C++ and Rust engine for the running project, load-tested with a replayed trace.

**Part III — In production**

17. **Deploying a model** (15 pp) — Rollouts, canaries, multi-cloud differences, keeping old versions alive.
18. **Reliability** (15 pp) — SLOs, overload, retries, and bad machines in a serving fleet.
19. **Streaming and API design** (15 pp) — Server-sent streams, cancellation, usage accounting.
20. **Long sessions and tool loops** (15 pp) — How agents change the traffic pattern and the cache.
21. **Multimodal inference** (15 pp) — Images and audio in the serving path, real-time constraints.
22. **On-device inference** (15 pp) — Memory limits, runtimes, thermal limits, measured on the laptop. [1]
23. **Inference kernels** (15 pp) — Layout, batching and hardware-specific paths, recalling Book 7.
24. **The economics of a token** (15 pp) — Cost per token by hardware, utilisation and model; prices in `dated` boxes.
25. **Verifying correct inference** (15 pp) — Checking a faster path produces the same distribution, and catching numerical drift.
26. **Project: compare two serving designs** (20 pp) — Same model, same trace, two designs; report latency, throughput and cost.

---

## One Artificial Intelligence Book 11 — Evaluation and Research Craft (~450 pp)

The audit's main addition: evaluation was the most-named technical topic in the postings scanned. Both halves answer one question: how do you know what is true about a model?

**Part I — Measuring models**

1. **What evaluation is for** (15 pp) — Decisions an eval has to support, and evals that support none.
2. **Comparing models statistically** (18 pp) — Paired tests, power, multiple comparisons, and a win that disappears. Owns hypothesis testing. [1]
3. **Metrics for language models** (15 pp) — Accuracy, exact match, F1, BLEU-like scores, and what each hides. [1]
4. **Designing a benchmark** (16 pp) — Tasks, difficulty, reliability, and benchmarks over their useful life. [2]
5. **Contamination** (15 pp) — Test data in the training set, found by search; benchmarks leaking through other paths. [1]
6. **Eval harnesses** (16 pp) — Prompt formats, parsing, seeds and caching; a small parsing change that moves the score.
7. **Grading** (16 pp) — Automated, model-graded and human grading, agreement, and auditing the grader. [1]
8. **Project: an eval harness** (20 pp) — A reusable harness for the running project with confidence intervals on every score.

**Part II — Evals in production and for agents**

9. **Regression testing** (15 pp) — Golden sets, flakiness, and gating a release.
10. **Production evals** (15 pp) — Sampling live traffic with privacy controls, online signals against offline scores.
11. **Evaluating agents** (16 pp) — Multi-step tasks, partial credit, environment state, cost and time. [2]
12. **Evaluating behaviour** (15 pp) — Measuring the behaviours Book 9 trains, including sycophancy and consistency. [1]
13. **Goodhart and eval gaming** (16 pp) — Optimising to the test, models noticing a test, sandbagging. [2]
14. **Multilingual and multimodal evals** (15 pp) — Keeping the same bar across languages and media. [1]
15. **Eval infrastructure at scale** (15 pp) — Running thousands of evals on every checkpoint without losing trust.
16. **Project: an agent eval suite** (20 pp) — Sandboxed tasks with graders, and a planted way to cheat that the suite has to catch.

**Part III — Experiments**

17. **Designing an experiment** (15 pp) — The question, the control, the smallest run that could prove you wrong.
18. **Seeds and variance** (15 pp) — How much results move on seed alone, and how many runs you need. [2]
19. **Hyperparameter search** (15 pp) — Random, successive halving, and fair comparison. [2]
20. **Ablations and causal claims** (15 pp) — What removing a component can and cannot show.
21. **Debugging research** (16 pp) — When a result is surprising: a checklist tested against staged bugs that look like discoveries.
22. **Project: how seeds flip a conclusion** (20 pp) — Take a published-style comparison and find when it reverses.

**Part IV — Papers and research taste**

23. **Reading a paper fast** (15 pp) — Passes through a paper, what to check, and how to spot weak evidence.
24. **Reproducing a paper** (16 pp) — Missing details, contacting authors, defining what counts as reproduced. [1]
25. **Writing a paper** (15 pp) — Structure, figures, honest limitations, the review process.
26. **Choosing problems** (15 pp) — Research taste as a practical skill, with case studies from published histories.
27. **Automated AI research** (15 pp) — What is publicly shown about models doing research, and how to measure it. [2]
28. **Project: a full paper reproduction** (20 pp) — Reproduce a landmark result and write it up as a portfolio piece.
