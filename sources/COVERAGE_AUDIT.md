# Coverage audit

Run 2026-11-05, to test the proposed series against what current courses teach and what labs hire for. Rerun it when the outline is refreshed; `coverage_tally.py` reproduces the job counts.

**Renumbering since the audit (2026-11-13):** Book 17 was split in two at its part boundary: Book 17 Interpretability and Alignment (its ch. 1–17) and Book 18 Safeguards, Security and Privacy (its ch. 18–32, now 1–15). The Industry is now Book 19 and the interview books 20–22. The audit below keeps the old numbers.

## Method

1. **Courses and research topics.** Lecture lists from the courses below, plus the NeurIPS 2026 topic list.
2. **Job postings.** All postings on five public boards, filtered by title to core research and engineering roles (208 postings: Anthropic 70, OpenAI 77, xAI 17, Cohere 25, Scale 19). Sales, solutions, applied AI, policy and programme roles were excluded by title. Any sentence appearing in at least 3 % of a company's postings (minimum 4) was removed as boilerplate, then narrow keyword patterns were counted per posting.
3. **Interview reports.** Third-party guides and candidate reports, used only for topics that several reports share.
4. **Mapping.** Every topic below is given an owner chapter or a stated reason for exclusion. Where a topic had no owner, the outline was changed.

## Known weaknesses

- **DeepMind is not in the counts.** Its board could not be downloaded. Only one page of Google Careers titles and search results were seen, and those are where the robotics, diffusion and science roles appeared, so the counts below understate them.
- **Mistral is missing.** Its board could not be reached.
- **A snapshot.** One week of open roles shows who is hiring now, not what matters most.
- **Keyword matching.** It counts mentions, not depth, and the title filter drops some roles. Robotics engineering postings, for example, were mostly filtered out.
- **Course pages were read through a summarising fetch tool**, so lists may be condensed or paraphrased. CS224N's was explicitly condensed. CS229 showed only top-level topics, as its schedule requires a login.
- **Old or partial pages.** CS329S's schedule dates from about 2022 and CS236's from 2023. Harvard CS 2881R was seen only through a secondary listing, not its official syllabus.
- **No graph-ML course was checked,** and only one robotics course in detail.
- **Interview evidence is the weakest.** No official guide from any lab was found. Reports conflict on the count and order of rounds.

## Job-scan results

208 core postings, keyword present in posting text:

| Topic | Postings | % | | Topic | Postings | % |
|---|---|---|---|---|---|---|
| Python | 108 | 52 | | statistics | 24 | 12 |
| evals / benchmarks | 84 | 40 | | RL environments | 20 | 10 |
| RL | 81 | 39 | | multimodal | 18 | 9 |
| agents | 77 | 37 | | tool use / MCP | 18 | 9 |
| inference / serving | 73 | 35 | | interpretability | 16 | 8 |
| safety / misuse | 69 | 33 | | privacy / DP | 14 | 7 |
| post-training / fine-tuning | 64 | 31 | | life / physical science | 13 | 6 |
| distributed systems | 57 | 27 | | bio / cyber risk | 13 | 6 |
| reasoning | 47 | 23 | | retrieval / embeddings | 10 | 5 |
| PyTorch | 46 | 22 | | forecasting / time series | 9 | 4 |
| alignment | 45 | 22 | | multi-agent | 9 | 4 |
| distributed / large-scale training | 45 | 22 | | computer use | 8 | 4 |
| monitoring / MLOps | 43 | 21 | | computer vision (strict) | 7 | 3 |
| security / adversarial | 42 | 20 | | video | 7 | 3 |
| TPU / accelerators | 39 | 19 | | interconnect / RDMA | 6 | 3 |
| GPU | 38 | 18 | | memory / long context | 6 | 3 |
| kernels / low-level | 37 | 18 | | Bayesian / uncertainty | 6 | 3 |
| recommendation / ranking | 36 | 17 | | audio / speech | 6 | 3 |
| A/B + causal | 35 | 17 | | cost / capacity | 4 | 2 |
| data pipelines | 32 | 15 | | automated AI research | 3 | 1 |
| Rust | 32 | 15 | | math / formal proof | 3 | 1 |
| pretraining | 29 | 14 | | chip design | 2 | 1 |
| Kubernetes | 27 | 13 | | robotics | 1 | 0 |
| JAX | 27 | 13 | | image gen / diffusion | 1 | 0 |
| C++ | 26 | 12 | | 3D, world models, graph networks | 0 | 0 |
| model behaviour | 26 | 12 | | classical ML (trees), learning theory | 0 | 0 |
| human / synthetic data | 24 | 12 | | | | |

## What the audit changed

- Evaluation went from a few chapters to half of Book 11, and Research Craft merged into it.
- Post-training became the largest LLM book, adding RL environments, human data and model behaviour.
- Book 17 became the largest book in the series, on the strength of the safety and security counts.
- Book 16 now also serves applied AI roles, which were excluded from the counts but appear as very common titles.
- JAX gets real coverage (Book 3, Book 8), and Rust and C++ are used for systems work.
- Book 21 centres on implementing and debugging, and Book 20 adds paper discussion and project deep dives.
- Trees stay in Book 2 despite zero hits at the labs, because they matter outside the labs and the user asked for them. Symbolic AI stays short.
- Hierarchical RL had no owner when this table was built, so Book 4 ch. 23 took it.

## Topic-to-owner table

`B5 ch7` means Book 5, chapter 7.

### Stanford CS336 (Spring 2026)

| Topic | Owner |
|---|---|
| Tokenisation | B5 ch3 |
| PyTorch, einops | B3 ch2, B1 ch8 |
| Resource accounting (FLOPs, memory, arithmetic intensity) | B5 ch12, B7 ch5 |
| Architectures, hyperparameters | B5 ch14, B5 ch15 |
| Attention alternatives | B5 ch17 |
| Mixture of experts | B5 ch18 |
| GPUs, TPUs | B7 ch3, B7 ch4 |
| Kernels, Triton, FlashAttention kernel | B7 ch10, B7 ch11, B7 ch14 |
| Parallelism | B8 ch3, B8 ch4 |
| Scaling laws, fitting one | B6 ch18, B6 ch20 |
| Inference | B10 ch1 |
| Evaluation | B11 ch1 |
| Data sources | B6 ch2 |
| Filtering, deduplication, mixing, synthetic data | B6 ch4, B6 ch5, B6 ch6, B6 ch7 |
| Raw crawl to training data | B6 ch9 |
| SFT, RLHF, DPO | B9 ch2, B9 ch6, B9 ch9 |
| Verifiable-reward RL | B9 ch16 |
| Alignment, multimodality | B17 ch10, B13 ch22 |

### Stanford CS224N (Winter 2026)

| Topic | Owner |
|---|---|
| History of NLP | B18 ch1, B18 ch3 |
| Word vectors | B5 ch2 |
| Backpropagation | B3 ch4 |
| Language models, RNNs | B5 ch1, B3 ch18 |
| Transformers, GPT implementation | B5 ch8, B5 ch13 |
| Prompting, parameter-efficient fine-tuning | B16 ch2, B9 ch3 |
| Agents, tool use, RAG | B16 ch13, B16 ch14, B16 ch7 |
| Benchmarking and evaluation | B11 ch4 |
| Reasoning | B9 ch15 |
| Tokenisation and multilinguality | B5 ch4 |
| Interpretability | B17 ch1 |
| Social impacts | B15 ch12, B18 ch13 |
| Multimodality | B13 ch22 |
| Dependency parsing | Excluded: classical NLP task of little use for the target roles; tagging is covered in B2 ch23 |

### Stanford CS231N (Spring 2026)

| Topic | Owner |
|---|---|
| Linear classifiers | B2 ch7 |
| Regularisation, optimisation | B3 ch13, B3 ch11 |
| Neural networks, backpropagation | B3 ch7, B3 ch4 |
| CNNs and architectures | B3 ch16, B3 ch17 |
| RNNs, attention, transformers | B3 ch18, B3 ch19, B3 ch20 |
| Detection, segmentation, visualising | B14 ch2, B14 ch3, B14 ch5 |
| Video understanding | B14 ch4 |
| Large-scale distributed training | B8 ch1 |
| Self-supervised learning | B3 ch24, B3 ch25 |
| Generative models | B12 ch1 |
| 3D vision | B14 ch7, B14 ch9 |
| Vision and language | B13 ch21, B13 ch22 |
| World modelling | B14 ch20 |
| Human-centred AI | Excluded as a topic; fairness and governance are in B15 ch12 |

### Stanford CS229 (Summer 2026, top-level topics only)

| Topic | Owner |
|---|---|
| Generative learning | B1 ch22, B2 ch21 |
| Parametric and non-parametric learning | B2 ch6, B2 ch11 |
| Clustering, dimensionality reduction | B2 ch19, B2 ch20 |
| Learning theory, bias-variance, practical advice | B2 ch28, B2 ch8, B3 ch14 |
| Reinforcement learning, adaptive control | B4 ch2, B14 ch13 |

### Berkeley CS285 (Spring 2026)

| Topic | Owner |
|---|---|
| Behavioural cloning | B4 ch14 |
| RL basics | B4 ch2 |
| Policy gradients, advanced policy gradients | B4 ch9, B4 ch11 |
| Actor-critic | B4 ch10 |
| Value-based RL, Q-learning in practice | B4 ch7, B4 ch8 |
| Variational inference | B2 ch25 |
| VI in RL, control as inference | B4 ch22 |
| LLM RL | B9 ch8, B9 ch16 |
| Model-based RL | B4 ch18 |
| Offline RL | B4 ch20 |
| Exploration | B4 ch1, B4 ch21 |
| RL theory | B4 ch25 |
| Multi-task RL | B4 ch23 |

### MIT 6.5940 (Fall 2026)

| Topic | Owner |
|---|---|
| Pruning and sparsity | B10 ch4 |
| Quantisation, LLM deployment | B10 ch3, B10 ch8 |
| Neural architecture search | B10 ch5 |
| Knowledge distillation | B9 ch27 |
| GPU basics | B7 ch3 |
| LLM post-training | B9 ch1 |
| Long-context LLMs | B5 ch21 |
| Vision transformers | B13 ch20 |
| Diffusion models | B12 ch12 |
| Distributed training | B8 ch3 |
| Efficient inference in production | B10 ch9 |
| Microcontrollers (TinyML) | Excluded: on-device inference is covered in B10 ch22; microcontroller scale is far from the target roles |

### MIT 6.S184 (2026) and Stanford CS236 (2023)

| Topic | Owner |
|---|---|
| Autoregressive models | B12 ch2 |
| Maximum likelihood, VAEs | B12 ch3 |
| Discrete latent variables | B12 ch4 |
| Normalising flows | B12 ch5 |
| GANs | B12 ch7 |
| Energy-based models | B12 ch9 |
| Score functions and score matching | B12 ch10 |
| SDEs, Fokker–Planck | B12 ch13 |
| Flow matching | B12 ch15 |
| Discrete diffusion | B12 ch17 |
| Latent spaces, network architectures | B12 ch19, B12 ch20 |
| Classifier-free guidance | B12 ch21 |
| Evaluating generative models | B12 ch24 |

### Stanford CS329S (about 2022)

| Topic | Owner |
|---|---|
| Understanding ML in production | B15 ch1 |
| Data systems, feature engineering | B15 ch2 |
| Training data | B15 ch4 |
| Model selection, offline evaluation | B15 ch27, B2 ch9 |
| Deployment | B15 ch5 |
| Failures, distribution shift, monitoring | B15 ch10, B15 ch7, B15 ch8 |
| Continual learning | B15 ch9 |
| Time-series forecasting, graph networks | B15 ch24, B14 ch22 |
| Fairness, security, governance | B15 ch12, B17 ch25 |
| ML infrastructure and platform | B15 ch11 |
| Integrating ML into business | B16 ch26, B16 ch27 |

### Cornell CS4756 (Spring 2026)

| Topic | Owner |
|---|---|
| Robotic control | B14 ch13 |
| MDPs, imitation, Q-learning, policy gradients | B4 ch2, B4 ch14, B4 ch5, B4 ch9 |
| Model predictive control | B14 ch14 |
| Dynamics learning | B4 ch18 |
| Reward shaping and learning | B4 ch15 |
| Simulation | B14 ch16 |
| Camera models | B14 ch1 |
| 2D and 3D representations | B14 ch2, B14 ch8 |
| State estimation | B14 ch15 |
| Visuomotor policy learning | B14 ch17 |
| Transfer, multi-task | B14 ch18, B4 ch23 |
| Transformer policies | B14 ch19 |
| Hierarchical decision-making | B4 ch23 |

### Harvard CS 2881R and other AI safety courses (secondary listings)

| Topic | Owner |
|---|---|
| Adversarial robustness and jailbreaks | B17 ch25, B17 ch20 |
| Content policies | B9 ch23 |
| Recursive self-improvement, automated research | B11 ch27, B17 ch16 |
| Scalable oversight | B17 ch14 |
| Mechanistic interpretability | B17 ch4 |
| Cyber and bio risk, evaluation method only | B17 ch31 |

### NeurIPS 2026 topic list

| Topic | Owner |
|---|---|
| Computer vision | B14 ch2 |
| Language and multimodal language models | B5 ch13, B13 ch22 |
| Robotics, embodied systems | B14 ch12 |
| Physical sciences | B14 ch25, B14 ch26 |
| Health and biotechnology | B14 ch24, B14 ch27 |
| Creative applications | B12 ch21, B13 ch18 |
| Socio-technical aspects | B15 ch12, B18 ch13 |
| Decision-making, RL, control | B4 ch2, B14 ch13 |
| Generalisation and multi-task learning | B3 ch27, B4 ch23 |
| Optimisation | B1 ch25, B3 ch11 |
| Probabilistic methods | B2 ch25 |
| Network science | B14 ch22 |
| Data-centric AI | B6 ch4 |
| SysML infrastructure | B7 ch1, B8 ch1 |
| Theory | B2 ch28, B3 ch28 |
| Deep learning | B3 ch7 |
| General machine learning | B2 ch5 |
| AI for sustainability | Excluded as a topic; weather models are in B14 ch26 |
| AI for social sciences | Excluded: outside the goal |
| Neuroscience and cognitive science | Excluded: outside the goal |
| Human interaction in AI systems | Excluded as a research field; practical latency and agent design are in B16 ch24 and B16 ch14 |

### Job scan and role titles

| Topic | Owner |
|---|---|
| Evals, benchmarks | B11 ch4, B11 ch6 |
| Agents | B16 ch13 |
| Inference, serving | B10 ch9 |
| Safety, misuse, safeguards | B17 ch18, B17 ch19 |
| Post-training | B9 ch1 |
| Distributed systems | B8 ch2 |
| Large-scale training, run health | B8 ch20, B6 ch14 |
| Monitoring, MLOps | B15 ch8 |
| Security, adversarial | B17 ch21, B17 ch25 |
| Accelerators, GPU | B7 ch4, B7 ch3 |
| Kernels, compilers, ML frameworks | B7 ch9, B7 ch16, B7 ch19 |
| Recommendation, ranking, personalisation | B15 ch15, B15 ch16, B15 ch17 |
| A/B tests, experimentation, causal | B15 ch22, B15 ch23 |
| Data pipelines, data platforms | B6 ch9 |
| Python, PyTorch, JAX | B3 ch1, B3 ch2, B3 ch3, B8 ch5 |
| Rust, C++ | B10 ch16 |
| Kubernetes | B8 ch16 |
| Model behaviour | B9 ch23, B9 ch24 |
| Human data, synthetic data | B9 ch12, B9 ch13, B6 ch7 |
| Statistics | B1 ch21, B11 ch2 |
| RL environments | B9 ch19 |
| Tool use, MCP | B16 ch14, B16 ch15 |
| Interpretability | B17 ch1 |
| Privacy, differential privacy | B17 ch28, B17 ch29 |
| Life and physical sciences | B14 ch24, B14 ch25 |
| Retrieval, embeddings, web search | B5 ch5, B16 ch10, B15 ch18 |
| Forecasting | B15 ch24, B15 ch25 |
| Multi-agent | B16 ch19, B4 ch24 |
| Computer use | B16 ch18, B9 ch26 |
| Interconnect, RDMA | B7 ch21 |
| Memory, long context | B16 ch11, B5 ch21 |
| Bayesian methods, calibration | B2 ch24, B2 ch27 |
| Audio, speech | B13 ch7, B13 ch12, B13 ch14 |
| Video | B13 ch1 |
| Cost, capacity | B10 ch15, B10 ch24, B7 ch27 |
| Automated AI research | B11 ch27 |
| Formal proof, mathematics | B9 ch18, B5 ch26 |
| Chip design, performance modelling | B7 ch25, B7 ch24 |
| Linux kernel, operating systems | B7 ch23 |
| Data centres, power | B7 ch26 |
| Research tools and productivity | B8 ch22, B8 ch25 |
| Ads, monetisation | B15 ch19 |
| Data scientists on AI products | B15 ch26 |
| Chain-of-thought monitoring | B17 ch13 |
| Oversight, control | B17 ch14, B17 ch15 |
| Threat modelling, enforcement | B17 ch18, B17 ch23 |
| Applied AI engineers, customer work | B16 ch26 |
| Classical ML (trees) | B2 ch13, B2 ch16 |
| Learning theory | B2 ch28 |
| Robotics, world models | B14 ch12, B14 ch20 |
| 3D | B14 ch7 |
| Graph networks | B14 ch22 |

### Interview reports (third-party)

| Topic | Owner |
|---|---|
| Implementing and debugging a transformer | B21 ch4, B21 ch6 |
| Adding a KV cache | B10 ch2, B21 ch4 |
| Debugging ML code | B3 ch14, B21 ch6 |
| Distributed coding such as `all_gather` | B8 ch2, B21 ch7 |
| Key-value serialisation, state management | B21 ch7 |
| Algorithms such as binary search | B21 ch9 |
| Information theory, statistics | B1 ch23, B19 ch5, B19 ch6 |
| ML system design | B15 ch27, B20 ch16 |
| Paper discussion | B20 ch21 |
| Project deep dive | B20 ch22 |
| Behavioural and values rounds | B20 ch24, B20 ch25 |

## Sources

Courses:
- [Stanford CS336](https://cs336.stanford.edu/)
- [Stanford CS224N](https://web.stanford.edu/class/cs224n/)
- [Stanford CS231N](https://cs231n.stanford.edu/schedule.html)
- [Stanford CS229](https://cs229.stanford.edu/)
- [Berkeley CS285](https://rail.eecs.berkeley.edu/deeprlcourse/)
- [MIT 6.5940](https://hanlab.mit.edu/courses/2026-fall-65940)
- [MIT 6.S184](https://diffusion.csail.mit.edu/2026/)
- [Stanford CS329S](https://stanford-cs329s.github.io/syllabus.html)
- [Stanford CS236](https://deepgenerativemodels.github.io/syllabus.html)
- [Cornell CS4756](https://www.cs.cornell.edu/courses/cs4756/2026sp/)
- [Harvard CS 2881R listing](https://www.beri.net/learning/harvard-cs2881r-ai-safety-fall-2026)
- [UMass CS 690S](https://people.cs.umass.edu/~sniekum/classes/LFH-S2/desc.php)
- [NeurIPS 2026 call for papers](https://neurips.cc/Conferences/2026/CallForPapers)

Job boards (all accessed 2026-11-05):
- [Anthropic](https://boards-api.greenhouse.io/v1/boards/anthropic/jobs?content=true)
- [OpenAI](https://api.ashbyhq.com/posting-api/job-board/openai)
- [xAI](https://boards-api.greenhouse.io/v1/boards/xai/jobs?content=true)
- [Cohere](https://api.ashbyhq.com/posting-api/job-board/cohere)
- [Scale](https://boards-api.greenhouse.io/v1/boards/scaleai/jobs?content=true)
- [DeepMind on Google Careers](https://www.google.com/about/careers/applications/jobs/results?company=DeepMind), including [Pretraining](https://www.google.com/about/careers/applications/jobs/results/142611399284007622-research-engineer-gemini-large-scale-pretraining-deepmind?sort_by=date), [Gemini Omni](https://www.google.com/about/careers/applications/jobs/results/75480114480980678-research-engineer-gemini-omni-deepmind?company=DeepMind&page=2) and [Robotics RL](https://www.google.com/about/careers/applications/jobs/results/90064879599133382-research-scientist-robotics-rl-deepmind)

Interview reports (third-party, low confidence):
- [Aced guide to OpenAI research engineer interviews](https://www.aced.io/guides/openai-research-engineer-interview-guide)
- [DataInterview on Anthropic research engineers](https://www.datainterview.com/blog/anthropic-research-engineer-interview), seen only through search results
- [CleverPrep on OpenAI research engineers](https://www.cleverprep.com/companies/openai/research-engineer)
