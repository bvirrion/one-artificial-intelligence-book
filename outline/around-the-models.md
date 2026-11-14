# Books 16–19 — Agents, Alignment, Safeguards, Industry

Pages are all-in (chapter + its share of solutions). Each book adds ~20 pages of front and back matter. Bracketed numbers are planned paper files. Each part closes with a project chapter, except where Book 19 says otherwise.

---

## One Artificial Intelligence Book 16 — Agents and Applications (~443 pp)

The book for the applied AI engineer. It ages fastest, so product names and API details stay in `dated` boxes. Tutorials use the running project's own model or recorded responses, so they run with no paid API.

**Part I — Building on a model**

1. **Calling a model well** (15 pp) — Messages, parameters, retries, tokens and cost.
2. **Prompting** (15 pp) — What moves results when tested against an eval, and common advice that does not. [1]
3. **Context engineering** (15 pp) — Deciding what the model sees: ordering, compaction, budgets.
4. **Structured outputs** (15 pp) — Schemas, validation, repair loops.
5. **Testing LLM features** (15 pp) — Recalling Book 11: evals as the development loop of an application.
6. **Project: an extraction service** (20 pp) — Extract fields from messy documents with an eval that gates every prompt change.

**Part II — Retrieval and memory**

7. **Indexing documents** (15 pp) — Chunking, metadata, hybrid indexes, recalling Book 5. [1]
8. **Reranking and query rewriting** (15 pp) — Second-stage models, measuring the lift. [1]
9. **When RAG fails** (16 pp) — Staged failures: retrieved but ignored, stale, or cited wrongly.
10. **Web search and structured retrieval** (15 pp) — Live search as a tool, source quality, attributing answers. [1]
11. **Memory** (15 pp) — What to save across sessions, retrieval, forgetting, privacy. [1]
12. **Project: RAG over the One Course books** (20 pp) — Answer with citations over the corpus, scored by a retrieval and answer eval.

**Part III — Agents**

13. **The agent loop** (16 pp) — A model, tools and a stopping rule in fifty lines. [1]
14. **Designing tools** (15 pp) — Names, schemas, errors a model can act on.
15. **Connecting tools with MCP** (15 pp) — The protocol, a small server, trust boundaries.
16. **Planning and long tasks** (15 pp) — Plans, checkpoints, recovery from a wrong turn. [1]
17. **Coding agents** (16 pp) — Reading repos, editing, running tests, knowing when to stop. [1]
18. **Computer use** (15 pp) — Screens as input, actions as output, on a sandboxed desktop. [1]
19. **Multi-agent systems** (15 pp) — Delegation, shared state, and whether more agents are worth their cost. [1]
20. **Sandboxes and permissions** (15 pp) — Isolation, approvals, least privilege for agents; attacks stay in Book 18.
21. **Project: a coding agent on a toy repo** (20 pp) — An agent that fixes planted bugs, scored by your Book 11 suite.

**Part IV — In the real world**

22. **Reliability for agents** (15 pp) — Retries, idempotence, tracing a long run.
23. **Cost control** (15 pp) — Model routing, caching, budgets.
24. **Latency** (15 pp) — Where the time goes, streaming, perceived speed.
25. **Prompt, retrieve or fine-tune** (15 pp) — A decision procedure tested on one problem three ways.
26. **Working with customers** (15 pp) — Discovery, success criteria, and moving from demo to production.
27. **Measuring impact** (15 pp) — Showing what an AI system changed, using the methods of Book 15.
28. **Project: an applied deployment** (20 pp) — Take one simulated customer problem from discovery through evals to a rollout report.

---

## One Artificial Intelligence Book 17 — Interpretability and Alignment (~273 pp)

The first half of what was planned as one book, split at its part boundary (user, 2026-11-13); the second half is Book 18. It teaches evaluation and defence methods, never hazardous biological, chemical or cyber content. Debates are presented with their strongest evidence on each side, and every lab is held to the same sourcing standard.

**Part I — Interpretability**

1. **What interpretability tries to do** (15 pp) — Claims and how to test them; the tools on your running model.
2. **Probes** (15 pp) — Linear probes on activations, and the gap between decodable and used. [2]
3. **Activation patching** (16 pp) — Causal interventions, finding where a fact is carried. [2]
4. **Circuits** (16 pp) — Reverse-engineering a small behaviour end to end. [2]
5. **Superposition** (16 pp) — More features than dimensions, shown in a toy model. [1]
6. **Sparse autoencoders** (18 pp) — Train one, read features, assess how good they are. [2]
7. **Transcoders and attribution graphs** (15 pp) — Tracing computation through learned features. [2]
8. **The limits of interpretability** (15 pp) — Illusions, failed sanity checks, what remains unexplained. [2]
9. **Project: find a planted backdoor** (20 pp) — Plant a trigger in the running model, then find it using only interpretability tools.

**Part II — Alignment**

10. **The alignment problem** (15 pp) — Specification, generalisation, and the difference between them, in small trained examples. [2]
11. **Reward hacking at scale** (15 pp) — What is publicly documented, recalling Book 9. [2]
12. **Deceptive behaviour: the evidence** (16 pp) — Published experiments, what they show and do not, with the debate on each side. [3]
13. **Chain-of-thought monitoring** (15 pp) — When reasoning text reflects the computation, and how fragile that is. [2]
14. **Scalable oversight** (16 pp) — Debate, recursive methods, weak-to-strong generalisation. [3]
15. **AI control** (15 pp) — Assuming a model may be untrustworthy and limiting the harm by design. [1]
16. **Automated alignment research** (15 pp) — Using models on the problem, and how to check them. [1]
17. **Project: monitor a model's reasoning** (20 pp) — Train the running project to hide a shortcut, then test what a monitor catches.

---

## One Artificial Intelligence Book 18 — Safeguards, Security and Privacy (~238 pp)

The second half of the old Book 17 (user, 2026-11-13): it defends the models that Books 9, 16 and 17 build and study, and recalls Book 17's probes and monitors where it uses them. It teaches evaluation and defence methods, never hazardous biological, chemical or cyber content. Debates are presented with their strongest evidence on each side, and every lab is held to the same sourcing standard.

**Part I — Safeguards**

1. **Threat modelling** (15 pp) — Who misuses models and how, stated at a level for defenders.
2. **Safety classifiers** (15 pp) — Input and output filters, thresholds, false-positive cost. [1]
3. **Jailbreaks** (16 pp) — Attack classes on your own tiny model, and how robustness is measured. [2]
4. **Prompt injection and agent security** (16 pp) — Untrusted data as instructions, and defences tested in your own agent. [2]
5. **Red-teaming** (15 pp) — Manual and automated, turning findings into evals. [2]
6. **Monitoring and enforcement at scale** (15 pp) — Detecting abuse across accounts with privacy limits.
7. **Project: attack and harden your agent** (20 pp) — Prompt-inject your Book 16 agent, add defences, measure the residual rate.

**Part II — Security, privacy and frontier risk**

8. **Adversarial examples** (15 pp) — Attacks on vision and text models, adversarial training. [2]
9. **Poisoning and backdoors** (15 pp) — How little data can change a model, and what defends against it. [2]
10. **Model extraction and weight security** (15 pp) — Stealing through an API, protecting weights. [1]
11. **Memorisation and privacy attacks** (15 pp) — Membership inference, training-data extraction on your own model. [2]
12. **Differential privacy and federated learning** (16 pp) — DP-SGD and federated averaging, measured on utility. [2]
13. **Frontier safety frameworks** (15 pp) — Published lab frameworks compared on the same questions, in `dated` boxes. [1]
14. **Dangerous-capability evaluations** (15 pp) — Eval design, thresholds and uplift studies as method only, with no hazardous content. [1]
15. **Project: the privacy-utility curve** (20 pp) — DP-SGD on the running project, attacked with your own membership test.

---

## One Artificial Intelligence Book 19 — The Industry (~373 pp)

Reference book with the fewest tutorials, and the one exception to the part-closing rule: only Parts II and IV close with projects. Tables come from public data as small derived tables, with no individual's pay and no named private firm practice without a source. Everything volatile sits in `dated` boxes.

**Part I — History**

1. **From Dartmouth to expert systems** (15 pp) — The early decades, two funding winters and why they happened.
2. **The statistical turn and the neural revival** (15 pp) — How data, GPUs and benchmarks changed the field. [1]
3. **The transformer era** (15 pp) — From attention to large language models. [1]
4. **The scaling record** (15 pp) — Public compute, data and cost over time as derived tables.

**Part II — The field**

5. **Kinds of lab** (15 pp) — Frontier labs, open-model labs, big-tech labs, startups and academia: how they differ, from public sources.
6. **Open and closed models** (15 pp) — The licences, the trade-offs, the debate on each side.
7. **The economics of compute** (16 pp) — Training and serving costs, utilisation, what public filings reveal.
8. **The hardware supply chain** (15 pp) — Foundries, memory, power; concentration and constraint.
9. **Data markets** (15 pp) — Licensing deals, human-data vendors, RL-environment suppliers.
10. **Business models** (15 pp) — APIs, subscriptions, ads, enterprise deployment.
11. **Project: a cost model of a training run** (20 pp) — A public-data model of one run and of one year of serving, with sensitivity analysis.

**Part III — The rules**

12. **The EU AI Act** (15 pp) — Risk tiers and general-purpose model duties, in `dated` boxes.
13. **Regulation elsewhere** (15 pp) — US, UK, China and others, stated neutrally.
14. **Copyright and training data** (16 pp) — The legal questions, the cases, what is settled and what is not, in `dated` boxes.
15. **Privacy and liability** (15 pp) — Personal data in models, who answers for an output.
16. **Standards and voluntary commitments** (15 pp) — Model cards, system cards, evaluations by third parties.

**Part IV — Careers**

17. **The map of roles** (16 pp) — What each role does day to day, taken from public postings, and where each book in this series applies.
18. **Research scientist** (15 pp) — The work, the evidence hiring looks for, publication and alternatives.
19. **Research engineer** (15 pp) — Pretraining, post-training and evals roles.
20. **Infrastructure, kernels and inference engineers** (15 pp) — Systems paths into a lab from outside ML.
21. **Applied AI and data science** (15 pp) — Customer-facing and product roles.
22. **Building a public record** (15 pp) — Reproductions, open-source work and writing as evidence of ability.
23. **Choosing a team** (15 pp) — Questions to ask, compensation structure from public data, with no individual's pay.
24. **Project: your portfolio plan** (20 pp) — Choose a target role and assemble this series' projects into a public portfolio.
