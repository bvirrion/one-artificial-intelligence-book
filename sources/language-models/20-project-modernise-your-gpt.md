# 20. Project: Modernise Your GPT --- brief and source ledger

## Brief

- **Kind.** project, 20 pp
- **Hook.** Every modern part from this Part, added one at a time to our model. Each must beat the noise floor on our data to stay. Whatever survives is the modernised model; the base model stays as it is, because nine books depend on its bytes.
- **Sections.** The harness; One change at a time; Interactions; The decision; Why the base model doesn't change.
- **Defines.** accept rule.
- **Uses (defined elsewhere).** every ch. 14-18 term; rotary position embedding (ch. 9); ablation (B11 ch. 20, forward); seeds and variance (B11 ch. 18, forward).
- **Listing arc.** s01_harness: run(change, seed) returning val loss, time, parameters; cached under .lab-cache/; s02_noise: baseline with three seeds, at about 30 s per run; s03_rmsnorm: add; decide by written rule; s04_swiglu: add at equal parameters; s05_tying: add; s06_rope: add; s07_gqa: add; memory table; s08_interaction: order changed: does the decision flip?; s09_modern_config: lab/modern.py assembled; s10_final: SMALL-size comparison modern vs plain, longer run, three seeds; s11_mutants: harness mutants: reused seed across arms, evaluated on differing windows; s12_report: the decision table with costs; what would change at larger scale, with published evidence in a dated box
- **Staged failures.** wrong: different eval windows across arms: fake gain (mutant test); wrong: reusing one seed's result as if independent: narrows the noise floor; wrong: greedy order: changes that interact, a flip shown; nolearn: tying plus RMSNorm init interaction, if real
- **Figures.** chart: cumulative loss with error bars, one change at a time; chart: A/A difference histogram; table figure: decisions
- **Lab components.** lab/modern.py: ModernConfig(GPTConfig fields + norm, ff, tie, position, groups), ModernGPT(cfg): for books that want it. NOT the base model
- **Data.** base corpus; runs above the 5-minute chapter budget are stated plainly (about 15 runs at 30 s), cached
- **Weekend problem.** The modernisation decision: the named result, a written accept rule and its false-accept rate on A/A runs. Interview angles: how to test a change, what an A/A test gives, keeping a change that doesn't pay.
- **Facts to verify.** Published evidence for each change at scale (from ch. 14-18 ledgers); Nothing new unless cited

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | RMSNorm "achieves comparable performance against LayerNorm but reduces the running time by 7%~64% on different models" | Zhang and Sennrich 2019, "Root Mean Square Layer Normalization", arXiv 1910.07467 (ch. 14 F1) | https://arxiv.org/pdf/1910.07467v1 | 2026-11-06 | abstract | dat:lm:modern:scale |
| F2 | SwiGLU at equal parameters and computation (d_ff 3072 -> 2048): heldout log-perplexity at 65,536 steps FFN_GELU 1.983 (0.005), FFN_SwiGLU 1.944 (0.010); at 524,288 steps 1.679 and 1.636; T5 base, C4 span filling | Shazeer 2020, "GLU Variants Improve Transformer", arXiv 2002.05202 (ch. 14 F2) | https://arxiv.org/pdf/2002.05202v1 | 2026-11-06 | Table 1 | dat:lm:modern:scale |
| F3 | Weight tying "can reduce the size of neural translation models to less than half of their original size without harming their performance" | Press and Wolf 2017, arXiv 1608.05859 (ch. 14 F4) | https://arxiv.org/pdf/1608.05859v3 | 2026-11-06 | abstract, introduction | dat:lm:modern:scale |
| F4 | RoFormer on WMT 2014 English-German: BLEU 27.5 against 27.3 for Transformer-base | Su et al., "RoFormer", arXiv 2104.09864 (ch. 9 F5) | https://arxiv.org/pdf/2104.09864v5 | 2026-11-06 | Table 1 | dat:lm:modern:scale |
| F5 | T5-XXL with uptrained GQA-8: inference time 0.28 s and average 47.1, against MHA-XXL 1.51 s and 47.2, MQA-XXL 0.24 s and 46.6 | Ainslie et al. 2023, "GQA", arXiv 2305.13245 (ch. 16 F2) | https://arxiv.org/pdf/2305.13245v3 | 2026-11-06 | Table 1 | dat:lm:modern:scale |
| F6 | LLaMA: pre-normalisation with RMSNorm, SwiGLU with a dimension of 2/3 4d, rotary embeddings | Touvron et al. 2023, arXiv 2302.13971 (ch. 14 F6) | https://arxiv.org/pdf/2302.13971v1 | 2026-11-06 | section 2.2 | dat:lm:modern:scale |
| F7 | Released configs (ch. 19 F1, F5, F8): GPT-2 ties its head (code default), TinyLlama and OLMoE do not (tie_word_embeddings false); TinyLlama 4 key-value heads for 32 query heads | Hugging Face Hub configs, read in ch. 19 | https://huggingface.co/TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T/resolve/main/config.json | 2026-11-06 | the files | dat:lm:modern:scale |


## Not from a source

Every loss, gain, floor and time in the chapter is from the harness's cached runs on our corpus (`exercises/harness.py`, `.lab-cache/lm20-*`): 65 runs for the steps (62 at the grid recipe, 6 at the small recipe; 52 minutes of training) and 3 more for exercise 5. The comparisons with chapters 9, 14, 15, 16, 17 and 18 quote those chapters' printed outputs. The expected false-accept rate (2.3 %, one in 44) and the power figures are normal-theory arithmetic in `exercises/answers.py`. No dataset was downloaded.

## What the work changed from the brief

- The accept rule has two clauses. As first written it had one, the gain, and dropped grouped-query attention (cost 0.0104 against a floor of 0.0134) in both orders. The second clause, for changes made to save memory (GQA for the cache, tying for parameters), was added after that result; the chapter says so, prints both outcomes, and argues for the clause from what each change is for. Under both rules tying is dropped.
- No decision flipped between the two orders (the brief asked for "a flip shown"). The staged failure is instead the sum of single-change gains, 0.4112 against the measured 0.3450, and the chapter shows tying's cost moving sixfold with the base (0.0315 to 0.1817), with a floor at which the order would decide it (problem q. 12).
- The tying plus RMSNorm init interaction is not real with the lab's initialisation: the first losses of the four models lie within 0.016 of ln 528, and tying's cost on RMSNorm (0.0937) is within one and a half floors of its cost on LayerNorm (0.0754). It is an exercise, not a staged failure.
- No change is judged on time: the A/A runs of one model took 31 to 46 s on the shared laptop. An interleaved measurement (exercise 8) found the plain model and the kept set at 27 ms a step each.
- The floor at 1,500 steps (0.0134) is twice chapter 14's at 5,000 steps (0.0070); the null gains' mean, -0.0045, is 1.2 standard errors from zero. The A/A test was not repeated at 5,000 steps (20 runs of two minutes) because the kept set's gain there, 0.1614 on every seed within 0.017, could not be overturned by it.
- Chapter 17's recurrent mixers, chapter 18's experts and chapter 16's sliding window were left out of the five, each for the reason its own chapter measured (equal seconds; the copy task).
- The grid model has four heads, not chapter 15's two, so that two key-value groups exist.
