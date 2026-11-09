# 14. Norms and Activations --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** Three small changes that large models adopted. Run one at a time on our corpus, with seed noise as the floor, at least one of them will do nothing we can measure. That's the point of measuring.
- **Sections.** Measuring a small change; RMSNorm; Gated units; Weight tying; Equal budgets.
- **Defines.** RMSNorm; gated linear unit; SwiGLU; weight tying.
- **Uses (defined elsewhere).** layer normalisation (B3 ch. 10); SiLU and GELU (B3 ch. 7); seed variance (B11 ch. 18, forward); transformer block (ch. 8); parameter count (ch. 12).
- **Listing arc.** s01_noise: baseline SMALL-size run with three seeds: the floor; s02_rmsnorm_formula: LayerNorm against RMSNorm on a tensor: what is removed; s03_rmsnorm: swap in; time per step (MEASURED); loss, three seeds; s04_gelu_relu: ReLU, GELU: what changes; s05_glu: a gate, two branches multiplied; s06_swiglu_unbudgeted: 4d hidden: more parameters, better score? the failure; s07_swiglu_budgeted: 8/3 d hidden: same parameters: the fair score; s08_tying: head.weight = token.weight; parameters saved; s09_tying_init: what the scale at first loss does (first loss check earns its keep); s10_tying_state: state_dict stores both names; saving and reloading breaks the tie if done naively; s11_table: each change alone, three seeds, with parameters and time; and all together
- **Staged failures.** wrong: comparing SwiGLU at 4d against GELU at 4d: wins on parameters, not on architecture; wrong: reloading a tied model the naive way splits the tie: same loss now, diverges under further training; crashes: tying when head and embedding shapes differ; nolearn: first loss far above ln n_v after tying with the wrong init, if real
- **Paper files.** Zhang and Sennrich 2019, Root Mean Square Layer Normalization
- **Figures.** chart: gain of each change with seed range; schematic: GLU branches; chart: parameters and time per change
- **Lab components.** lab/modern.py begins here: RMSNorm, SwiGLU classes; assembled at ch. 20
- **Data.** base corpus
- **Weekend problem.** Which change earned its keep? The named result is the noise-adjusted gain table: each change's gain over seed spread, with its cost in parameters and time. Interview angles: why RMSNorm, SwiGLU's width, tying and vocabulary size.
- **Facts to verify.** Zhang and Sennrich 2019, arXiv 1910.07467; Shazeer 2020, arXiv 2002.05202 GLU variants; Dauphin et al. 2017 gated convolution; Press and Wolf 2017, arXiv 1608.05859; Inan et al. 2017 tying; Touvron et al. 2023, arXiv 2302.13971 (which public models use which): dated

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Zhang and Sennrich 2019, "Root Mean Square Layer Normalization", arXiv 1910.07467 (NeurIPS 2019): hypothesise that re-scaling invariance, not re-centering, explains LayerNorm's success; RMSNorm divides by the root mean square, with a gain; "comparable performance against LayerNorm but reduces the running time by 7%~64% on different models" | arXiv PDF v1 | https://arxiv.org/pdf/1910.07467v1 | 2026-11-06 | abstract; section 1 | sections 2, dat:lm:norms:public |
| F2 | Shazeer 2020, "GLU Variants Improve Transformer", arXiv 2002.05202: FFN_SwiGLU(x, W, V, W2) = (Swish_1(xW) * xV) W2, no biases; three matrices, so d_ff is reduced by a factor of 2/3 "to keep the number of parameters and the amount of computation constant" (d_ff 3072 -> 2048); Table 1 heldout log-perplexity at 65,536 steps: FFN_GELU 1.983 (0.005), FFN_SwiGLU 1.944 (0.010), FFN_ReLU 1.997 (0.005), four runs each "to measure inter-run variability"; at 524,288 steps GELU 1.679, SwiGLU 1.636; T5 base encoder-decoder, 12+12 layers, d_model 768, span filling on C4; fine-tuning on GLUE/SuperGLUE/SQuAD: "While the results are noisy, the new GLU-variants perform best on most of the tasks"; "we attribute their success, as all else, to divine benevolence" | arXiv PDF v1 | https://arxiv.org/pdf/2002.05202v1 | 2026-11-06 | section 2, eq. 6; section 3.1; Table 1; conclusion | section 3, dat:lm:norms:public, pap:lm:norms:shazeer |
| F3 | Dauphin, Fan, Auli and Grangier 2017, "Language Modeling with Gated Convolutional Networks", arXiv 1612.08083: h(X) = (X*W + b) (x) sigma(X*V + c), named Gated Linear Units (GLU) | arXiv PDF v3 | https://arxiv.org/pdf/1612.08083v3 | 2026-11-06 | section 2, eq. 1 | section 3 |
| F4 | Press and Wolf 2017, "Using the Output Embedding to Improve Language Models", arXiv 1608.05859: "When training language models, we recommend tying the input embedding and this output embedding"; weight tying can reduce neural translation models to less than half their size | arXiv PDF v3 | https://arxiv.org/pdf/1608.05859v3 | 2026-11-06 | abstract | section 4 |
| F5 | Inan, Khosravi and Socher 2017, "Tying Word Vectors and Word Classifiers: A Loss Framework for Language Modeling", arXiv 1611.01462: their framework leads to tying the input embedding and the output projection | arXiv PDF v3 | https://arxiv.org/pdf/1611.01462v3 | 2026-11-06 | abstract | section 4 |
| F6 | Touvron et al. 2023, "LLaMA: Open and Efficient Foundation Language Models", arXiv 2302.13971, section 2.2: pre-normalisation with RMSNorm (Zhang and Sennrich 2019); SwiGLU (Shazeer 2020) "with a dimension of 2/3 4d instead of 4d as in PaLM" | arXiv PDF v1 | https://arxiv.org/pdf/2302.13971v1 | 2026-11-06 | section 2.2, Architecture | dat:lm:norms:public |

## Not from a source

Every number about our models is measured by a step or an exercise script; the cached runs are `lm14-<variant>-seed<s>-40f8b0f81134` (variants.py) and `lm14-<a>+<b>-seed<s>-*` (pairs.py), small recipe, three seeds each. The `gpt` variant reproduces chapter 13's small seeds 1-3 (seed 1 digest 6a5b95086912).

## What the runs changed from the brief

- SwiGLU gains far more here than in Shazeer's paper: 0.114 at equal parameters (16 floors), against his 0.039 at 65,536 steps. The cause is not shown; printed as a guess only.
- RMSNorm's gain is a quarter of the floor (0.0017), and it is not faster: PyTorch's LayerNorm is one routine; both the lab's RMSNorm and `nn.RMSNorm` are about three times slower forward and backward on CPU (exercise 5).
- Tying loses 0.012 on every seed (paired standard error 0.0004).
- The three changes together gain 0.033 against a sum of 0.104. Exercise 6 runs the pairs (cached `lm14-<a>+<b>-*`): RMSNorm pairs add up within 0.004; SwiGLU + tying loses 0.072 against additivity, so with a tied head SwiGLU keeps 0.043 of its 0.114. Not explained.
- Pairing the seeds shrinks the standard error for SwiGLU and tying, not for the wide SwiGLU and all three (exercise 7).
- A tie is silently lost on `load_state_dict` into a fresh model; the reloaded model fits a batch faster (3.46 vs 3.69 after 20 steps).
