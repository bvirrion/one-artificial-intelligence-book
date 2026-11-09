# 9. Position --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** Delete the position embedding and shuffle the context: the prediction for the next token does not change at all, to the last digit. The model has been reading a bag of tokens, and it scores surprisingly well.
- **Sections.** A bag of tokens; Learned position; Sinusoids; Rotating queries and keys; Past the end of the block; What each costs.
- **Defines.** positional embedding; learned position embedding; sinusoidal position embedding; rotary position embedding.
- **Uses (defined elsewhere).** causal self-attention (ch. 7); transformer block (ch. 8); assert_causal (ch. 7); complex numbers or rotations (B1 ch. 3).
- **Listing arc.** s01_no_position: chapter GPT without position; score; s02_shuffle: permute the tokens before the last and print the last row of logits: unchanged within rounding; with a target at the last position only; s03_learned: back to the learned embedding; score; plot of its first components; s04_past_block: T+1 tokens: the crash; s05_sinusoid_table: formula as a table for T=32, d=8; wavelengths; s06_sinusoid_model: fixed buffer in place of the embedding; parameters saved; score; s07_copy_task: a synthetic task that needs position (copy the token k places back): learned and sinusoidal against none; s08_rotate: rotate pairs of a query and key by angle m*w; the score depends only on the distance, test it; s09_rope: RoPE in the attention module, heads kept; parameters; score; s10_rope_values: applied to values too: the failure; s11_extend: run all three at 2T without retraining: which still runs, and loss for each; s12_table: three schemes on sample and copy task with two seeds; honest: on prose at T=32 the gap may be small
- **Staged failures.** wrong: no position at all: decent loss, the shuffled prediction is identical; the test is the shuffle; crashes: IndexError at position T for the learned embedding; wrong: sinusoids or RoPE past the block: no error, loss degrades by a measured amount; wrong: rotating V as well as Q and K, or using absolute instead of relative offsets at continuation: finds its way into the score only at generation, say what is measured
- **Paper files.** Su et al. 2021, RoFormer: Enhanced Transformer with Rotary Position Embedding
- **Figures.** chart: sinusoid channels as a heatmap; schematic: rotating q and k, same angle between them; chart: loss past the block, three schemes
- **Lab components.** none: RoPE goes in lab/modern.py at ch. 20
- **Data.** sample corpus (lab.data.load_sample)
- **Weekend problem.** The rotation lemma: from a two-dimensional dot product to the named result, the distance-only property of rotary embeddings, then its count of saved parameters and the extrapolation table. Interview angles: why not concatenate, RoPE in a KV cache, learned limits.
- **Facts to verify.** Vaswani 2017 sinusoid formula; GPT-1 and GPT-2 learned positions (Radford 2018/2019); Su et al. 2021, arXiv 2104.09864; Press et al. 2021 ALiBi if named

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Vaswani et al. 2017, section 3.5: positional encodings are added to the input embeddings; PE(pos, 2i) = sin(pos/10000^(2i/d_model)), PE(pos, 2i+1) = cos(pos/10000^(2i/d_model)); the wavelengths form a geometric progression from 2 pi to 10000 * 2 pi; chosen because PE(pos+k) is a linear function of PE(pos), and because it "may allow the model to extrapolate"; learned positional embeddings gave "nearly identical results" (Table 3 row E) | arXiv PDF v7 | https://arxiv.org/pdf/1706.03762v7 | 2026-11-05 | section 3.5, quoted | sections 1, 3, 5 |
| F2 | Vaswani et al. 2017, section 3.4: in the embedding layers the weights are multiplied by sqrt(d_model) | arXiv PDF v7 | https://arxiv.org/pdf/1706.03762v7 | 2026-11-05 | section 3.4, "we multiply those weights by sqrt(d_model)" | section 3 |
| F3 | (OpenAI) Radford et al. 2018, "Improving Language Understanding by Generative Pre-Training", section 4.1: "We used learned position embeddings instead of the sinusoidal version proposed in the original work" | PDF | https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf | 2026-11-05 | section 4.1 Model specifications | section 2 |
| F4 | (OpenAI) Radford et al. 2019, GPT-2, section 2.3: the model "largely follows the details of the OpenAI GPT model"; context size increased from 512 to 1024 tokens | PDF | https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf | 2026-11-05 | section 2.3 | section 2 |
| F5 | Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding", arXiv 2104.09864 (v5, 2023): queries and keys are multiplied by a rotation matrix R_{Theta,m}; q_m^T k_n = x_m^T W_q R_{Theta,n-m} W_k x_n, so the score depends on the positions only through n - m; Theta = {theta_i = 10000^(-2(i-1)/d)}; R is orthogonal; the approach is multiplicative, unlike additive position embeddings; long-term decay of the inner product with relative distance; results: WMT 2014 English-German BLEU 27.5 against 27.3 for the Transformer-base baseline (Table 1); in place of BERT's position encoding, faster convergence of the masked-LM loss (section 4.2.3) | arXiv PDF v5 | https://arxiv.org/pdf/2104.09864v5 | 2026-11-05 | section 3.2 eq. (14)-(16); section 3.3 "Long-term decay"; Table 1; section 4.2.3 | sections 4, 6, paper file |
| F6 | Haviv et al. 2022, "Transformer Language Models without Positional Encodings Still Learn Positional Information", arXiv 2203.16634: causal LMs with no positional encoding are competitive; probes find an implicit notion of absolute position; the authors conjecture that the causal mask lets a token infer how many predecessors it has | arXiv PDF v2 | https://arxiv.org/pdf/2203.16634 | 2026-11-05 | abstract | section 1 |
| F7 | Chen et al. 2023, "Extending Context Window of Large Language Models via Position Interpolation", arXiv 2306.15595: Position Interpolation linearly down-scales the input position indices to match the original context window, rather than extrapolating beyond the trained length, and extends RoPE models with minimal fine-tuning (within 1000 steps) | arXiv PDF v2 | https://arxiv.org/pdf/2306.15595 | 2026-11-05 | abstract | exercise 8 |

## Not from a source

Every loss, count and difference is printed by a step or exercise in `code/language-models/09-position/` and tested in its `tests/`. The bag bound (2.113) is our simulation. The explanation of why RoPE degrades gradually past the block (new distances for far keys only) is ours. A rise of the loss over positions 24-31, shared by every scheme on the same 256 windows, was first explained as attention spreading its weight; ch. 10 measured every validation window and found no rise, so the text now attributes it to those windows.

## What the runs changed from the brief

- The hook holds exactly for one block only: the shuffle moves the last logits by 1.9e-6 (rounding). With two blocks the causal mask leaks order (0.17), which the text teaches with Haviv et al. The bag scores 3.42 against 3.11 for learned positions: 0.31 nats, not "surprisingly well" beyond beating the bigram.
- Sinusoids were used without Vaswani's sqrt(d) scaling of the token embedding; they still reach 3.13-3.14.
- Turning the values (the staged slip) does not hurt on windows of the training length (3.07 vs 3.09 one seed; 0.01 worse with two) and degrades LEAST past the block with both seeds (3.36 and 3.60 on positions 32-63 vs about 4.0 for RoPE). We did not expect it and have not found why; the text says so. The slip is detected by a shift test (in test_behaviour.py), not by a score; it does not break a KV cache.
- Past the block, every correct scheme is worse than no position (3.6): RoPE about 4.0, learned about 4.6 (64-row table, untrained rows), sinusoids 5.3-5.7. Vaswani's extrapolation hope fails at this size.
- The copy task is solved by every scheme with position (loss 0.000); the bag reaches 2.189 against its bound 2.113. Copy at k = 28 takes RoPE 105 steps vs 60 for the learned table (one seed).
- A linear probe finds no absolute position in the bag model's features, one or two blocks, trained or not (mean error 7.8-8.1 vs 8.00 for guessing the middle): Haviv's probe result does not reproduce at this size.
- Position interpolation without fine-tuning: past the block 3.37-3.39 (better than the bag), inside it 3.39-3.48 (worse than 2.99-3.25).
- Step arc: s03 is a two-block shuffle (not in the brief); the copy task is s08; the brief's s11_extend/s12_table became s12_extend/s13_table with a fifth row (RoPE with values) and a past-the-block column.
