# 8. The Transformer Block --- brief and source ledger

## Brief

- **Kind.** lesson, 16 pp
- **Hook.** Chapter 7's head ties a bigram count. Three additions, one at a time, each run and each scored: which one actually breaks the tie? (Phase A scratch: d=64, h=2, N=2 reaches 2.97 where one head reached 3.63.)
- **Sections.** Why one head is stuck; A residual path; A feed-forward layer; Several heads; Normalisation before, not after; Stacking blocks.
- **Defines.** transformer block; pre-normalisation; post-normalisation; GPT.
- **Uses (defined elsewhere).** causal self-attention, causal mask (ch. 7); multi-head attention (B3 ch. 19); residual connection (B3 ch. 17); feed-forward layer (B3 ch. 20; this chapter still builds it step by step); layer normalisation (B3 ch. 10); GELU activation (B3 ch. 7); bigram baseline (ch. 6).
- **Listing arc.** s01_start: copy TinyGPT from s10 of ch. 7 at d=64, T=32 and rerun: 3.63 is the starting line (new file naming its source); s02_residual: x + attention(x); score; check the pilot's claim that the weight no longer has to leave the current token; s03_feed_forward: a position-wise MLP after attention, without residual; score; s04_ff_residual: residual around it too; score; s05_heads: split d into h heads, reshape and transpose, count parameters unchanged; s06_transpose_bug: the failure, assert_causal catches it; s07_post_norm: LayerNorm after each sub-layer as in the 2017 paper; score; s08_pre_norm: move it before; final norm before the head; score; s09_stack: N = 2, then N = 4 on the same 60 s budget; time per step grows linearly; s10_deep_no_res: N = 8 without residuals: the nolearn failure; s11_grad_norms: gradient norm per block with and without residuals, and post-norm against pre-norm: instrument the claim; s12_table: the whole ladder in one table with a second seed for each row; s13_block_module: the final Block class, the file ch. 13 packages (matches lab/gpt.py line for line)
- **Staged failures.** crashes: d not divisible by h: reshape error with the real message; wrong: reshape without transpose when recombining heads: shapes pass, positions mix, assert_causal fails, loss looks good or bad as it really is; nolearn: eight blocks, no residuals: loss stays near its start; wrong: LayerNorm over the wrong dimension (over positions, not features): runs, leaks across time, assert_causal catches it
- **Paper files.** Xiong et al. 2020, On Layer Normalization in the Transformer Architecture
- **Figures.** schematic: block with pre-norm paths; chart: validation loss for each addition, ladder with two seeds; chart: gradient norm by block, with and without residuals
- **Lab components.** Teaches the Block of lab/gpt.py, written before this chapter, as it stands
- **Data.** sample corpus (lab.data.load_sample)
- **Weekend problem.** Which addition earned its cost? From the ablation table and parameter counts to the named result, loss gained per parameter added, with seed noise as the floor. Interview angles: why pre-norm, what the MLP is for, why divide d among heads.
- **Facts to verify.** Vaswani 2017 post-norm placement (ledger F5 of ch. 7); Xiong et al. 2020, arXiv 2002.04745 (pre-norm); Radford et al. 2019 GPT-2 placement; He et al. 2016 identity mappings; Hendrycks and Gimpel GELU if named

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Vaswani et al. 2017 put layer normalisation after each sub-layer, around the residual: LayerNorm(x + Sublayer(x)) | Book 5 ch. 7 ledger F5; paper section 3.1 | https://arxiv.org/pdf/1706.03762 | 2026-11-05 | "followed by layer normalization" | section 5 |
| F2 | Xiong et al., "On Layer Normalization in the Transformer Architecture", ICML 2020 (PMLR 108), arXiv 2002.04745: Post-LN needs a learning-rate warm-up; at initialisation the expected gradients of parameters near the output are large for Post-LN; Pre-LN gradients are well behaved; Theorem 1: last-layer FFN gradient O(d sqrt(ln d)) for Post-LN, O(d sqrt(ln d / L)) for Pre-LN; measured: Post-LN last-FFN gradient norm stays near 1.6 as layers grow, Pre-LN decreases | arXiv PDF | https://arxiv.org/pdf/2002.04745 | 2026-11-05 | abstract; section 3.3 Theorem 1; section 3.4 "On Theorem 1" | section 5, s13, paper file |
| F3 | (OpenAI) GPT-2 moved layer normalisation to the input of each sub-block, like a pre-activation residual network, added a final layer normalisation after the last self-attention block, and scaled residual weights at initialisation by 1/sqrt(N) | Radford et al. 2019, "Language Models are Unsupervised Multitask Learners", section 2.3 | https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf | 2026-11-05 | "Layer normalization ... was moved to the input of each sub-block, similar to a pre-activation residual network"; "an additional layer normalization was added after the final self-attention block"; "by a factor of 1/sqrt(N)" | section 5, paper file |
| F4 | He et al. 2016, "Identity Mappings in Deep Residual Networks": with identity skip connections the forward and backward signals propagate directly from one block to any other | arXiv PDF | https://arxiv.org/pdf/1603.05027 | 2026-11-05 | abstract | section 2 |
| F5 | GELU is x Phi(x), Phi the standard Gaussian CDF (Hendrycks and Gimpel) | arXiv 1606.08415v5 | https://arxiv.org/pdf/1606.08415v5 | 2026-11-05 | abstract and section 2 | section 3 |

## Not from a source

Every loss, weight, gradient norm and count is printed by a step in `code/language-models/08-the-transformer-block/` and tested in its `tests/`. The explanation of why our gradient sizes are the reverse of Xiong's figure (small initial weights; a layer norm divides its backward gradient by its input's size) is ours and is marked "we think" in the text.

## What the runs changed from the brief

- The brief's hook (Phase A: N=2 reaches 2.97) is not what these settings give: N=2 scores 3.07 and N=4 3.03 on the 256 windows, 3.070 and 3.035 on all of validation. Chapter 6 then made back-off (3.011) the counting rung to beat, and no model of this chapter beats it on the sample. The text says so plainly.
- The residual and the feed-forward layer give 0.23 nats each; heads and the norm placement are within the seed noise (0.02) at one block; the feed-forward residual is slightly worse than none at one block with both seeds.
- With the residual and feed-forward layer, the weight on the current token falls to 0.003: attention looks only at the past; taught as a warning about reading attention maps.
- Xiong's depth dependence reproduces (post-norm flat, pre-norm falls 2.3x from N=2 to 16), but the sizes are reversed at the lab's 0.02 initialisation.
- The norm-over-positions bug leaks massively: 0.318 on all of validation, 4.53 at the last position.
- Eight blocks without residuals stop at 5.264, the unigram's score.
- Step numbering: the d-not-divisible crash got its own step (s06); the transpose bug is s07; s12 is the norm bug; a second-seed table (s14) replaces the brief's s12_table, and s15 checks the lab's Block by loading our weights.
- The 60-second budget for N = 2 and N = 4 became an equal-compute exercise (blocks times steps fixed).
