# 21. Long Context --- brief and source ledger

## Brief

- **Kind.** lesson, 16 pp
- **Hook.** Double the context, and the attention cost quadruples while the loss barely moves. Then ask about a fact planted 400 tokens back and the loss tells you nothing about the answer.
- **Sections.** What grows with length; A planted needle; Sparse attention; Compressed attention; Position limits; A practical account.
- **Defines.** needle test; sparse attention; compressed attention; context length.
- **Uses (defined elsewhere).** causal self-attention (ch. 7); sliding-window attention (ch. 16); rotary position embedding (ch. 9); FlashAttention (B7 ch. 11, prose pointer); KV cache (B10 ch. 2, forward); arithmetic intensity (ch. 12).
- **Listing arc.** s01_grow: T from 64 to 1024: time and memory (MEASURED): quadratic in attention, linear elsewhere; s02_loss_flat: prose val loss against T: barely improves; s03_needle: a task: a code planted in a document, asked at the end: chance at first; s04_needle_train: small model, T=128, needle within: learns it; s05_needle_far: needle beyond the window: chance, with low loss; s06_sparse: fixed strides plus a local band (Longformer-style, causal version); receptive field check; s07_compressed: projected keys and values over time: not causal as published; s08_compressed_leak: assert_causal fails: the failure; causal fix by pooling only the past; s09_position_limits: learned T fails; RoPE reaches T with rescaling (YaRN idea), small measurement; s10_table: needle recall against time per step at T=512, each design; s11_lost_middle: recall against needle position; which part of the document is lost
- **Staged failures.** wrong: low prose loss at long T: the needle test shows the model isn't using the context; wrong: compressed attention, as published for encoders, leaks the future in a causal model: assert_causal catches it; crashes: learned position past T, again, in a larger setting; hangs (only if real): memory exhausted by swap at large T: the limit stops it first: crash
- **Paper files.** Beltagy et al. 2020, Longformer; Wang et al. 2020, Linformer
- **Figures.** chart: time and memory against T, log-log; chart: needle recall against position; schematic: sparse mask pattern; chart: recall against time per design
- **Lab components.** lab/needle.py: make_needle_docs(corpus, T, n, seed) -> (x, y, answers), needle_recall(model, docs): Book 11 and Book 16 may call it
- **Data.** base corpus chunks with a synthetic code planted, nothing from a real person
- **Weekend problem.** A context budget: named result, needle recall per second of training at each T and design. Interview angles: what limits context, what recall a long-context claim must show, when to retrieve instead.
- **Facts to verify.** Child et al. 2019, arXiv 1904.10509; Beltagy et al. 2020, arXiv 2004.05150; Wang et al. 2020, arXiv 2006.04768; Peng et al. 2023 YaRN, arXiv 2309.00071; Liu et al. 2023, Lost in the Middle, arXiv 2307.03172; Public context lengths of current models: dated

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Sparse Transformers: attention "require[s] time and memory that grows quadratically with the sequence length"; sparse factorisations reduce it to O(n sqrt n). Strided pattern: A1 = {t..i}, t = max(0, i - l), A2 = {j : (i - j) mod l = 0}; for text the network "can fail to properly route information with the strided pattern", so a fixed pattern: A1 = {j : floor(j/l) = floor(i/l)}, A2 = {j : j mod l in {l - c, ..., l}}; stride 128 and c = 8 gives positions 120-128 summarising. enwik8: evaluated with up to 12,160 of 12,288 training tokens, monotone gains | Child, Gray, Radford, Sutskever 2019, arXiv 1904.10509v1 | https://arxiv.org/pdf/1904.10509v1 | 2026-11-06 | abstract; section 4.3; section 7.2, Table 3 | def:lm:long:sparse, s06 prose, exo:lm:long:2 |
| F2 | Longformer: attention that "scales linearly with sequence length"; sliding window of size w, each token attends to w/2 on each side, O(n x w); dilated windows; task-specific global attention; for autoregressive character modelling, dilated sliding windows with window sizes growing with depth, dilation only on 2 heads of upper layers; small model text8 test BPC 1.10 (41M), enwik8 1.00; evaluated on sequences of 32,256 | Beltagy, Peters, Cohan 2020, arXiv 2004.05150v2 | https://arxiv.org/pdf/2004.05150v2 | 2026-11-06 | abstract; section 3.1; section 4.1, Table 2 | pap:lm:long:longformer |
| F3 | Linformer: keys and values projected along the sequence by E_i, F_i (k x n), head = softmax(Q W (E K W)^T / sqrt d_k) F V W; pretrained with masked language modelling (RoBERTa setting); n = 512, k = 128 nearly on par with the Transformer; 1.5x faster inference and 1.7x larger batch at n = 512, k = 128; mean or max pooling named as alternative projections | Wang, Li, Khabsa, Fang, Ma 2020, arXiv 2006.04768v3 | https://arxiv.org/pdf/2006.04768v3 | 2026-11-06 | section 4, eq. 7; sections 5.1-5.3, Table 3 | pap:lm:long:linformer, def:lm:long:compressed |
| F4 | Position Interpolation: down-scales position indices to the pretraining window, extends RoPE models (LLaMA 7B-65B) to up to 32,768 with fine-tuning within 1,000 steps; evaluated with passkey retrieval; interpolated bound ~600x smaller than extrapolation; LLaMA's window 2,048 | Chen, Wong, Chen, Tian 2023, arXiv 2306.15595v2 | https://arxiv.org/pdf/2306.15595v2 | 2026-11-06 | abstract, introduction | s09 prose, dat:lm:long:published |
| F5 | YaRN: RoPE models "fail to generalize past the sequence length they were trained on"; YaRN needs 10x fewer tokens and 2.5x fewer training steps than previous methods; models up to 128k context; an attention temperature sqrt(1/t) = 0.1 ln(s) + 1 | Peng, Quesnelle, Fan, Shippole 2023, arXiv 2309.00071v2 | https://arxiv.org/pdf/2309.00071v2 | 2026-11-06 | abstract; eq. 22 | s09 prose, dat:lm:long:published |
| F6 | Lost in the Middle: U-shaped performance, best when the relevant information is at the start or end; with it in the middle, GPT-3.5-Turbo's multi-document QA accuracy falls below its closed-book 56.1 %; extended-context models no better at using their context | Liu et al. 2023, arXiv 2307.03172v3 (TACL) | https://arxiv.org/pdf/2307.03172v3 | 2026-11-06 | abstract, introduction, Table 1 | s11 prose, dat:lm:long:published |
| F7 | Llama 3: largest model 405B parameters, context window of up to 128K tokens | Llama Team 2024, "The Llama 3 Herd of Models", arXiv 2407.21783v3 | https://arxiv.org/abs/2407.21783 | 2026-11-06 | abstract | dat:lm:long:published |
| F8 | Gemini 1.5: recall over millions of tokens; "near-perfect retrieval (>99%) up to at least 10M tokens" | Gemini Team 2024, arXiv 2403.05530v5 | https://arxiv.org/abs/2403.05530 | 2026-11-06 | abstract | dat:lm:long:published |

## Not from a source

- Every number about our models comes from the steps' captured outputs, the cached runs of `exercises/harness.py` (keys `lm21-short-full-T64-3e560c75171e`, `lm21-long-<design>-T512-3e560c75171e`) and `exercises/answers.py` (with `interp_run.py`, key `c5b42131d5a4`). `harness.py`, `harness_run.py`, `longctx.py`, `interp_run.py` and `lab/needle.py` are in the run keys: do not edit them without rerunning about 20 minutes of training.
- The attention bytes formula, `N x B x h x T^2 x 4`, is derived from the shapes and matches s01's column exactly.
- Prototype runs not printed (scratch, 2026-11-06): with the needle's code loss left out of the training loss, the full model sat at chance for 1,600 steps of 32 windows at T = 128 and for 3,000 steps with a four-digit code; with it, the same architecture from other initial draws sat at chance for 200 to 500 steps where the chapter's draw learned. The prose says this only qualitatively.
- Timings: the laptop was shared with other agents' jobs during every capture; the same full-attention step at T = 512 took about 100 to almost 400 ms across captures. The prose quotes ratios and orders only, and s01/s10 print the fastest repeat.

## What the work changed from the brief

- s04 trains at T = 64, not 128: the needle is learned in 30 steps there, and every long run starts from that short model. Training from scratch at 256 or 512 did not reach the needle in 400 to 500 steps for the window-type designs, so the comparison would have measured initial-draw luck.
- Training adds the loss of the code token to the window's loss (`lab.needle.needle_loss`), which the brief did not anticipate; without it nothing learned the needle in our budget.
- s02 uses the base model's loss by position (T = 128) rather than models trained at several T: the same point, no extra training.
- The sparse design is the Sparse Transformers fixed pattern made causal (window + summary cells), not a Longformer-style dilated band; Longformer gets its paper file as the window's source.
- s07 trains Linformer on prose and shows the too-good loss, then s08 catches it with assert_causal; the causal fix is block summaries ("compressed"), which pool only finished blocks.
- s09 uses position interpolation without training plus an exercise with 100 steps of training (exo 7), not a YaRN implementation; YaRN is described.
- s11 shows no U shape: full attention reads every depth at 512. Reported as measured; the U shape stays a published result in the dated box.
- The needle test has a shortcut (copy the only rare symbol): exercise 4 measures it (54 % code, 46 % distractor). `lab/needle.py` documents the test as simple; Books 11 and 16 should add distractors before relying on it.
- Paper file for Sparse Transformers dropped for space; Child et al. is cited in the definition and omsources.
