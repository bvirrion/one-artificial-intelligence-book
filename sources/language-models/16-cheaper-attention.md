# 16. Cheaper Attention --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** Attention's keys and values are the most expensive thing a served model keeps. Share them across heads and the memory falls by the number of heads: what does the loss do?
- **Sections.** What a key costs; One key for every head; Groups; Sliding windows; Receptive field by depth; Trade-off table.
- **Defines.** multi-query attention; grouped-query attention; sliding-window attention.
- **Uses (defined elsewhere).** KV cache (B10 ch. 2, forward, short recall); attention head (ch. 8); causal mask (ch. 7); memory footprint (ch. 12); lab.accounting.
- **Listing arc.** s01_cost: per-token KV bytes by formula against h and T; s02_share: one K and V per layer, h queries: broadcast; check assert_causal; parameters; s03_group_count: g groups; h % g must be 0; s04_group_crash: h=8, g=3: the failure; s05_groups: repeat_interleave; h=4, g in {1,2,4}; loss with three seeds and time; s06_memory: the KV bytes table; s07_window_mask: band mask of width w, plus causal; s08_receptive: N blocks of width w reach N*(w-1)+1 back, tested by assert-like perturbation; s09_window_loss: w in {4,8,16,64} on the base corpus; s10_copy_task: copying from k back: the silent failure for k beyond the receptive field; s11_table: gains and costs together
- **Staged failures.** crashes: groups that don't divide heads; wrong: window narrower than the task: prose loss nearly unchanged, long-range copy at chance; wrong: mask built on token distance while cache positions shift, staged on a two-call prefix test if it can be shown small
- **Paper files.** Shazeer 2019, Fast Transformer Decoding; Ainslie et al. 2023, GQA
- **Figures.** schematic: K, V shared across heads; chart: loss against KV bytes; schematic: window receptive field across blocks; chart: copy-task accuracy against k
- **Lab components.** lab/modern.py: GroupedAttention(cfg, groups), band_mask(T, w)
- **Data.** base corpus; synthetic copy task
- **Weekend problem.** Sizing a KV cache: from formulas to the named result, bytes per concurrent user for MHA, GQA, MQA, with the price in nats. Interview angles: memory of a cache, MQA loss, sliding windows and long-range facts.
- **Facts to verify.** Shazeer 2019, arXiv 1911.02150; Ainslie et al. 2023, arXiv 2305.13245; Jiang et al. 2023, arXiv 2310.06825 (sliding windows, group counts): dated

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Multi-query attention: one key head and one value head shared by all h query heads; incremental decoding is memory-bandwidth bound, arithmetic "can be two orders of magnitude higher than the memory bandwidth"; WMT14 EN-DE baseline 211M parameters, h = 8, d_k = d_v = 128; multi-query widens d_ff from 4096 to 5440 for equal parameters; dev ln(PPL) 1.424 (multi-head) vs 1.439 (multi-query), local variants 1.427 / 1.437 attending to the current and previous 31 positions; fewer or narrower heads at equal parameters 1.480 to 1.518; decoder 46 µs per token (multi-head) vs 3.8 µs (multi-query) | Shazeer 2019, "Fast Transformer Decoding: One Write-Head is All You Need", arXiv 1911.02150 | https://arxiv.org/pdf/1911.02150v1 | 2026-11-06 | sections 3-4; Tables 1 and 2 | pap:lm:cheap:mqa, section "Sliding windows" (local attention) |
| F2 | GQA: g groups of query heads each sharing one key-value head, between MHA and MQA; uptraining from MHA checkpoints, key and value heads mean-pooled, then pre-training continued for a proportion alpha = 0.05 (about 600 TPUv3 chip-days); T5.1.1 Large and XXL, applied to decoder self-attention and cross-attention, not encoder self-attention; Table 1: MHA-XXL T_infer 1.51 s, average 47.2; MQA-XXL 0.24 s, 46.6; GQA-8-XXL 0.28 s, 47.1; MHA-Large 0.37 s, 46.0; evaluated on summarisation, translation and question answering; mean pooling best of the conversions tried; "GQA already achieves reasonable performance after conversion while MQA requires uptraining to be useful" | Ainslie et al. 2023, "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints", arXiv 2305.13245 | https://arxiv.org/pdf/2305.13245v3 | 2026-11-06 | sections 2.1, 2.2, 3.1, 3.3; Table 1; Figures 4-5 | pap:lm:cheap:gqa, exo:lm:cheap:7 |
| F3 | Mistral 7B: grouped-query attention with 32 heads and 8 key-value heads, head_dim 128, 32 layers; sliding window W = 4096; "after k attention layers, information can move forward by up to k x W tokens"; theoretical attention span about 131K tokens; rolling buffer cache of fixed size W, position i stored at i mod W; "On a sequence length of 32k tokens, this reduces the cache memory usage by 8x, without impacting the model quality"; context 8192 | Jiang et al. 2023, "Mistral 7B", arXiv 2310.06825 | https://arxiv.org/pdf/2310.06825v1 | 2026-11-06 | section 2, Table 1, Figures 1-2 | dat:lm:cheap:published, s01 shape, REACH prose, problem |
| F4 | PaLM uses multi-query attention | Chowdhery et al. 2022, arXiv 2204.02311 (ch. 15 F6) | https://arxiv.org/pdf/2204.02311v5 | 2026-11-06 | section 2 | dat:lm:cheap:published, pap:lm:cheap:mqa |
| F5 | Gemma 2B: 18 layers, 1 key-value head of 256 (multi-query); Gemma 7B: 28 layers, 16 heads and 16 key-value heads of 256 | Gemma Team 2024, arXiv 2403.08295 (ch. 15 F10) | https://arxiv.org/pdf/2403.08295v4 | 2026-11-06 | Table 1; section 2 | dat:lm:cheap:published, exo:lm:cheap:1 |

## Not from a source

Every loss is from the chapter's cached runs (`lm16-*`: the lab GPT at d = 64, h = 4, N = 2, T = 64, vocabulary 528, chapter 15's grid recipe, 1,500 steps of 16 windows, lr 2e-3, warm-up 100; long runs 6,000 steps). The copy task is synthetic (`exercises/copy_task.py`): period-k sequences over 16 symbols, 600 AdamW steps at 3e-3 of a d = 32, h = 2 model. The 80 GiB accelerator and 14 GiB of weights in the problem are round numbers of ours, not a product's.

## What the runs changed from the brief

- The brief's staged failure "window narrower than the task: prose loss nearly unchanged" is stronger than planned: a window of 4 LOWERS the validation loss by 0.132 (three seeds, paired se 0.002), while copying nothing from 7 or more back. Printed as the "wrong" failure. Half the lead is learned absolute positions: with chapter 9's rotary positions the lead is 0.068; with four times the steps (learned) it is 0.077, one seed. Windows of 8 and 16 are within noise of full attention.
- Groups: 2 groups +0.0135 (paired se 0.0013), 1 group +0.0228 (0.0043), without Shazeer's parameter compensation. Training time per step does not fall.
- The receptive field is an upper bound in practice: with a window of 8 (reach 14) the copy holds to 12 back and fails at 13-14; with a window of 4 and three blocks (reach 9) the copy fails from 7 back, exactly as with two blocks.
- Uptraining (mean-pooled MQA from the four-head model, lr 5e-4) does not recover at our size: +75 steps 3.647/3.567, +300 steps 3.456/3.430, against MQA from scratch 3.366/3.363.
- The third staged failure of the brief (a mask built on token distance while cache positions shift) needs a cache, which this book does not build; left to Book 10, and exercise 5's rolling buffer covers the slot arithmetic.
