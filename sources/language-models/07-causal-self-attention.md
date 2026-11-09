# 7. Causal Self-Attention — brief and source ledger

## Brief

- **Hook.** Two models, 3.63 and 0.15 validation loss, two lines apart; the better score writes seventy spaces.
- **Sections.** Looking only at the past; Weights from scores; A module, and a crash; A model that trains; Remove the mask; A test instead of a hope; Two more ways to get it wrong.
- **Defines.** causal mask, causal self-attention, leak.
- **Uses (recalled).** query, key, value, scaled dot product (B3.19); tokeniser (B5.6); bigram baseline (B5.6); perplexity (B5.1); training loop (B5.10); sampler (B5.11); position (B5.9, forward); residuals and feed-forward layer (B5.8, forward).
- **Adds to `code/lab`.** `tokenizer.py`, `data.py`, `trainer.py`, `checks.py` (`assert_causal`).
- **Weekend problem.** Audit of a suspiciously good model; named result: the leak gap.
- **Changed from the outline.** Masked-with-wrong-value turned out to be a partial leak rather than a learning failure, so the "doesn't learn" box is `diagonal=0`, which gives NaN. Dropping the scale did not stop learning at d = 64 (3.73 against 3.63), and the chapter says so.

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Vaswani et al., "Attention Is All You Need", arXiv 1706.03762, submitted 12 June 2017; NIPS 2017 | arXiv abstract; paper's first page footer | https://arxiv.org/abs/1706.03762 | 2026-11-05 | "31st Conference on Neural Information Processing Systems (NIPS 2017)" | paper file, sources |
| F2 | Decoder masking, with outputs offset by one, makes the prediction for position i depend only on earlier positions | paper, section 3.1 | https://arxiv.org/pdf/1706.03762 | 2026-11-05 | "ensures that the predictions for position i can depend only on the known outputs at positions less than i" | paper file |
| F3 | Masking by setting to minus infinity before the softmax | paper, section 3.2.3 | https://arxiv.org/pdf/1706.03762 | 2026-11-05 | "masking out (setting to −∞) all values in the input" | paper file |
| F4 | Scaling by 1/sqrt(d_k), with the variance footnote | paper, section 3.2.1 and footnote 4 | https://arxiv.org/pdf/1706.03762 | 2026-11-05 | "has mean 0 and variance dk"; "pushing the softmax function into regions where it has extremely small gradients" | paper file |
| F5 | h = 8, d_model = 512; sinusoidal positions; normalisation after each sub-layer | paper, sections 3.1, 3.2.2, 3.5 | https://arxiv.org/pdf/1706.03762 | 2026-11-05 | "h = 8 parallel attention layers"; "dmodel = 512"; "followed by layer normalization" | paper file |
| F6 | Radford et al. 2018: decoder-only transformer with masked self-attention heads | OpenAI paper | https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf | 2026-11-05 | "12-layer decoder-only transformer with masked self-attention heads" | paper file, sources |
| F7 | Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding", arXiv 2104.09864, April 2021 | arXiv abstract | https://arxiv.org/abs/2104.09864 | 2026-11-05 | title, authors and date as shown | sources |
| F8 | (Same wording in the docstring of the pinned torch 2.14.) PyTorch: True in a boolean attn_mask means the element should take part in attention; is_causal gives a lower triangular mask; default scale is 1/sqrt(E) | PyTorch 2.15 documentation | https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html | 2026-11-05 | "A boolean mask where a value of True indicates that the element should take part in attention"; dat:lm:causal-self-attention:pytorch | dat:lm:causal-self-attention:pytorch |

## Not from a source

Every loss, weight and count is printed by a step in `code/language-models/07-causal-self-attention/` and tested in its `tests/`.

"Superseded" statements on pre-normalisation and learned or rotary positions are general knowledge of later practice. Chapters 8 and 9 own them and will source them; the paper file points there.

## EXCLUDED

Nothing excluded.
