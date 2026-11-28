# 4. Implement the Parts of a Language Model --- brief and source ledger

## Brief

- **Kind.** questions: 50, 55 pp
- **Hook.** A language model's parts written and tested one at a time: a byte-pair tokeniser, causal attention and a transformer block, a KV cache that must agree with the uncached model, samplers, a training loop with its masks and accumulation, and the losses of post-training up to DPO.
- **Sections.** Tokenisers: training byte-pair merges, encoding with ranked merges, bytes and decoding, special tokens, pre-tokenisation (8); Causal attention and the block: the mask, heads, rotary positions, grouped-query attention, a pre-normalised block, counting parameters in code (9); The KV cache and decoding: prefill and decode, positions under a cache, equality with the uncached model, a sliding window, a paged block table (8); Samplers: greedy, temperature, top-k, top-p, repetition penalty, stop tokens, beam search, batches of unequal length (8); The training loop: shifted targets, loss masks, gradient accumulation, clipping, the schedule, resume from a checkpoint, perplexity on a held-out set (9); Post-training losses: SFT on the assistant's tokens only, a Bradley-Terry reward loss, sequence log-probabilities, the DPO loss, a KL penalty, group-relative advantages (8).
- **Defines.** nothing (uses only).
- **Uses (defined elsewhere).** B5.3; B5.7; B5.8; B5.9; B5.10; B5.11; B5.12; B5.13; B5.14; B5.16; B5.24; B6.12; B6.13; B9.2; B9.7; B9.8; B9.9; B9.16; B9.17; B10.1; B10.2; B10.6; B10.10.
- **Listing arc.** stars 12/20/13/5; tags research, pretraining, post-training, inference, MLE; any, frontier lab, big tech; languages Python (PyTorch CPU, NumPy); keep clear of the interviewq boxes, exercises and weekend problems of B5.3, B5.7-14, B5.16, B5.24, B6.12-13, B9.2, B9.7-9, B9.16, B10.2, B10.6 and B10.10 (129 boxes); Book 20 ch. 18; Book 21 ch. 1-3, 7-8 and 14 (theirs reason on paper, ours write the code); and of Book 20 (interviews-1) and Book 21 (interviews-2, same run) stems; One Quant Book 20 (../one-quant-book/parts/interviews-3/), checked by a scratch script until the gate covers it
- **Data.** python/iv_*.py; oracles in tests: lab.tokenizer, lab.gpt, lab.kv, lab.sampling, lab.accounting, torch.nn.functional; tiny seeded runs on our own corpus (lab.corpus) under a CPU budget
- **Facts to verify.** none expected: every claim is code run and asserted by the chapter's tests; ledger says so

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|

**No external facts.** Every number in the answers is computed by the chapter code and asserted by `code/interviews-3/04-implement-llm-parts/tests/test_solutions.py`; the oracles are the lab modules (tokenizer, gpt, kv, sampling, accounting), PyTorch and exhaustive search.
- near-ok iq:iv3:implement-llm-parts:8 iq:iv1:attention:8: Book 20 computes a cache size on paper; ours writes the function, checks it against the lab's cache object, and asks what grouped heads change in the code.
- near-ok iq:iv3:implement-llm-parts:30 iq:iv1:information-theory:16: Book 20 interprets a KL penalty's size; ours writes two estimators and tests their means, sign and variance by sampling.
