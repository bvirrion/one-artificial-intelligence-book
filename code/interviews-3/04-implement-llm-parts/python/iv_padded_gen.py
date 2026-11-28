import torch
from iv_padded_step import padded_step


@torch.no_grad()
def greedy_batch(model, prompts, n, pad=0):
    """Greedy continuations of prompts of unequal lengths, in one left-padded batch
    with a KV cache: one prefill, then one cached step per token."""
    B, L = len(prompts), max(map(len, prompts))
    ids = torch.full((B, L), pad)
    mask = torch.zeros((B, L), dtype=torch.bool)
    for i, p in enumerate(prompts):
        ids[i, L - len(p) :], mask[i, L - len(p) :] = torch.tensor(p), True
    cache = []
    logits = padded_step(model, ids, mask, cache)[:, -1]
    for _ in range(n):
        nxt = logits.argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], 1)
        mask = torch.cat([mask, torch.ones(B, 1, dtype=torch.bool)], 1)
        logits = padded_step(model, nxt, mask, cache)[:, -1]
    return [ids[i, L - len(p) :].tolist() for i, p in enumerate(prompts)]
