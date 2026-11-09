import torch
import torch.nn.functional as F
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.kv import KVCache, forward_cached

model, tok = base_model()
T = model.cfg.block_size
val = load_corpus("base").val
seqs = torch.stack([val[i * 20_000:i * 20_000 + 2 * T] for i in range(16)])  # 16 rows of 256 tokens


@torch.no_grad()
def crop(seqs):
    """lab.sampling's way: for every token, a whole forward pass over the last T tokens."""
    logits = [model(seqs[:, t - T + 1:t + 1])[:, -1] for t in range(T - 1, 2 * T - 1)]
    return torch.stack(logits, dim=1), T * T


def chunked(seqs, keep=96):
    """A cache until the block is full, then a fresh cache from the last `keep` tokens, at positions 0 to keep - 1."""
    cache = KVCache(model.cfg, batch_size=len(seqs))
    logits, work = [forward_cached(model, seqs[:, :T], cache)[:, -1]], T
    for t in range(T, 2 * T - 1):
        if cache.position == T:
            cache = KVCache(model.cfg, batch_size=len(seqs))
            forward_cached(model, seqs[:, t - keep:t], cache)
            work += keep
        logits.append(forward_cached(model, seqs[:, t:t + 1], cache)[:, -1])
        work += 1
    return torch.stack(logits, dim=1), work


def slide(seqs):
    """Drop the oldest entry when full and keep going at position T - 1. The stored keys keep their old positions."""
    cache = KVCache(model.cfg, batch_size=len(seqs))
    logits = [forward_cached(model, seqs[:, :T], cache)[:, -1]]
    for t in range(T, 2 * T - 1):
        cache.keys[:, :, :, :-1] = cache.keys[:, :, :, 1:].clone()
        cache.values[:, :, :, :-1] = cache.values[:, :, :, 1:].clone()
        cache.position = T - 1
        logits.append(forward_cached(model, seqs[:, t:t + 1], cache)[:, -1])
    return torch.stack(logits, dim=1), 2 * T - 1


targets = seqs[:, T:]
print(f"predicting tokens {T} to {2 * T - 1} of 16 validation rows")
for name, run in (("crop every step", crop), ("re-prefill 96 when full", chunked), ("slide the cache", slide)):
    logits, work = run(seqs)
    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten()).item()
    print(f"{name:24s} loss {loss:.4f}   tokens through the model per row: {work:6,d}")
