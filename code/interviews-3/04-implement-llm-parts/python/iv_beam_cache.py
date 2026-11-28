import torch
from lab.kv import KVCache, forward_cached


@torch.no_grad()
def beam_cached(model, prompt, width, n):
    """Beam search of n tokens after prompt (1-D tensor), the beams as the rows of
    one batch sharing a KV cache. When a beam's parent changes, its cache rows are
    copied from the parent's with one index_select per tensor."""
    cache = KVCache(model.cfg, batch_size=1)
    logp = forward_cached(model, prompt[None], cache)[:, -1].log_softmax(-1)  # (1, V)
    scores, seqs = torch.zeros(1), torch.zeros(1, 0, dtype=torch.long)
    V = logp.shape[-1]
    for step in range(n):
        top = (scores[:, None] + logp).flatten().topk(min(width, logp.numel()))
        parent, tok = top.indices // V, top.indices % V
        scores, seqs = top.values, torch.cat([seqs[parent], tok[:, None]], 1)
        if step == n - 1:
            break
        cache.keys = cache.keys.index_select(1, parent)  # (layers, beams, h, T, d_h)
        cache.values = cache.values.index_select(1, parent)
        logp = forward_cached(model, tok[:, None], cache)[:, -1].log_softmax(-1)
    best = scores.argmax()
    return seqs[best].tolist(), scores[best].item()
