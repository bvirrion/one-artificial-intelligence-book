import time

import torch
from lab.base_model import base_model

model, tok = base_model()
text = torch.tensor([tok.encode("The old house stood at the end of the lane. " * 20)])


class KVCache:
    def __init__(self, cfg, batch_size=1):
        shape = (cfg.layers, batch_size, cfg.heads, cfg.block_size, cfg.head_d)
        self.keys = torch.zeros(shape)
        self.values = torch.zeros(shape)
        self.position = 0
        self.block_size = cfg.block_size

    def bytes(self):
        return self.keys.nbytes + self.values.nbytes


def attend(attention, x, cache, layer):
    """Causal self-attention of the n new positions in x against everything cached so far, then store their K and V."""
    B, n, d = x.shape
    start, end = cache.position, cache.position + n
    q = attention.split(attention.query(x))
    cache.keys[layer, :, :, start:end] = attention.split(attention.key(x))
    cache.values[layer, :, :, start:end] = attention.split(attention.value(x))
    k, v = cache.keys[layer, :, :, :end], cache.values[layer, :, :, :end]
    scores = q @ k.transpose(-2, -1) / attention.head_d**0.5
    scores = scores.masked_fill(attention.future[start:end, :end], float("-inf"))
    mixed = scores.softmax(dim=-1) @ v
    return attention.out(mixed.transpose(1, 2).reshape(B, n, d))


@torch.no_grad()
def forward_cached(model, ids, cache):
    """Logits (B, n, n_v) for ids (B, n) placed after the cached positions; the cache advances by n."""
    n = ids.shape[1]
    if cache.position + n > cache.block_size:
        raise ValueError(f"{cache.position} cached + {n} new tokens > block size {cache.block_size}")
    where = torch.arange(cache.position, cache.position + n)
    x = model.token(ids) + model.position(where)
    for layer, block in enumerate(model.blocks):
        x = x + attend(block.attention, block.norm1(x), cache, layer)
        x = x + block.feed_forward(block.norm2(x))
    cache.position += n
    return model.head(model.norm(x))


def ms_per_token(B, n=100):
    """Prefill 16 tokens for B rows, then n cached steps: milliseconds per step."""
    cache = KVCache(model.cfg, batch_size=B)
    forward_cached(model, text[:, :16].expand(B, -1), cache)
    start = time.perf_counter()
    for t in range(16, 16 + n):
        forward_cached(model, text[:, t:t + 1].expand(B, -1), cache)
    return 1000 * (time.perf_counter() - start) / n


cache = KVCache(model.cfg)
cfg = model.cfg
copied = sum(2 * cfg.layers * c * cfg.d * 4 for c in range(16, 116))  # what torch.cat copies over 100 steps
print(f"one cache: {cache.bytes():,} bytes, allocated once; concatenation would copy {copied:,} bytes")
for B in (1, 8):
    print(f"B={B}: {ms_per_token(B):.2f} ms per step")
