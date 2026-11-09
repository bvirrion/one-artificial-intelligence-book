import time

import torch
from lab.base_model import base_model

model, tok = base_model()
text = torch.tensor([tok.encode("The old house stood at the end of the lane. " * 20)])


@torch.no_grad()
def step(model, ids, cache):
    """Logits for ids (1, n) placed after the cached positions. cache is a list of (keys, values), one per block."""
    start = cache[0][0].shape[2] if cache else 0
    x = model.token(ids) + model.position(torch.arange(start, start + ids.shape[1]))
    for b, block in enumerate(model.blocks):
        a, h = block.attention, block.norm1(x)
        q, k, v = a.split(a.query(h)), a.split(a.key(h)), a.split(a.value(h))
        if b < len(cache):
            k, v = torch.cat([cache[b][0], k], dim=2), torch.cat([cache[b][1], v], dim=2)
            cache[b] = (k, v)
        else:
            cache.append((k, v))
        end = k.shape[2]
        scores = (q @ k.transpose(-2, -1) / a.head_d**0.5).masked_fill(a.future[start:end, :end], float("-inf"))
        x = x + a.out((scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(x.shape))
        x = x + block.feed_forward(block.norm2(x))
    return model.head(model.norm(x))


def median_ms(f, repeats=15):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        times.append(1000 * (time.perf_counter() - start))
    return sorted(times)[repeats // 2]


print("context  no cache  cached  ratio")
for T in (16, 32, 64, 96, 127):
    full = median_ms(lambda T=T: model(text[:, :T + 1]))  # the next token, the whole context again
    cache = []
    step(model, text[:, :T], cache)
    cached = median_ms(lambda T=T, cache=cache: step(model, text[:, T:T + 1], [(k, v) for k, v in cache]))
    print(f"{T:7d}  {full:5.2f} ms  {cached:4.2f} ms  {full / cached:4.1f}")
