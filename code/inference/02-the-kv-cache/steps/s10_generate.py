import torch
from lab.base_model import base_model
from lab.sampling import filter_logits, generate

model, tok = base_model()
SPECIALS = tuple(range(512, 528))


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


@torch.no_grad()
def generate_cached(model, ids, n, *, temperature=1.0, top_k=None, top_p=None, stop=(), seed=2, banned=SPECIALS):
    """lab.sampling.generate with one prefill, then one cached step per token, and banned ids."""
    if ids.shape[1] + n > model.cfg.block_size:
        raise ValueError(f"prompt {ids.shape[1]} + {n} new tokens > block size {model.cfg.block_size}")
    g = torch.Generator().manual_seed(seed)
    cache = KVCache(model.cfg, batch_size=len(ids))
    stop = torch.tensor(list(stop), dtype=torch.long)
    done = torch.zeros(len(ids), dtype=torch.bool)
    logits = forward_cached(model, ids, cache)[:, -1]
    for i in range(n):
        if banned:
            logits[:, list(banned)] = float("-inf")
        if temperature == 0:
            next_ids = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = filter_logits(logits, temperature, top_k, top_p).softmax(dim=-1)
            next_ids = torch.multinomial(probs, 1, generator=g)
        next_ids = torch.where(done[:, None], ids[:, [-1]], next_ids)
        ids = torch.cat([ids, next_ids], dim=1)
        done = done | torch.isin(next_ids[:, 0], stop)
        if done.all() or i == n - 1:
            break
        logits = forward_cached(model, next_ids, cache)[:, -1]
    return ids


prompt = torch.tensor([tok.encode("The old house stood at the end of the")] * 2)
for settings in ({"temperature": 0}, {"temperature": 1.0}, {"temperature": 0.8, "top_k": 20}):
    a = generate(model, prompt, 100, seed=7, **settings)
    b = generate_cached(model, prompt, 100, seed=7, banned=(), **settings)
    print(f"{settings}: same tokens as lab.sampling.generate: {torch.equal(a, b)}")
print(repr(tok.decode(generate_cached(model, prompt[:1], 40, temperature=0.8, top_k=20, seed=7)[0, 16:].tolist())))
