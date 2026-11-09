"""Exercise 10.5: a prefix cache keyed by each block's tokens alone shares a block computed at another position."""
import torch
from lab.base_model import base_model
from lab.kv import generate_cached
from lab.paged import BlockPool, Sequence, forward_paged, generate_paged

model, tok = base_model()
block = tok.encode("The cell is the smallest unit of life, and every living thing is made")[:16]
first = block + tok.encode(" of cells")
second = tok.encode("Answer as a textbook would, in one short line:")[:16] + block
pool, cache = BlockPool(model.cfg, 16, 16), {}  # the cache: the tuple of a block's 16 tokens -> its block
a = Sequence()
generate_paged(model, first, 8, a, pool)
cache[tuple(first[:16])] = a.table[0]
b = Sequence()
forward_paged(model, torch.tensor([second[:16]]), b, pool)  # positions 0 to 15 computed
hit = cache.get(tuple(second[16:32]))
print(f"tokens 16-31 of the second prompt found in the cache: block {hit}, computed at positions 0-15")
pool.share(hit)
b.table.append(hit)
b.length = 32
out = []
logits = forward_paged(model, torch.tensor([[tok.encode(" of")[0]]]), b, pool)[0, -1]
for _ in range(12):
    out.append(int(logits[:512].argmax()))
    logits = forward_paged(model, torch.tensor([[out[-1]]]), b, pool)[0, -1]
prompt = second + tok.encode(" of")[:1]
alone = generate_cached(model, torch.tensor([prompt]), 12, temperature=0)[0, -12:].tolist()
print(f"shared on tokens alone: {tok.decode(out)!r}")
print(f"computed alone:         {tok.decode(alone)!r}; same: {out == alone}")
