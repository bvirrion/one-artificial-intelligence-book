import torch
from lab.base_model import base_model
from lab.kv import KVCache, forward_cached
from lab.paged import BlockPool, Sequence, forward_paged

model, tok = base_model()
ids = torch.tensor([tok.encode("The heart pumps blood through")])
pool, seq, cache = BlockPool(model.cfg, blocks=8, block_tokens=16), Sequence(), KVCache(model.cfg)
pool.free = [5, 2, 7, 0, 3, 6, 1, 4]  # a used pool hands out blocks in no order
paged, contiguous, out = forward_paged(model, ids, seq, pool), forward_cached(model, ids, cache), []
for _ in range(40):
    a, b = paged[0, -1, :512].argmax(), contiguous[0, -1, :512].argmax()
    assert a == b
    out.append(int(a))
    paged = forward_paged(model, a.view(1, 1), seq, pool)
    contiguous = forward_cached(model, b.view(1, 1), cache)
print(f"block table {seq.table} for {seq.length} positions")
print(f"40 greedy tokens equal: True; largest difference in the last logits: {(paged - contiguous).abs().max().item()}")
print(repr(tok.decode(out)))
