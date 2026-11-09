import time
from dataclasses import replace

import torch
from lab.base_model import BASE
from lab.export import latency_model
from lab.kv import KVCache, forward_cached
from lab.paged import BlockPool, Sequence, forward_paged

torch.set_num_threads(1)
model = latency_model(replace(BASE, block_size=2048))  # BASE's shape, untrained, with room for 2048 positions
prompt = torch.randint(0, 512, (1, 1000), generator=torch.Generator().manual_seed(0))


def best_step(step, state):
    step(prompt, state)
    best = float("inf")
    for i in range(30):
        start = time.perf_counter()
        step(torch.tensor([[i]]), state)
        best = min(best, time.perf_counter() - start)
    return 1000 * best


print("decode step at 1,000 to 1,030 tokens of context, best of 30")
print(f"contiguous cache:   {best_step(lambda ids, c: forward_cached(model, ids, c), KVCache(model.cfg)):6.3f} ms")
for bt in (1, 4, 16, 64, 256):
    pool = BlockPool(model.cfg, 2048 // bt, bt)
    ms = best_step(lambda ids, seq, p=pool: forward_paged(model, ids, seq, p), Sequence())
    print(f"paged, block {bt:4}: {ms:6.3f} ms")
