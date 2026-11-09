"""Exercise 10.8: the paged step's extra time against the context, and the copy speed of this machine."""
import time
from dataclasses import replace

import numpy as np
import torch
from lab.base_model import BASE
from lab.export import latency_model
from lab.kv import KVCache, forward_cached
from lab.paged import BlockPool, Sequence, forward_paged

torch.set_num_threads(1)
model = latency_model(replace(BASE, block_size=2048))


def best(step, state, context):
    step(torch.randint(0, 512, (1, context), generator=torch.Generator().manual_seed(0)), state)
    times = []
    for i in range(40):
        start = time.perf_counter()
        step(torch.tensor([[i]]), state)
        times.append(time.perf_counter() - start)
    return 1000 * min(times)


rows = []
for context in (128, 512, 1024, 2000 - 40):
    flat = best(lambda ids, c: forward_cached(model, ids, c), KVCache(model.cfg), context)
    pool = BlockPool(model.cfg, 128, 16)
    paged = best(lambda ids, s, p=pool: forward_paged(model, ids, s, p), Sequence(), context)
    rows.append((context, flat, paged))
    print(f"context {context:4}: contiguous {flat:6.3f} ms, paged {paged:6.3f} ms, extra {paged - flat:6.3f} ms")
slope = np.polyfit([c for c, _, _ in rows], [p - f for _, f, p in rows], 1)[0]
print(f"extra time per token of context: {1e6 * slope:.0f} ns; the gather copies {2 * 4 * 128 * 4:,} bytes per token")
for mib in (4, 64):  # into memory already allocated: the 4 MiB copy stays in the caches, the 64 MiB one does not
    x, y = torch.randn(mib * 2**20 // 4), torch.empty(mib * 2**20 // 4)
    copies = []
    for _ in range(20):
        start = time.perf_counter()
        y.copy_(x)
        copies.append(time.perf_counter() - start)
    print(f"copy of {mib:2} MiB: {1000 * min(copies):6.2f} ms, {mib * 2**20 / min(copies) / 1e9:5.1f} GB/s")
