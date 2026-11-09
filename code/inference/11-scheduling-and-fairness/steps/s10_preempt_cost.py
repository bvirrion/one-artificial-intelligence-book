import time

import torch
from lab.base_model import base_model
from lab.kv import KVCache, forward_cached

model, _ = base_model()
T_A, PER_TOKEN = 1.391e-3, 0.0743e-3  # ch. 9's fit: a forward's fixed cost, a prompt token's
COPY = 10.4e9  # bytes per second: ch. 10's measured copy rate for large tensors on this laptop


def median_time(f, repeats=31):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return sorted(times)[repeats // 2]


print("tokens  KV bytes   swap out and back: formula  measured    recompute: formula  measured")
for n in (16, 64, 112):
    ids = torch.randint(0, 512, (1, n), generator=torch.Generator().manual_seed(n))
    cache = KVCache(model.cfg)
    forward_cached(model, ids, cache)
    k, v = cache.keys[:, :, :, :n], cache.values[:, :, :, :n]

    def swap(cache=cache, n=n, k=k, v=v):
        saved = k.clone(), v.clone()  # out of the slot, to memory the scheduler owns
        cache.keys[:, :, :, :n], cache.values[:, :, :, :n] = saved  # and back into a slot

    def recompute(cache=cache, ids=ids):
        cache.reset()
        forward_cached(model, ids, cache)  # a prefill of everything the request had

    nbytes = k.nbytes + v.nbytes
    print(f"{n:6} {nbytes:9,} {2000 * nbytes / COPY:21.3f} ms {1000 * median_time(swap):8.3f} ms "
          f"{1000 * (T_A + PER_TOKEN * n):12.3f} ms {1000 * median_time(recompute):8.3f} ms")
