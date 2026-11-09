"""Exercise 7: the run of s16_throttle.py under an injected limit of 10 MB/s, at two sizes."""
import multiprocessing as mp
import time

import torch
from lab.collectives import all_reduce, barrier, connect_mesh, throttle

PORT, WORLD, REPEATS, LIMIT = 29544, 4, 3, 10e6  # injected: 10 MB/s in and out of each rank
SIZES, ALGOS = (4_000, 1_000_000), ("star", "doubling", "ring")


def worker(rank, port, queue):
    group = connect_mesh(rank, WORLD, port, timeout=60)
    throttle(group, LIMIT)
    times = {}
    for nbytes in SIZES:
        t = torch.randn(nbytes // 4, generator=torch.Generator().manual_seed(rank))
        for algo in ALGOS:
            runs = []
            for _ in range(REPEATS):
                barrier(group)  # start together, so that no rank's clock includes waiting for a late one
                start = time.perf_counter()
                all_reduce(group, t, algo=algo)
                runs.append(time.perf_counter() - start)
            times[nbytes, algo] = sorted(runs)[REPEATS // 2]
    queue.put(times)


def measure(port):
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    workers = [ctx.Process(target=worker, args=(r, port, queue)) for r in range(WORLD)]
    for p in workers:
        p.start()
    per_rank = [queue.get(timeout=300) for _ in workers]
    for p in workers:
        p.join()
    return {key: max(times[key] for times in per_rank) for key in per_rank[0]}  # the slowest rank


times = measure(PORT)
print(f"all-reduce at world {WORLD}, each rank limited to {LIMIT / 1e6:.0f} MB/s (injected), median of {REPEATS}, ms")
print("     bytes" + "".join(f"{algo:>10}" for algo in ALGOS))
for nbytes in SIZES:
    print(f"{nbytes:>10,}" + "".join(f"{1000 * times[nbytes, algo]:10.2f}" for algo in ALGOS))

# Fit time = a * rounds + b * bytes on the critical path; the star's rank 0 receives, then sends, so it counts twice.
path = {"star": lambda n: (2 * (WORLD - 1), 2 * (WORLD - 1) * n), "doubling": lambda n: (2, 2 * n),
        "ring": lambda n: (2 * (WORLD - 1), 2 * (WORLD - 1) * n // WORLD)}
rows = [(*path[algo](nbytes), times[nbytes, algo]) for nbytes in SIZES for algo in ALGOS]
x = torch.tensor([[r / t, n / t] for r, n, t in rows], dtype=torch.float64)  # relative errors: divide by the time
a, b = torch.linalg.lstsq(x, torch.ones(len(rows), 1, dtype=torch.float64)).solution.flatten().tolist()
print(f"fit: a = {1e6 * a:.0f} microseconds per round, 1 / b = {1e-6 / b:.1f} MB/s")
for (r, n, t), (nbytes, algo) in zip(rows, [(n, al) for n in SIZES for al in ALGOS], strict=True):
    print(f"{nbytes:>10,} {algo:>8}: measured {1000 * t:8.2f} ms, model {1000 * (a * r + b * n):8.2f} ms")
