import multiprocessing as mp
import time

import torch
from lab.collectives import all_reduce, barrier, connect_mesh, throttle

PORT, WORLD, REPEATS, LIMIT = 29530, 4, 5, None
SIZES, ALGOS = (4_000, 1_000_000, 16_000_000), ("star", "doubling", "ring")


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
print(f"all-reduce at world {WORLD}, median of {REPEATS}, slowest rank, ms")
print("     bytes" + "".join(f"{algo:>10}" for algo in ALGOS))
for nbytes in SIZES:
    print(f"{nbytes:>10,}" + "".join(f"{1000 * times[nbytes, algo]:10.2f}" for algo in ALGOS))
