import multiprocessing as mp
import time

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import all_reduce_mean, connect, global_batch
from lab.model import TinyGPT
from lab.trainer import split

PORT, BLOCK, WIDTH, STEPS = 29975, 32, 32, 30
tok, tokens = load_sample()
train_data, _ = split(tokens)


def step_time(world, rank, per_rank, reduce):
    """Median seconds per step, after five steps to warm up."""
    torch.manual_seed(0)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    opt = torch.optim.SGD(model.parameters(), lr=0.25, momentum=0.9)
    g = torch.Generator().manual_seed(100)
    times = []
    for _ in range(5 + STEPS):
        start = time.perf_counter()
        x, y = global_batch(train_data, g, world, per_rank, BLOCK, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        reduce(model)
        opt.step()
        times.append(time.perf_counter() - start)
    return sorted(times[5:])[STEPS // 2]


def worker(rank, world, port, queue):
    group = connect(rank, world, port, timeout=60)
    queue.put((rank, step_time(world, rank, 32, lambda model: all_reduce_mean(group, model.parameters()))))


for batch in (32, 64, 128, 256, 512, 1024):
    print(f"one process, batch {batch:4d}: {1000 * step_time(1, 0, batch, lambda model: None):6.1f} ms per step")
for world, port in ((2, PORT), (4, PORT + 1)):
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, world, port, queue)) for r in range(world)]
    for p in procs:
        p.start()
    slowest = max(queue.get(timeout=300)[1] for _ in procs)
    for p in procs:
        p.join()
    print(f"{world} ranks of 32, batch {32 * world:4d}: {1000 * slowest:6.1f} ms per step")
