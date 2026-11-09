"""Exercise 6: the speedup at four workers when rank 0 evaluates every 5, 10 or 50 steps (laptop timings)."""
import multiprocessing as mp
import time

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import all_reduce_mean, connect, global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

STEPS, WARMUP, BATCH, BLOCK, WIDTH, PORT = 100, 5, 128, 32, 128, 29520
PHASES = ("data", "fwd+bwd", "all-reduce", "optimiser", "step")
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def ms(seconds):
    return sorted(seconds)[len(seconds) // 2] * 1000


def worker(rank, world, port, results, eval_every):
    torch.manual_seed(1)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    group = connect(rank, world, port)
    times, busy, wall = {name: [] for name in PHASES}, [], []
    for step in range(WARMUP + STEPS):
        t0 = time.perf_counter()
        x, y = global_batch(train_data, g, world, BATCH // world, BLOCK, rank)
        t1 = time.perf_counter()
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        t2 = time.perf_counter()
        all_reduce_mean(group, model.parameters())
        t3 = time.perf_counter()
        opt.step()
        t4 = time.perf_counter()
        if rank == 0 and step % eval_every == 0:
            evaluate(model, val_data, BLOCK)
        t5 = time.perf_counter()
        if step >= WARMUP:
            for name, dt in zip(PHASES, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0), strict=True):
                times[name].append(dt)
            busy.append(t4 - t0)
            wall.append(t5 - t0)
    row = {name: ms(values) for name, values in times.items()}
    results.put((rank, row | {"train": 1000 * sum(busy) / len(busy), "wall": 1000 * sum(wall) / len(wall)}))


def run_world(world, port, eval_every):
    ctx = mp.get_context("fork")
    results = ctx.Queue()
    workers = [ctx.Process(target=worker, args=(r, world, port, results, eval_every)) for r in range(world)]
    for p in workers:
        p.start()
    medians = dict(results.get() for _ in workers)
    for p in workers:
        p.join()
    return medians


print("eval every  wall ms at 1  wall ms at 4  speedup at 4")
for i, every in enumerate((5, 10, 50)):
    one = run_world(1, PORT + 2 * i, every)[0]["wall"]
    four = run_world(4, PORT + 2 * i + 1, every)[0]["wall"]
    print(f"{every:>10}  {one:11.2f}  {four:12.2f}  {one / four:12.2f}")
