import multiprocessing as mp
import time

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import all_reduce_mean, connect, global_batch
from lab.model import TinyGPT
from lab.trainer import split

STEPS, WARMUP, BATCH, BLOCK, WIDTH, PORT = 40, 5, 128, 32, 128, 29520
PHASES = ("data", "fwd+bwd", "all-reduce", "optimiser", "step")
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def ms(seconds):
    return sorted(seconds)[len(seconds) // 2] * 1000


def worker(rank, world, port, results):
    torch.manual_seed(1)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    group = connect(rank, world, port)
    times = {name: [] for name in PHASES}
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
        if step >= WARMUP:
            for name, dt in zip(PHASES, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0), strict=True):
                times[name].append(dt)
    results.put((rank, {name: ms(values) for name, values in times.items()}))


def run_world(world, port):
    ctx = mp.get_context("fork")
    results = ctx.Queue()
    workers = [ctx.Process(target=worker, args=(r, world, port, results)) for r in range(world)]
    for p in workers:
        p.start()
    medians = dict(results.get() for _ in workers)
    for p in workers:
        p.join()
    return medians[0]


rows = {world: run_world(world, PORT + i) for i, world in enumerate((1, 2, 4))}
print("median ms per step, as rank 0 sees it")
print("world" + "".join(f"{name:>11}" for name in PHASES))
for world, row in rows.items():
    print(f"{world:>5}" + "".join(f"{row[name]:11.2f}" for name in PHASES))
one = rows[1]["step"]
print("world   speedup  efficiency")
for world, row in rows.items():
    speedup = one / row["step"]
    print(f"{world:>5}  {speedup:8.2f}  {speedup / world:10.2f}")


def amdahl(serial, world):
    return 1 / (serial + (1 - serial) / world)


def fit_serial(speedup, world):
    return (world / speedup - 1) / (world - 1)


serial = fit_serial(one / rows[2]["step"], 2)
print(f"serial fraction fitted at world 2: {serial:.3f}")
print(f"Amdahl predicts at world 4: {amdahl(serial, 4):.2f}, measured {one / rows[4]['step']:.2f}")
print(f"serial fraction fitted at world 4: {fit_serial(one / rows[4]['step'], 4):.3f}")
