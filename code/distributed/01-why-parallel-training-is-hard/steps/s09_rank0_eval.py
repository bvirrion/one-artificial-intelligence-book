import multiprocessing as mp
import time

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import all_reduce_mean, connect, global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

STEPS, WARMUP, BATCH, BLOCK, WIDTH, PORT = 40, 5, 128, 32, 128, 29520
EVAL_EVERY = 10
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
        if rank == 0 and step % EVAL_EVERY == 0:
            evaluate(model, val_data, BLOCK)
        t5 = time.perf_counter()
        if step >= WARMUP:
            for name, dt in zip(PHASES, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0), strict=True):
                times[name].append(dt)
            busy.append(t4 - t0)
            wall.append(t5 - t0)
    row = {name: ms(values) for name, values in times.items()}
    results.put((rank, row | {"train": 1000 * sum(busy) / len(busy), "wall": 1000 * sum(wall) / len(wall)}))


def run_world(world, port):
    ctx = mp.get_context("fork")
    results = ctx.Queue()
    workers = [ctx.Process(target=worker, args=(r, world, port, results)) for r in range(world)]
    for p in workers:
        p.start()
    medians = dict(results.get() for _ in workers)
    for p in workers:
        p.join()
    return medians


rows = {world: run_world(world, PORT + i) for i, world in enumerate((1, 2, 4))}
one, wall_one = rows[1][0]["train"], rows[1][0]["wall"]
print("mean ms per step on rank 0: training only, then with its evaluations")
print("world  training  speedup  |  with evaluation  speedup")
for world, ranks in rows.items():
    train, wall = ranks[0]["train"], ranks[0]["wall"]
    print(f"{world:>5}  {train:8.2f}  {one / train:7.2f}  |  {wall:15.2f}  {wall_one / wall:7.2f}")
