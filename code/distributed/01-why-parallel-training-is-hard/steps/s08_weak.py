import multiprocessing as mp
import time

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import all_reduce_mean, connect, global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

STEPS, EVAL_EVERY, PER_RANK, BLOCK, WIDTH, PORT = 400, 25, 32, 32, 128, 29520
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def worker(rank, world, port, results):
    torch.manual_seed(1)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    group = connect(rank, world, port)
    clock, curve = 0.0, []
    for step in range(1, STEPS + 1):
        t0 = time.perf_counter()
        x, y = global_batch(train_data, g, world, PER_RANK, BLOCK, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        all_reduce_mean(group, model.parameters())
        opt.step()
        clock += time.perf_counter() - t0
        if step % EVAL_EVERY == 0:  # every rank evaluates, so nobody waits, and the clock is stopped
            curve.append((step, clock, evaluate(model, val_data, BLOCK)[0]))
    if rank == 0:
        results.put(curve)


def run_world(world, port):
    ctx = mp.get_context("fork")
    results = ctx.Queue()
    workers = [ctx.Process(target=worker, args=(r, world, port, results)) for r in range(world)]
    for p in workers:
        p.start()
    curve = results.get()
    for p in workers:
        p.join()
    return curve


curves = {world: run_world(world, PORT + i) for i, world in enumerate((1, 2, 4))}
target = curves[1][-1][2]
rate1 = PER_RANK * STEPS / curves[1][-1][1]
print(f"{PER_RANK} windows per rank; target: val {target:.3f}, where one process ends")
print("world  examples/s  speedup  | reaches target at step  after s  speedup")
for world, curve in curves.items():
    rate = world * PER_RANK * STEPS / curve[-1][1]
    step, seconds = next((s, t) for s, t, v in curve if v <= target)
    print(f"{world:>5}  {rate:10.0f}  {rate / rate1:7.2f}  | {step:>22}  {seconds:7.2f}  "
          f"{curves[1][-1][1] / seconds:7.2f}")
