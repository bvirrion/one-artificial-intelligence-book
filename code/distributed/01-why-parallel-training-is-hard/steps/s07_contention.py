import multiprocessing as mp
import time

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import split

STEPS, WARMUP, BLOCK, WIDTH = 40, 5, 32, 128
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def ms(seconds):
    return sorted(seconds)[len(seconds) // 2] * 1000


def compute_only(rank, windows, results):
    """Forward and backward on `windows` windows, with no communication at all."""
    torch.manual_seed(1)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    g = torch.Generator().manual_seed(2 + rank)
    times = []
    for step in range(WARMUP + STEPS):
        x, y = global_batch(train_data, g, 1, windows, BLOCK, 0)
        t0 = time.perf_counter()
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        model.zero_grad()
        loss.backward()
        if step >= WARMUP:
            times.append(time.perf_counter() - t0)
    results.put(ms(times))


def side_by_side(processes, windows):
    ctx = mp.get_context("fork")
    results = ctx.Queue()
    workers = [ctx.Process(target=compute_only, args=(r, windows, results)) for r in range(processes)]
    for p in workers:
        p.start()
    medians = [results.get() for _ in workers]
    for p in workers:
        p.join()
    return min(medians), max(medians)


print("processes  windows each  fwd+bwd ms: fastest  slowest")
for processes, windows in ((1, 128), (1, 64), (1, 32), (2, 64), (4, 32)):
    fastest, slowest = side_by_side(processes, windows)
    print(f"{processes:>9}  {windows:>12}  {fastest:19.2f}  {slowest:7.2f}")
