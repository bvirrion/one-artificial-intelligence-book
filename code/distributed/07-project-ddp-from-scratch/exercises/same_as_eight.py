"""Exercise 3: four ranks that all draw the same 8 windows, against one process that draws those 8 alone."""
import multiprocessing as mp

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import all_reduce_mean, connect, digest
from lab.model import TinyGPT
from lab.trainer import split, windows

PORT, PER_RANK, BLOCK, STEPS = 29651, 8, 32, 300
tok, tokens = load_sample()
train_data, _ = split(tokens)


def train(reduce):
    torch.manual_seed(1)
    model = TinyGPT(tok.vocab_size, d=32, block_size=BLOCK)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    for _ in range(STEPS):
        x, y = windows(train_data, torch.randint(len(train_data) - BLOCK - 1, (PER_RANK,), generator=g), BLOCK)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        reduce(model)
        opt.step()
    return digest(model)


def worker(rank, queue):
    group = connect(rank, 4, PORT, timeout=60)
    queue.put((rank, train(lambda model: all_reduce_mean(group, model.parameters()))))


ctx = mp.get_context("fork")
queue = ctx.Queue()
procs = [ctx.Process(target=worker, args=(r, queue)) for r in range(4)]
for p in procs:
    p.start()
ranks = sorted(queue.get(timeout=300) for _ in procs)
for p in procs:
    p.join()
print(f"four ranks, the same 8 windows each: weights {ranks[0][1]}")
print(f"one process, those 8 windows alone : weights {train(lambda model: None)}")
