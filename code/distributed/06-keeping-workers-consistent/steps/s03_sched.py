import multiprocessing as mp

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import all_reduce_mean, connect, digest, global_batch
from lab.model import TinyGPT
from lab.trainer import split, windows

PORT, BATCH, BLOCK, WIDTH, STEPS = 29620, 32, 32, 32, 300
tok, tokens = load_sample()
train_data, val_data = split(tokens)
val_starts = torch.randint(len(val_data) - BLOCK - 1, (64,), generator=torch.Generator().manual_seed(3))


def make_model(seed):
    torch.manual_seed(seed)
    return TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)


def val_loss(model):
    x, y = windows(val_data, val_starts, BLOCK)
    with torch.no_grad():
        return F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()


def worker(rank, world, port, queue):
    group = connect(rank, world, port, timeout=60)
    model = make_model(seed=1)  # one seed on every rank: the same initial weights
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    g = torch.Generator().manual_seed(2)  # one seed on every rank: the same global batches
    for _ in range(STEPS):
        x, y = global_batch(train_data, g, world, BATCH // world, BLOCK, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        all_reduce_mean(group, model.parameters())
        opt.step()
        if rank == 0:  # the schedule stepped where the logging happens
            sched.step()
    queue.put((rank, digest(model), val_loss(model)))


def run(world, port, target=worker):
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=target, args=(r, world, port, queue)) for r in range(world)]
    for p in procs:
        p.start()
    results = sorted(queue.get(timeout=300) for _ in procs)
    for p in procs:
        p.join()
    return results


for rank, fingerprint, val in run(4, PORT):
    print(f"rank {rank}: weights {fingerprint}, validation loss {val:.4f}")
