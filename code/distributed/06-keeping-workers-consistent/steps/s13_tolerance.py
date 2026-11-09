import multiprocessing as mp

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import all_reduce_mean, connect, global_batch
from lab.model import TinyGPT
from lab.trainer import split

PORT, BATCH, BLOCK, WIDTH, STEPS = 29627, 32, 32, 32, 300
BROKEN = False
tok, tokens = load_sample()
train_data, _ = split(tokens)


def make_model(seed):
    torch.manual_seed(seed)
    return TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)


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
        if rank == 0 or not BROKEN:  # BROKEN: the schedule on rank 0 only
            sched.step()
    queue.put((rank, torch.cat([p.detach().flatten() for p in model.parameters()]).numpy()))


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


def weights(world, port, broken=False):
    global BROKEN
    BROKEN = broken  # read by the workers, which fork after this line
    return torch.from_numpy(run(world, port)[0][1])  # rank 0's weights


one, four, again, broken = weights(1, PORT), weights(4, PORT + 1), weights(4, PORT + 2), weights(4, PORT + 3, True)
print(f"largest weight                              {four.abs().max():.4f}")
print(f"4 ranks against 4 ranks, a second run       {(four - again).abs().max():.1e}")
print(f"1 rank against 4 ranks                      {(four - one).abs().max():.1e}")
print(f"schedule on rank 0 only, against 4 ranks    {(four - broken).abs().max():.1e}")
