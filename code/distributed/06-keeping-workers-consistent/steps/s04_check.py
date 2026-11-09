import multiprocessing as mp
import time

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import PeerLost, agree, all_reduce_mean, connect, digest, global_batch
from lab.model import TinyGPT
from lab.trainer import split, windows

PORT, BATCH, BLOCK, WIDTH, STEPS, CHECK = 29621, 32, 32, 32, 300, 25
BROKEN = True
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
    spent = {"steps": 0.0, "checks": 0.0}
    for step in range(1, STEPS + 1):
        start = time.perf_counter()
        x, y = global_batch(train_data, g, world, BATCH // world, BLOCK, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        all_reduce_mean(group, model.parameters())
        opt.step()
        if rank == 0 or not BROKEN:  # BROKEN: the schedule of the run above
            sched.step()
        spent["steps"] += time.perf_counter() - start
        if step % CHECK == 0:  # every rank sends its fingerprint to rank 0, which compares
            start = time.perf_counter()
            try:
                agree(group, digest(model))
            except (AssertionError, PeerLost) as error:
                queue.put((rank, step, type(error).__name__, spent))
                return
            spent["checks"] += time.perf_counter() - start
    queue.put((rank, STEPS, "none", spent))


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


for broken in (True, False):
    BROKEN = broken  # read by the workers, which fork after this line
    print("schedule on rank 0 only" if broken else "schedule on every rank")
    for rank, step, error, spent in run(4, PORT + broken):
        share = spent["checks"] / spent["steps"]
        outcome = "ran to the end" if error == "none" else f"stopped by {error}"
        print(f"  rank {rank}: step {step}, {outcome}; checks took {100 * share:.1f} % of the step time")
