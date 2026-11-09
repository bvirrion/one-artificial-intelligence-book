import datetime
import multiprocessing as mp
import os
import time

os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"  # before torch: silence the warning that the flag is not needed here

import torch
import torch.distributed as dist
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import split
from torch.nn.parallel import DistributedDataParallel as DDP

PORT, BATCH, BLOCK, WIDTH, STEPS = 29550, 32, 32, 32, 100
tok, tokens = load_sample()
train_data, _ = split(tokens)


def start(rank, world, port):
    """Join a group of `world` processes; rank 0 hosts the address book at the port."""
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=5))


def make_model():
    torch.manual_seed(1)
    return TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)


def train(model, world, rank, steps, losses):
    """The loop of one process, on this rank's slice of each global batch; `losses` keeps what it reached."""
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    for _ in range(steps):
        x, y = global_batch(train_data, g, world, BATCH // world, BLOCK, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())


def worker(rank, world, port, queue):
    start(rank, world, port)
    times = {}
    for find in (False, True, False, True):  # alternate, so that a slow moment of the laptop hits both
        model = DDP(make_model(), find_unused_parameters=find)
        start_time = time.perf_counter()
        train(model, world, rank, STEPS, [])
        times.setdefault(find, []).append((time.perf_counter() - start_time) / STEPS * 1000)
    queue.put((rank, {find: min(t) for find, t in times.items()}))
    dist.destroy_process_group()


def run(world, port, target=worker):
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=target, args=(r, world, port, queue)) for r in range(world)]
    for p in procs:
        p.start()
    results = dict(queue.get(timeout=120) for _ in procs)
    for p in procs:
        p.join()
    return [results[r] for r in range(world)]


times = run(2, PORT)[0]
print(f"ms per step on rank 0, best of two runs of {STEPS} steps, a model with no unused parameter")
print(f"find_unused_parameters=False {times[False]:6.2f}")
print(f"find_unused_parameters=True  {times[True]:6.2f}  ({times[True] / times[False]:.2f} times)")
