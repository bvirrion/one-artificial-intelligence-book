import contextlib
import datetime
import multiprocessing as mp

import torch
import torch.distributed as dist
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import split
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook
from torch.nn.parallel import DistributedDataParallel as DDP

PORT, BATCH, BLOCK, WIDTH, STEPS, MICRO = 29550, 32, 32, 32, 3, 4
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
    totals = {}
    for skip in (False, True):  # without no_sync, then with it on all micro-batches but the last
        model, seen = DDP(make_model()), []
        model.register_comm_hook(seen, lambda seen, bucket: seen.append(1) or allreduce_hook(None, bucket))
        g = torch.Generator().manual_seed(2)
        totals[skip] = []
        for micro in range(MICRO):  # four micro-batches, gradients adding up in p.grad, one optimiser step
            x, y = global_batch(train_data, g, world, BATCH // world, BLOCK, rank)
            quiet = model.no_sync() if skip and micro < MICRO - 1 else contextlib.nullcontext()
            with quiet:
                F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
            totals[skip].append(len(seen))
    queue.put((rank, totals))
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


for skip, totals in run(4, PORT)[0].items():
    print(f"no_sync on the first {MICRO - 1 if skip else 0}: all-reduces so far after each micro-batch {totals}")
