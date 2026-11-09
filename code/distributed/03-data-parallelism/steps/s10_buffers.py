import datetime
import multiprocessing as mp

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

PORT, WORLD = 29550, 4


def start(rank, world, port):
    """Join a group of `world` processes; rank 0 hosts the address book at the port."""
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=5))


def worker(rank, world, port, queue):
    start(rank, world, port)
    means = {}
    for sync in (True, False):
        torch.manual_seed(0)
        model = DDP(nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4)), forward_sync_buffers=sync)
        g = torch.Generator().manual_seed(10 + rank)
        for _ in range(3):  # each rank's data is shifted by its rank, as shards often differ
            model(torch.randn(16, 4, generator=g) + rank).sum().backward()
        means[sync] = model.module[1].running_mean[0].item()  # a buffer: updated in forward, not by gradients
    queue.put((rank, means))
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


results = run(WORLD, PORT)
for sync in (True, False):
    print(f"forward_sync_buffers={sync}: running mean after 3 steps", " ".join(f"{r[sync]:+.4f}" for r in results))
