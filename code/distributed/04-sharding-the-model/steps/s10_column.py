import datetime
import multiprocessing as mp

import torch
import torch.distributed as dist
import torch.nn.functional as F

PORT, D, H, ROWS = 29577, 64, 256, 512


def start(rank, world, port):
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=5))


def worker(rank, world, port, queue):
    start(rank, world, port)
    torch.manual_seed(1)  # every rank draws the same whole layer, then keeps a slice of it
    full = torch.nn.Linear(D, H)
    n = H // world
    weight, bias = full.weight[rank * n : (rank + 1) * n], full.bias[rank * n : (rank + 1) * n]
    x = torch.randn(ROWS, D, generator=torch.Generator().manual_seed(3))  # the same input on every rank
    mine = F.linear(x, weight, bias)  # this rank's H / world output features
    parts = [torch.empty_like(mine) for _ in range(world)]
    dist.all_gather(parts, mine.detach())
    apart = (torch.cat(parts, dim=1) - full(x)).abs().max().item()
    queue.put((rank, (tuple(weight.shape), tuple(mine.shape), apart)))
    dist.destroy_process_group()


def run(world, port, target=worker):
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=target, args=(r, world, port, queue)) for r in range(world)]
    for p in procs:
        p.start()
    results = dict(queue.get(timeout=60) for _ in procs)
    for p in procs:
        p.join()
    return [results[r] for r in range(world)]


for i, world in enumerate((2, 4)):
    weight, out, apart = run(world, PORT + i)[0]
    print(f"{world} ranks: rank 0 holds weight {weight}, computes {out}; gathered against whole: {apart:.1e}")
