import datetime
import multiprocessing as mp

import torch
import torch.distributed as dist

PORT, WORLD = 29550, 4


def start(rank, world, port):
    """Join a group of `world` processes; rank 0 hosts the address book at the port."""
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=5))


def worker(rank, world, port, queue):
    start(rank, world, port)
    t = torch.tensor([float(rank)])
    dist.all_reduce(t)  # a sum, unless told otherwise
    who = f"rank {dist.get_rank()} of {dist.get_world_size()}, backend {dist.get_backend()}"
    queue.put((rank, f"{who}, sum of the ranks {t.item():.0f}"))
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


for line in run(WORLD, PORT):
    print(line)
