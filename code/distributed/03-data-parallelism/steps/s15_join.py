import datetime
import multiprocessing as mp
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import digest, global_batch
from lab.model import TinyGPT
from lab.trainer import split
from torch.distributed.algorithms.join import Join
from torch.nn.parallel import DistributedDataParallel as DDP

PORT, BATCH, BLOCK, WIDTH, STEPS = 29550, 32, 32, 32, 3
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
    model = DDP(make_model())
    losses, mine = [], STEPS - 1 if rank == 0 else STEPS  # rank 0's shard holds one batch fewer
    begin = time.perf_counter()
    try:
        with Join([model]):  # a rank that runs out shadows the others' all-reduces until all are done
            train(model, world, rank, mine, losses)
        if rank == 0:
            time.sleep(8)  # rank 0 goes on to save a checkpoint, which takes a while
        outcome = "finished"
    except RuntimeError as e:
        outcome = "RuntimeError: " + str(e).split("] ")[-1]  # the message, without the source file of gloo
    seconds = time.perf_counter() - begin
    queue.put((rank, f"{len(losses)} of {mine} steps, {outcome} after {seconds:.0f} s, weights {digest(model.module)}"))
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


for rank, outcome in enumerate(run(4, PORT)):
    print(f"rank {rank}: {outcome}")
