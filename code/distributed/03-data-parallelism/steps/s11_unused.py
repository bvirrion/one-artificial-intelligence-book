import datetime
import multiprocessing as mp
import textwrap

import torch
import torch.distributed as dist
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import split
from torch import nn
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
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    model.spare = nn.Linear(WIDTH, tok.vocab_size)  # a second head, kept for later: registered, never called
    return model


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
    losses = []
    try:
        train(model, world, rank, STEPS, losses)
        queue.put((rank, (len(losses), None)))
    except RuntimeError as e:
        queue.put((rank, (len(losses), " ".join(str(e).split()))))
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


results = run(2, PORT)
for rank, (done, _) in enumerate(results):
    print(f"rank {rank}: completed {done} of {STEPS} steps, then RuntimeError")
for sentence in results[0][1].split(". ")[:3]:  # the first three sentences of rank 0's message
    print(textwrap.fill(sentence.rstrip(".") + ".", 100, initial_indent="    ", subsequent_indent="    "))
