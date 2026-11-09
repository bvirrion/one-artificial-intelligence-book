import multiprocessing as mp
import selectors
from collections import Counter

import torch
import torch.nn.functional as F
from lab.collectives import connect_mesh, recv, send
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

PORT, WORLD, BATCH, BLOCK, WIDTH, UPDATES, RATE = 29660, 4, 32, 32, 32, 300, 0.0625
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def flat(tensors):
    return torch.cat([t.reshape(-1) for t in tensors])


def load(model, vector):
    with torch.no_grad():
        for p, v in zip(model.parameters(), torch.split(vector, [p.numel() for p in model.parameters()]), strict=True):
            p.copy_(v.view_as(p))


def server(group, queue):
    """Rank 0 holds the weights and the optimiser, and applies each gradient as it arrives, whoever sent it."""
    torch.manual_seed(0)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    opt = torch.optim.SGD(model.parameters(), lr=RATE, momentum=0.9)
    weights, version, stale = flat(model.parameters()).detach(), torch.zeros(1, dtype=torch.int64), Counter()
    for worker in range(1, WORLD):
        send(group, worker, version)
        send(group, worker, weights)
    ready = selectors.DefaultSelector()
    for worker in range(1, WORLD):
        ready.register(group.peers[worker], selectors.EVENT_READ, worker)
    stopped = 0
    while stopped < WORLD - 1:
        for key, _ in ready.select():
            worker = key.data
            seen, grad = recv(group, worker, version), recv(group, worker, weights)
            if version.item() >= UPDATES:  # enough: tell this worker to stop
                send(group, worker, torch.full((1,), -1, dtype=torch.int64))
                ready.unregister(group.peers[worker])
                stopped += 1
                continue
            stale[version.item() - seen.item()] += 1  # updates applied since this gradient's weights were sent
            sizes = [p.numel() for p in model.parameters()]
            for p, g in zip(model.parameters(), torch.split(grad, sizes), strict=True):
                p.grad = g.view_as(p).clone()
            opt.step()
            version += 1
            send(group, worker, version)
            send(group, worker, flat(model.parameters()).detach())
    queue.put((evaluate(model, val_data, BLOCK)[0], dict(stale)))


def worker(group):
    """A worker computes gradients on its own batches, at whatever weights it last received."""
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    g = torch.Generator().manual_seed(100 + group.rank)
    like = flat(model.parameters()).detach()
    while (version := recv(group, 0, torch.zeros(1, dtype=torch.int64))).item() >= 0:
        load(model, recv(group, 0, like))
        x, y = global_batch(train_data, g, 1, BATCH, BLOCK, 0)
        model.zero_grad()
        F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
        send(group, 0, version)
        send(group, 0, flat(p.grad for p in model.parameters()))


def process(rank, port, queue):
    group = connect_mesh(rank, WORLD, port, timeout=60)
    if rank == 0:
        server(group, queue)
    else:
        worker(group)


def run(port):
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=process, args=(r, port, queue)) for r in range(WORLD)]
    for p in procs:
        p.start()
    result = queue.get(timeout=600)
    for p in procs:
        p.join()
    return result


for attempt in (1, 2, 3):
    val, stale = run(PORT)
    late = sum(n for k, n in stale.items() if k >= 3)  # the tail varies from run to run: one bucket
    shown = ", ".join(f"{k}: {stale.get(k, 0)}" for k in range(3)) + f", 3 or more: {late}"
    print(f"run {attempt}: {UPDATES} updates from 3 workers, validation loss {val:.3f}; staleness {shown}")
