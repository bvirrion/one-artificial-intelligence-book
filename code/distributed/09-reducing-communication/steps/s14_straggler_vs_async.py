import multiprocessing as mp
import selectors
import time
from collections import Counter

import torch
import torch.nn.functional as F
from lab.collectives import connect_mesh, recv, send
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

PORT, WORLD, BATCH, BLOCK, WIDTH, UPDATES, RATE, SLOW = 29660, 4, 32, 32, 32, 300, 0.0625, 0.03
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def flat(tensors):
    return torch.cat([t.reshape(-1) for t in tensors])


def load(model, vector):
    with torch.no_grad():
        for p, v in zip(model.parameters(), torch.split(vector, [p.numel() for p in model.parameters()]), strict=True):
            p.copy_(v.view_as(p))


def synchronous(group, model, opt, version):
    """Wait for all three gradients, step once with their mean: 300 gradients make 100 updates."""
    for _ in range(UPDATES // (WORLD - 1)):
        grads = []
        for w in range(1, WORLD):  # in rank order: the slow one holds everyone up
            recv(group, w, version)
            grads.append(recv(group, w, flat(model.parameters())))
        sizes = [p.numel() for p in model.parameters()]
        for p, g in zip(model.parameters(), torch.split(sum(grads) / len(grads), sizes), strict=True):
            p.grad = g.view_as(p).clone()
        opt.step()
        version += 1
        for w in range(1, WORLD):
            send(group, w, version)
            send(group, w, flat(model.parameters()).detach())
    for w in range(1, WORLD):  # each worker is sending one last gradient
        recv(group, w, version)
        recv(group, w, flat(model.parameters()))
        send(group, w, torch.full((1,), -1, dtype=torch.int64))


def server(group, queue, sync, rate):
    """Rank 0 holds the weights and the optimiser, and applies each gradient as it arrives, whoever sent it."""
    start = time.perf_counter()
    torch.manual_seed(0)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    opt = torch.optim.SGD(model.parameters(), lr=rate, momentum=0.9)
    weights, version, stale = flat(model.parameters()).detach(), torch.zeros(1, dtype=torch.int64), Counter()
    for worker in range(1, WORLD):
        send(group, worker, version)
        send(group, worker, weights)
    if sync:
        synchronous(group, model, opt, version)
        queue.put((evaluate(model, val_data, BLOCK)[0], version.item(), time.perf_counter() - start))
        return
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
    queue.put((evaluate(model, val_data, BLOCK)[0], version.item(), time.perf_counter() - start))


def worker(group):
    """A worker computes gradients on its own batches, at whatever weights it last received; the last one is slow."""
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    g = torch.Generator().manual_seed(100 + group.rank)
    like = flat(model.parameters()).detach()
    while (version := recv(group, 0, torch.zeros(1, dtype=torch.int64))).item() >= 0:
        load(model, recv(group, 0, like))
        x, y = global_batch(train_data, g, 1, BATCH, BLOCK, 0)
        model.zero_grad()
        F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
        if group.rank == WORLD - 1:
            time.sleep(SLOW)  # a straggler: a slower machine, a busy neighbour
        send(group, 0, version)
        send(group, 0, flat(p.grad for p in model.parameters()))


def process(rank, port, queue, sync, rate):
    group = connect_mesh(rank, WORLD, port, timeout=60)
    if rank == 0:
        server(group, queue, sync, rate)
    else:
        worker(group)


def run(port, sync, rate=RATE):
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=process, args=(r, port, queue, sync, rate)) for r in range(WORLD)]
    for p in procs:
        p.start()
    result = queue.get(timeout=600)
    for p in procs:
        p.join()
    return result


print(f"three workers, one of them {1000 * SLOW:.0f} ms slower per gradient; 300 gradients of 32 windows in all")
for name, sync, rate in (("asynchronous", False, RATE), ("synchronous", True, RATE), ("synchronous", True, 3 * RATE)):
    val, updates, seconds = run(PORT, sync, rate)
    print(f"{name:>12s}, rate {rate:6.4f}: {updates} updates in {seconds:.2f} s, validation loss {val:.3f}")
