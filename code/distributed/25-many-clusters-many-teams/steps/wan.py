"""Four real ranks on this laptop, ranks 0 and 1 at the east site and 2 and 3 at the west one. Every message from one
site to the other first waits a one-way delay, injected in lab.collectives.send, and, with `link`, its size over that
rate. Injected, not measured on a real link."""
import multiprocessing as mp
import time

import lab.collectives as col
import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

PORT, WORLD, PER_RANK, BLOCK, WIDTH, STEPS = 29970, 4, 8, 32, 32, 32
SITE = {0: "east", 1: "east", 2: "west", 3: "west"}
tok, tokens = load_sample()
train_data, val_data = split(tokens)
_send = col.send


def delayed(delay, link=None):
    """send, with every message across the ocean held for the delay, and for its size over `link` bytes per second."""
    def send(group, peer, tensor):
        if SITE[peer] != SITE[group.rank]:
            time.sleep(delay + (tensor.numel() * tensor.element_size() / link if link else 0.0))
        _send(group, peer, tensor)
    return send


def mean_of(group, t, ranks):
    """The mean of t over `ranks`, by sending to each of them and receiving from each: fine for two or four."""
    total = t.clone()
    for peer in ranks:
        if peer != group.rank:
            total += col.exchange(group, peer, t, peer, t)
    return total / len(ranks)


def worker(rank, queue, delay, every, steps, link=None):
    """every=1: all-reduce the gradients over both sites at every step. every=H > 1: all-reduce them within the site
    at every step, and average the weights over both sites every H steps (local SGD, ch. 9, one level up)."""
    col.send = delayed(delay, link)
    group = col.connect_mesh(rank, WORLD, PORT, timeout=120)
    torch.manual_seed(0)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    params = list(model.parameters())
    opt = torch.optim.SGD(params, lr=1.0, momentum=0.9)
    g = torch.Generator().manual_seed(100)
    site = [r for r in range(WORLD) if SITE[r] == SITE[rank]]
    start = time.perf_counter()
    for step in range(steps):
        x, y = global_batch(train_data, g, WORLD, PER_RANK, BLOCK, rank)
        opt.zero_grad()
        F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
        flat = torch.cat([p.grad.reshape(-1) for p in params])
        mean = col.all_reduce(group, flat) if every == 1 else mean_of(group, flat, site)
        for p, m in zip(params, torch.split(mean, [p.numel() for p in params]), strict=True):
            p.grad.copy_(m.view_as(p))
        opt.step()
        if every > 1 and (step + 1) % every == 0:
            weights = col.all_reduce(group, torch.cat([p.detach().reshape(-1) for p in params]))
            with torch.no_grad():
                for p, w in zip(params, torch.split(weights, [p.numel() for p in params]), strict=True):
                    p.copy_(w.view_as(p))
    seconds = (time.perf_counter() - start) / steps
    queue.put((rank, seconds, evaluate(model, val_data, BLOCK)[0]))


def run(delay, every=1, steps=STEPS, link=None):
    """The slowest rank's seconds per step, and rank 0's validation loss."""
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, queue, delay, every, steps, link)) for r in range(WORLD)]
    for p in procs:
        p.start()
    results = sorted((queue.get(timeout=600) for _ in procs), key=lambda r: r[0])
    for p in procs:
        p.join(timeout=30)
        if p.is_alive():
            p.kill()
    return max(r[1] for r in results), results[0][2]
