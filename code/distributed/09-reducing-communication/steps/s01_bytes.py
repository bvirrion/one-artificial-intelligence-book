import multiprocessing as mp

import torch
import torch.nn.functional as F
from lab.collectives import all_reduce, connect_mesh
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

PORT, WORLD, PER_RANK, BLOCK, WIDTH, STEPS, RATE = 29660, 4, 8, 32, 32, 300, 1.0
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def flat(tensors):
    return torch.cat([t.reshape(-1) for t in tensors])


def unflat(vector, like):
    """Split a flat vector into tensors shaped like the tensors of `like`."""
    sizes = [t.numel() for t in like]
    return [v.view_as(t) for v, t in zip(torch.split(vector, sizes), like, strict=True)]


def reduce_grad(group, model, state):
    """Replace each rank's gradient by the mean over ranks: the function the chapter replaces, method by method."""
    params = list(model.parameters())
    mean = all_reduce(group, flat(p.grad for p in params))
    for p, g in zip(params, unflat(mean, params), strict=True):
        p.grad.copy_(g)


def worker(rank, port, seed, queue):
    group = connect_mesh(rank, WORLD, port, timeout=60)
    torch.manual_seed(seed)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    opt = torch.optim.SGD(model.parameters(), lr=RATE, momentum=0.9)
    g = torch.Generator().manual_seed(100 + seed)
    state = {}
    for _ in range(STEPS):
        x, y = global_batch(train_data, g, WORLD, PER_RANK, BLOCK, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        reduce_grad(group, model, state)
        opt.step()
    queue.put((rank, evaluate(model, val_data, BLOCK)[0], group.sent, flat(model.parameters()).detach().numpy()))


def run(port, seed=0):
    """Four ranks; for each, its validation loss, the bytes it sent and its weights."""
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, port, seed, queue)) for r in range(WORLD)]
    for p in procs:
        p.start()
    results = sorted((queue.get(timeout=600) for _ in procs), key=lambda r: r[0])
    for p in procs:
        p.join()
    return results


results = run(PORT)
n = sum(p.numel() for p in TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK).parameters())
print(f"{n:,} parameters, {4 * n:,} bytes of gradient per rank per step")
print(f"ring all-reduce over {WORLD} ranks: {results[0][2] / STEPS:,.0f} bytes sent per rank per step")
total = sum(r[2] for r in results)
print(f"after {STEPS} steps: validation loss {results[0][1]:.3f}, {total / 1e6:.1f} MB sent in all")
