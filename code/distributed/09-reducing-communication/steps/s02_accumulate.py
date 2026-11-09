import multiprocessing as mp

import torch
import torch.nn.functional as F
from lab.collectives import all_reduce, connect_mesh
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

PORT, WORLD, PER_RANK, BLOCK, WIDTH, STEPS, RATE, ACCUM = 29660, 4, 8, 32, 32, 300, 1.0, 4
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


def worker(rank, port, seed, queue, accum=1, big=False):
    """`accum` micro-batches per step, each reduced (accum = 1) or only their sum; `big`: one batch of them all."""
    group = connect_mesh(rank, WORLD, port, timeout=60)
    torch.manual_seed(seed)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    opt = torch.optim.SGD(model.parameters(), lr=RATE, momentum=0.9)
    g = torch.Generator().manual_seed(100 + seed)
    state = {}
    for _ in range(STEPS // accum):
        micro = [global_batch(train_data, g, WORLD, PER_RANK, BLOCK, rank) for _ in range(accum)]
        if big:
            micro = [(torch.cat([x for x, _ in micro]), torch.cat([y for _, y in micro]))]
        opt.zero_grad()
        for x, y in micro:
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten()) / len(micro)
            loss.backward()  # gradients add up in .grad; nothing is sent
        reduce_grad(group, model, state)
        opt.step()
    queue.put((rank, evaluate(model, val_data, BLOCK)[0], group.sent, flat(model.parameters()).detach().numpy()))


def run(port, seed=0, **options):
    """Four ranks; for each, its validation loss, the bytes it sent and its weights."""
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, port, seed, queue), kwargs=options) for r in range(WORLD)]
    for p in procs:
        p.start()
    results = sorted((queue.get(timeout=600) for _ in procs), key=lambda r: r[0])
    for p in procs:
        p.join()
    return results


every = run(PORT)
accumulated = run(PORT + 4, accum=ACCUM)
big = run(PORT + 8, accum=ACCUM, big=True)
print(f"accumulated against one batch of {ACCUM * PER_RANK} per rank: largest weight difference "
      f"{abs(accumulated[0][3] - big[0][3]).max():.1e}")
for name, (_, val, sent, _) in (("reduce every micro-batch", every[0]), (f"reduce every {ACCUM}", accumulated[0])):
    print(f"{name:>24s}: {sent / 1e6:5.1f} MB sent by rank 0, validation loss {val:.3f}")
