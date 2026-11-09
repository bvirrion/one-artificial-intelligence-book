import multiprocessing as mp

import torch
import torch.nn.functional as F
from lab.collectives import all_reduce, connect_mesh
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

PORT, WORLD, PER_RANK, BLOCK, WIDTH, STEPS, RATE = 29660, 4, 8, 32, 32, 300, 3e-3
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


def average_weights(group, model):
    """Local SGD's communication: replace each rank's weights by the mean over ranks."""
    params = list(model.parameters())
    mean = all_reduce(group, flat(p.detach() for p in params))
    with torch.no_grad():
        for p, w in zip(params, unflat(mean, params), strict=True):
            p.copy_(w)


def worker(rank, port, seed, queue, local=0):
    """local = 0: average the gradients every step; local = H: train alone, average the weights every H steps."""
    group = connect_mesh(rank, WORLD, port, timeout=60)
    torch.manual_seed(seed)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    opt = torch.optim.AdamW(model.parameters(), lr=RATE)
    g = torch.Generator().manual_seed(100 + seed)
    state = {}
    for step in range(STEPS):
        x, y = global_batch(train_data, g, WORLD, PER_RANK, BLOCK, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        if not local:
            reduce_grad(group, model, state)
        opt.step()
        if local and (step + 1) % local == 0:
            average_weights(group, model)
    moments = flat(opt.state[p]["exp_avg"] for p in model.parameters())  # Adam's first moment, never averaged
    weights = flat(model.parameters()).detach().numpy()
    queue.put((rank, evaluate(model, val_data, BLOCK)[0], group.sent, weights, moments.numpy()))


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


grads, weights = run(PORT), run(PORT + 4, local=1)
print(f"AdamW, gradients averaged every step: validation loss {grads[0][1]:.3f}")
print(f"AdamW, weights averaged every step:   validation loss {weights[0][1]:.3f}")
print(f"largest weight difference {abs(grads[0][3] - weights[0][3]).max():.1e}")
for name, run_ in (("gradients averaged", grads), ("weights averaged", weights)):
    spread = max(abs(r[4] - run_[0][4]).max() for r in run_) / abs(run_[0][4]).max()
    print(f"{name}: first moments differ between ranks by up to {spread:.0%} of the largest")
