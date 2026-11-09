import multiprocessing as mp
import time

import numpy as np
import torch
import torch.nn.functional as F
from lab.collectives import all_gather, all_reduce, connect_mesh, throttle
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

PORT, WORLD, PER_RANK, BLOCK, WIDTH, STEPS, RATE, FRACTION = 29660, 4, 8, 32, 32, 25, 1.0, 0.01
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def flat(tensors):
    return torch.cat([t.reshape(-1) for t in tensors])


def unflat(vector, like):
    """Split a flat vector into tensors shaped like the tensors of `like`."""
    sizes = [t.numel() for t in like]
    return [v.view_as(t) for v, t in zip(torch.split(vector, sizes), like, strict=True)]


def dense(group, grad, state):
    return all_reduce(group, grad)


def sparse_mean(group, idx, values, n):
    """Every rank sends k (index, value) pairs; the mean over ranks counts every value not sent as zero."""
    pairs = all_gather(group, torch.cat([idx.to(torch.int32), values.view(torch.int32)]))
    total, k = torch.zeros(n), len(idx)
    for chunk in pairs.split(2 * k):  # in rank order
        total.index_add_(0, chunk[:k].long(), chunk[k:].view(torch.float32))
    return total / WORLD


def top_k(group, grad, state):
    """Send only the largest 1 % of the gradient, by magnitude; drop the rest."""
    idx = grad.abs().topk(max(1, int(FRACTION * grad.numel()))).indices
    return sparse_mean(group, idx, grad[idx], grad.numel())


def top_k_feedback(group, grad, state):
    """Error feedback: add what earlier steps did not send, send the top 1 % of that, keep the rest for later."""
    total = state.get("residual", 0) + grad
    idx = total.abs().topk(max(1, int(FRACTION * grad.numel()))).indices
    state["residual"] = total.index_fill(0, idx, 0.0)  # everything but what is sent now
    return sparse_mean(group, idx, total[idx], grad.numel())


def gather_decoded(group, payload, decode):
    """All-gather every rank's bytes and average what `decode` makes of each rank's share."""
    return sum(decode(chunk) for chunk in all_gather(group, payload).split(len(payload))) / WORLD


def int8_feedback(group, grad, state):
    """8 bits per value: a scale, then each value rounded to one of 255 levels; the rounding is kept for later."""
    total = state.get("residual", 0) + grad
    scale = total.abs().max() / 127
    q = torch.round(total / scale).to(torch.int8)
    state["residual"] = total - q * scale
    payload = torch.cat([scale.reshape(1).view(torch.uint8), q.view(torch.uint8)])
    return gather_decoded(group, payload, lambda c: c[4:].view(torch.int8) * c[:4].view(torch.float32))


def sign(group, grad, state, feedback=False):
    """One bit per value, its sign, and one scale: the mean magnitude."""
    total = state.get("residual", 0) + grad if feedback else grad
    scale, positive = total.abs().mean(), total >= 0
    if feedback:
        state["residual"] = total - scale * (2 * positive - 1)
    payload = torch.cat([scale.reshape(1).view(torch.uint8), torch.from_numpy(np.packbits(positive.numpy()))])
    n = grad.numel()

    def decode(c):
        bits = torch.from_numpy(np.unpackbits(c[4:].numpy(), count=n).astype(np.float32))
        return (2 * bits - 1) * c[:4].view(torch.float32)

    return gather_decoded(group, payload, decode)


METHODS = {"all-reduce": dense, "top 1 %": top_k, "top 1 % + feedback": top_k_feedback,
           "8 bits + feedback": int8_feedback, "sign": sign,
           "sign + feedback": lambda group, grad, state: sign(group, grad, state, feedback=True)}


def reduce_grad(group, model, state):
    """Replace each rank's gradient by the mean over ranks, as the chosen method estimates it."""
    params = list(model.parameters())
    mean = METHODS[state["method"]](group, flat(p.grad for p in params), state)
    for p, g in zip(params, unflat(mean, params), strict=True):
        p.grad.copy_(g)


def average_weights(group, model):
    """Local SGD's communication: replace each rank's weights by the mean over ranks."""
    params = list(model.parameters())
    mean = all_reduce(group, flat(p.detach() for p in params))
    with torch.no_grad():
        for p, w in zip(params, unflat(mean, params), strict=True):
            p.copy_(w)


def worker(rank, port, seed, queue, method="all-reduce", rate=RATE, local=0, link=None):
    group = connect_mesh(rank, WORLD, port, timeout=60)
    throttle(group, link)  # None: loopback as it is
    torch.manual_seed(seed)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    opt = torch.optim.SGD(model.parameters(), lr=rate, momentum=0.9)
    g = torch.Generator().manual_seed(100 + seed)
    state = {"method": method}
    step_times, talk_times = [], []
    for step in range(STEPS):
        start = time.perf_counter()
        x, y = global_batch(train_data, g, WORLD, PER_RANK, BLOCK, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        talk = time.perf_counter()
        if not local:
            reduce_grad(group, model, state)
        opt.step()
        if local and ((step + 1) % local == 0 or step + 1 == STEPS):
            average_weights(group, model)
        done = time.perf_counter()
        step_times.append(done - start)
        talk_times.append(done - talk)  # compress, send, decode, and the optimiser step
    times = (sum(step_times[5:]) / (STEPS - 5), sum(talk_times[5:]) / (STEPS - 5))
    queue.put((rank, evaluate(model, val_data, BLOCK)[0], group.sent, times))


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


RUNS = (("all-reduce", 0), ("local SGD, H = 8", 8), ("top 1 %", 0), ("top 1 % + feedback", 0),
        ("8 bits + feedback", 0), ("sign + feedback", 0))
LINKS = (1e9, 1e8, 1e7, 1e6)
print("ms per step under an injected limit per rank and direction (mean of steps 6 to 25, slowest rank)")
print("method              " + "".join(f"{link / 1e6:>9.0f} MB/s" for link in LINKS))
for name, local in RUNS:
    cells = [max(r[3] for r in run(PORT, method="all-reduce" if local else name, local=local, link=link))[0]
             for link in LINKS]
    print(f"{name:<19s} " + "".join(f"{1000 * t:14.1f}" for t in cells))
