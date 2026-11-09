import multiprocessing as mp

import torch
import torch.nn.functional as F
from lab.collectives import all_gather, all_reduce, connect_mesh
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

PORT, WORLD, PER_RANK, BLOCK, WIDTH, STEPS, RATE, FRACTION = 29660, 4, 8, 32, 32, 300, 1.0, 0.01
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


METHODS = {"all-reduce": dense, "top 1 %": top_k, "top 1 % + feedback": top_k_feedback}


def reduce_grad(group, model, state):
    """Replace each rank's gradient by the mean over ranks, as the chosen method estimates it."""
    params = list(model.parameters())
    mean = METHODS[state["method"]](group, flat(p.grad for p in params), state)
    for p, g in zip(params, unflat(mean, params), strict=True):
        p.grad.copy_(g)


def worker(rank, port, seed, queue, method="all-reduce"):
    group = connect_mesh(rank, WORLD, port, timeout=60)
    torch.manual_seed(seed)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    opt = torch.optim.SGD(model.parameters(), lr=RATE, momentum=0.9)
    g = torch.Generator().manual_seed(100 + seed)
    state = {"method": method}
    for _ in range(STEPS):
        x, y = global_batch(train_data, g, WORLD, PER_RANK, BLOCK, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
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


for method in ("top 1 %", "top 1 % + feedback"):
    results = run(PORT, method=method)
    sent, val = results[0][2] / STEPS, results[0][1]
    print(f"{method:>18s}: {sent:9,.0f} bytes sent per rank per step, validation loss {val:.3f}")
