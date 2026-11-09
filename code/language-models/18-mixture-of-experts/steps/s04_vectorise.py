import time

import torch
from lab.gpt import GPTConfig
from lab.modern import MoEFeedForward

torch.manual_seed(0)
moe = MoEFeedForward(GPTConfig(528, 64, 4, 2, 64), experts=16, top_k=2)
flat = torch.randn(1024, 64)  # one batch: 16 windows of 64 tokens
weight, chosen = moe.router(flat).softmax(-1).topk(2, dim=-1)
weight = weight / weight.sum(-1, keepdim=True)


def by_token():
    out = torch.zeros_like(flat)
    for i in range(len(flat)):
        for w, e in zip(weight[i], chosen[i], strict=True):
            out[i] += w * moe.experts[e](flat[i])
    return out


def by_expert(column=True):
    out = torch.zeros_like(flat)
    for e, expert in enumerate(moe.experts):
        token, slot = (chosen == e).nonzero(as_tuple=True)
        w = weight[token, slot, None] if column else weight[token, slot]
        out.index_add_(0, token, expert(flat[token]) * w)
    return out


def every_expert():
    every = torch.stack([expert(flat) for expert in moe.experts], 1)  # (N, E, d)
    picked = every.gather(1, chosen[..., None].expand(-1, -1, 64))  # (N, k, d)
    return (picked * weight[..., None]).sum(1)


with torch.no_grad():
    try:
        by_expert(column=False)
    except RuntimeError as err:
        print(f"weights without their column:\n  RuntimeError: {err}")
    layer = moe(flat)
    for f in (by_token, by_expert, every_expert):
        times = []
        for _ in range(3):
            start = time.perf_counter()
            out = f()
            times.append(time.perf_counter() - start)
        gap = (out - layer).abs().max()
        print(f"{f.__name__:13s} laptop {1000 * min(times):7.1f} ms   difference {gap:.1e}")
