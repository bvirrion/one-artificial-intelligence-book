import resource

import torch
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 10))
x, y = torch.randn(64, 64), torch.randint(0, 10, (64,))


def nodes(fn):
    seen, stack = set(), [fn]
    while stack:
        f = stack.pop()
        if f is not None and f not in seen:
            seen.add(f)
            stack.extend(g for g, _ in f.next_functions)
    return len(seen)


def rss():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * resource.getpagesize() / 2**20


for name, keep in (("total += loss.item()", False), ("total += loss", True)):
    total, start = 0.0, rss()
    for _ in range(4000):
        loss = nn.functional.cross_entropy(model(x), y)
        total = total + (loss if keep else loss.item())
    n = nodes(total.grad_fn) if keep else 0
    print(f"{name:21s} graph nodes {n:6d}  memory grew {rss() - start:7.1f} MiB")
    del total, loss
