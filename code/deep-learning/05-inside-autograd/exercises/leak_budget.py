"""The bytes a kept loss holds per step: counted from saved tensors, and measured from the process's memory.

Each row runs in a fresh process, or the allocator reuses what the last row freed and the slope reads zero.
"""
import resource
import subprocess
import sys

import torch
from torch import nn


def rss():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * resource.getpagesize()


def row(batch, width, depth, steps):
    torch.manual_seed(0)
    layers = [nn.Linear(64, width), nn.ReLU()]
    for _ in range(depth - 1):
        layers += [nn.Linear(width, width), nn.ReLU()]
    model = nn.Sequential(*layers, nn.Linear(width, 10))
    x, y = torch.randn(batch, 64), torch.randint(0, 10, (batch,))
    shared = {p.data_ptr() for p in model.parameters()} | {x.data_ptr(), y.data_ptr()}
    saved = {}

    def pack(t):
        if t.data_ptr() not in shared:
            saved[t.data_ptr()] = t.nbytes
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        nn.functional.cross_entropy(model(x), y)
    total, start = 0.0, rss()
    for _ in range(steps):
        total = total + nn.functional.cross_entropy(model(x), y)
    measured = (rss() - start) / steps
    n = sum(p.numel() for p in model.parameters())
    kept = sum(saved.values())
    print(f"batch {batch:4d} width {width:4d} depth {depth}  params {n:7d}  kept {kept:7d}  "
          f"measured {measured:8.0f} bytes/step  per parameter {measured / n:6.2f}  ratio {measured / kept:.2f}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        row(*map(int, sys.argv[1:]))
    else:
        rows = ((64, 256, 1, 3000), (256, 256, 1, 1000), (64, 64, 1, 3000), (64, 1024, 1, 800), (64, 256, 3, 1000))
        for args in rows:
            subprocess.run([sys.executable, __file__, *map(str, args)], check=True)
