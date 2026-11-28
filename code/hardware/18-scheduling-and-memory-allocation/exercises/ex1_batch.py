"""s01's 4-block MLP at batch sizes 16 to 256: peak live bytes and the tensor that peaks."""
import common  # noqa: F401
import torch
from liveness import live_bytes
from s01_lifetimes import Block, traced_graph
from torch import nn

model = nn.Sequential(*[Block() for _ in range(4)])
for batch in (16, 64, 256):
    graph, keep = traced_graph(model, torch.randn(batch, 256))
    order = tuple(graph)
    live = live_bytes(graph, order, keep)
    i = live.index(max(live))
    print(f"batch {batch:3d}: peak {max(live) // 1024:5d} KiB while {order[i]} runs, "
          f"{max(live) / batch / 1024:.0f} KiB per example; the largest tensor "
          f"{max(n.nbytes for n in graph.values()) // 1024} KiB")
