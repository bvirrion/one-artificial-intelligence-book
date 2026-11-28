"""Four branches on one input, traced as written (every expansion before any reduction),
and the same graph run one branch at a time: both orders valid, their peaks different."""
import textwrap

import torch
from liveness import is_valid, live_bytes
from s01_lifetimes import traced_graph
from torch import nn


class Branches(nn.Module):
    def __init__(self, d=256, ff=1024, k=4):
        super().__init__()
        self.ups = nn.ModuleList(nn.Linear(d, ff) for _ in range(k))
        self.downs = nn.ModuleList(nn.Linear(ff, d) for _ in range(k))

    def forward(self, x):
        hs = [torch.nn.functional.gelu(up(x)) for up in self.ups]
        ys = [self.downs[i](h) for i, h in enumerate(hs)]
        y = ys[0]
        for other in ys[1:]:
            y = y + other
        return y


def branch_first(graph):
    """The same operations, each branch run to its end before the next starts."""
    order, pending = [], list(graph)
    while pending:
        name = next(n for n in pending if set(graph[n].inputs) <= set(order))
        chain = [name]
        while True:                            # follow the branch while it is runnable
            nxt = [n for n in pending if n not in chain and set(graph[n].inputs)
                   <= set(order) | set(chain) and chain[-1] in graph[n].inputs]
            if not nxt:
                break
            chain.append(nxt[0])
        order += chain
        pending = [n for n in pending if n not in chain]
    return tuple(order)


if __name__ == "__main__":
    graph, keep = traced_graph(Branches(), torch.randn(64, 256))
    orders = {"as traced": tuple(graph), "branch by branch": branch_first(graph)}
    for label, order in orders.items():
        live = live_bytes(graph, order, keep)
        print(f"{label}: valid {is_valid(graph, order)}, peak {max(live) // 1024} KiB")
        print(textwrap.fill(" ".join(order), 86, initial_indent="  ", subsequent_indent="  "))
        print("  live KiB: " + " ".join(str(b // 1024) for b in live))
