"""Memory planned before the run: one arena, an offset for every tensor of s02's graph, by
first fit on lifetimes. Arena size against the sum of the sizes and against the peak."""
import textwrap

import torch
from liveness import last_uses, live_bytes
from s01_lifetimes import traced_graph
from s02_two_orders import Branches, branch_first


def first_fit(graph, order, keep=(), largest_first=True):
    """Place each tensor at the lowest offset free during its whole lifetime."""
    birth = {name: i for i, name in enumerate(order)}
    last = last_uses(graph, order, keep)
    names = sorted(order, key=lambda n: -graph[n].nbytes) if largest_first else order
    offsets = {}
    for name in names:
        size, offset = graph[name].nbytes, 0
        busy = sorted((offsets[o], offsets[o] + graph[o].nbytes) for o in offsets
                      if birth[o] <= last[name] and birth[name] <= last[o])
        for start, end in busy:                 # slide past every block in the way
            if offset + size <= start:
                break
            offset = max(offset, end)
        offsets[name] = offset
    return offsets, max(offsets[n] + graph[n].nbytes for n in offsets)


if __name__ == "__main__":
    graph, keep = traced_graph(Branches(), torch.randn(64, 256))
    total = sum(n.nbytes for n in graph.values())
    orders = {"as traced": tuple(graph), "branch by branch": branch_first(graph)}
    for label, order in orders.items():
        print(f"{label}: sum of sizes {total // 1024} KiB, peak live "
              f"{max(live_bytes(graph, order, keep)) // 1024} KiB")
        for largest in (False, True):
            offsets, size = first_fit(graph, order, keep, largest)
            rule = "largest first " if largest else "in birth order"
            print(f"  first fit, {rule}: arena {size // 1024} KiB")
    offsets, _ = first_fit(graph, branch_first(graph), keep)
    print(textwrap.fill("offsets (KiB), branch by branch: " + ", ".join(
        f"{n} {offsets[n] // 1024}" for n in branch_first(graph)), 86, subsequent_indent="  "))
