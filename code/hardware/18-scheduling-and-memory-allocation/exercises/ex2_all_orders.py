"""s02's graph with 2 and 3 branches: every valid order, and the spread of their peaks."""
import collections

import common  # noqa: F401
import torch
from liveness import greedy_order, peak, topological_orders
from s01_lifetimes import traced_graph
from s02_two_orders import Branches, branch_first

for k in (2, 3):
    graph, keep = traced_graph(Branches(k=k), torch.randn(64, 256))
    peaks = collections.Counter(peak(graph, o, keep) // 1024 for o in topological_orders(graph))
    print(f"{k} branches, {len(graph)} operations: {sum(peaks.values())} valid orders")
    print("  peak KiB: number of orders: " + ", ".join(f"{p}: {n}" for p, n in sorted(peaks.items())))
    print(f"  as traced {peak(graph, tuple(graph), keep) // 1024}, branch by branch "
          f"{peak(graph, branch_first(graph), keep) // 1024}, greedy "
          f"{peak(graph, greedy_order(graph, keep), keep) // 1024}")
