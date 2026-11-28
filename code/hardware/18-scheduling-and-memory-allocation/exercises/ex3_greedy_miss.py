"""s03's worst graph for the greedy order: its operations, the greedy order and a best one."""
import random

import common  # noqa: F401
from liveness import greedy_order, live_bytes, peak, topological_orders
from s03_greedy import random_graph

rng, worst = random.Random(0), None
for _ in range(200):
    graph = random_graph(rng)
    sinks = tuple(n for n in graph if not any(n in v.inputs for v in graph.values()))
    best = min(topological_orders(graph), key=lambda o: peak(graph, o, sinks))
    greedy = greedy_order(graph, sinks)
    ratio = peak(graph, greedy, sinks) / peak(graph, best, sinks)
    if worst is None or ratio > worst[0]:
        worst = (ratio, graph, sinks, greedy, best)
ratio, graph, sinks, greedy, best = worst
for name, node in graph.items():
    print(f"  {name}: {node.nbytes // 1024} KiB, reads {', '.join(node.inputs) or '-'}")
for label, order in (("greedy", greedy), ("best", best)):
    print(f"{label:6s}: {' '.join(order)}; live KiB "
          f"{' '.join(str(b // 1024) for b in live_bytes(graph, order, sinks))}")
