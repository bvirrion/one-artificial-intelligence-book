"""Random graphs of 8 operations: the order as generated, a greedy order and the best of
every valid order (brute force), by peak live bytes."""
import random

from liveness import Node, greedy_order, peak, topological_orders


def random_graph(rng, n=8):
    """Operation i reads one or two earlier tensors; sizes 1, 2, 4 or 8 KiB."""
    graph = {"t0": Node(rng.choice((1, 2, 4, 8)) * 1024)}
    for i in range(1, n):
        inputs = rng.sample([f"t{j}" for j in range(i)], k=min(i, rng.choice((1, 2))))
        graph[f"t{i}"] = Node(rng.choice((1, 2, 4, 8)) * 1024, tuple(sorted(inputs)))
    return graph


if __name__ == "__main__":
    rng = random.Random(0)
    written = greedy_best = 0
    worst, orders = 1.0, []
    for _ in range(200):
        graph = random_graph(rng)
        sinks = tuple(n for n in graph if not any(n in v.inputs for v in graph.values()))
        every = list(topological_orders(graph))
        orders.append(len(every))
        best = min(peak(graph, o, sinks) for o in every)
        written += peak(graph, tuple(graph), sinks) == best
        greedy = peak(graph, greedy_order(graph, sinks), sinks)
        greedy_best += greedy == best
        worst = max(worst, greedy / best)
    print(f"200 graphs of 8 operations, {min(orders)} to {max(orders)} valid orders each")
    print(f"order as generated is the best: {written} of 200")
    print(f"greedy order is the best      : {greedy_best} of 200; "
          f"worst greedy/best {worst:.2f}")
