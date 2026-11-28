"""First fit on s03's random graphs, in their greedy order: how often the arena is no
larger than the peak of live bytes, and how much larger it gets."""
import random

import common  # noqa: F401
from liveness import greedy_order, peak
from s03_greedy import random_graph
from s10_arena import first_fit

rng = random.Random(0)
for largest in (False, True):
    rng.seed(0)
    equal, worst = 0, 1.0
    for _ in range(200):
        graph = random_graph(rng)
        sinks = tuple(n for n in graph if not any(n in v.inputs for v in graph.values()))
        order = greedy_order(graph, sinks)
        ratio = first_fit(graph, order, sinks, largest)[1] / peak(graph, order, sinks)
        equal += ratio == 1.0
        worst = max(worst, ratio)
    rule = "largest first " if largest else "in birth order"
    print(f"first fit {rule}: arena = peak in {equal} of 200 graphs, worst arena/peak {worst:.2f}")
