"""Common-subexpression elimination before fusion: nodes with the same operator, the same
inputs and the same constant are merged. On s04's graph built with t twice, and on the
random graphs, checked against the interpreter."""
import common  # noqa: F401
import numpy as np
from s09_random_graphs import random_graph
from tinycomp_c import compile_graph, counted, kernels_of
from tinycomp_graph import Graph
from tinycomp_interp import interpret


def cse(graph):
    g, new, seen = Graph(), {}, {}
    for n in graph.nodes:
        key = (n.op, tuple(id(new[i]) for i in n.inputs), n.value,
               n.name if n.op == "input" or n is graph.output else 0)
        if key not in seen:
            seen[key] = g.node(n.op, tuple(new[i] for i in n.inputs), n.shape, n.name, n.value)
        new[n] = seen[key]
    return g                                       # the output, never merged, stays last


twice = Graph()
x = twice.input("x", (1000, 1000))
twice.gelu(twice.exp(x * 2.0)) + twice.exp(x * 2.0)
for name, g in (("built twice", twice), ("after CSE", cse(twice))):
    kernels = kernels_of(g)
    allocated, moved = counted(g, kernels)
    print(f"{name:11s} {len(g.nodes)} nodes, kernels {len(kernels)}, "
          f"moved {moved / 1e6:.0f} MB")
rng = np.random.default_rng(0)
graphs = [random_graph(rng) for _ in range(100)]
merged = [cse(g) for g in graphs]
print(f"100 random graphs: {sum(len(g.nodes) for g in graphs)} nodes, "
      f"{sum(len(g.nodes) for g in merged)} after CSE")
data = np.random.default_rng(1)
bad = 0
for g, m in zip(graphs, merged, strict=True):
    inputs = {n.name: data.standard_normal(n.shape) for n in g.nodes if n.op == "input"}
    bad += not np.allclose(compile_graph(m)(inputs), interpret(g, inputs)[0], rtol=1e-12)
print(f"compiled after CSE against interpreted before: {bad} of 100 disagree")
