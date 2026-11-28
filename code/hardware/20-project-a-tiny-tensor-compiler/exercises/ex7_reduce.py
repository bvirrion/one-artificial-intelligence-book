"""Test-case reduction: s09's first failing graph under the wrapped indexing, shrunk by
removing one node at a time (its users read its first input instead) while the bug
still shows. The smallest graph left points at the cause."""
import common  # noqa: F401
import numpy as np
from s08_broadcast_bug import wrapped
from s09_random_graphs import live, random_graph
from tinycomp_c import compile_graph
from tinycomp_graph import Graph, ShapeError, broadcast
from tinycomp_interp import interpret


def fails(graph):
    rng = np.random.default_rng(2)
    inputs = {n.name: rng.standard_normal(n.shape) for n in graph.nodes if n.op == "input"}
    out = compile_graph(graph, indexer=wrapped)(inputs)
    return not np.allclose(out, interpret(graph, inputs)[0], rtol=1e-12, atol=1e-12)


def without(graph, victim):
    """A copy where victim is replaced by its first input; None if a shape then breaks."""
    g, new = Graph(), {}
    for n in graph.nodes:
        if n is victim:
            new[n] = new[n.inputs[0]]
            continue
        inputs = tuple(new[i] for i in n.inputs)
        try:
            shape = broadcast(*(i.shape for i in inputs)) if n.op in ("add", "mul") else n.shape
            if n.op in ("exp", "gelu"):
                shape = inputs[0].shape
        except ShapeError:
            return None
        if n.op in ("sum", "matmul") and tuple(i.shape for i in inputs) != tuple(
                i.shape for i in n.inputs):
            return None
        new[n] = g.node(n.op, inputs, shape, n.name, n.value)
    keep = live(g)
    g.nodes = [n for n in g.nodes if n in keep]
    return g


rng = np.random.default_rng(0)
graph = next(g for g in (random_graph(rng) for _ in range(500)) if fails(g))
print(f"failing graph: {sum(n.op not in ('input', 'const') for n in graph.nodes)} operations")
shrunk = True
while shrunk:
    shrunk = False
    for victim in [n for n in graph.nodes if n.inputs and n is not graph.output]:
        smaller = without(graph, victim)
        if smaller is not None and fails(smaller):
            graph, shrunk = smaller, True
            break
print(f"reduced: {sum(n.op not in ('input', 'const') for n in graph.nodes)} operations")
print(graph)
