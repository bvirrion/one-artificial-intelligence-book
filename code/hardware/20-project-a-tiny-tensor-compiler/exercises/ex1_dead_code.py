"""Dead-code elimination before fusion: the random graphs of s09 compute nodes the output
never reads. A pass that keeps only the output's ancestors, then the kernels and bytes."""
import common  # noqa: F401
import numpy as np
from s09_random_graphs import live, random_graph
from tinycomp_c import counted, kernels_of
from tinycomp_graph import Graph


def eliminate(graph):
    """A copy of the graph without the nodes the output does not depend on."""
    keep, g = live(graph), Graph()
    g.nodes = [n for n in graph.nodes if n in keep]
    for n in g.nodes:
        n.graph = g
    return g


rng = np.random.default_rng(0)
graphs = [random_graph(rng) for _ in range(500)]
before = [kernels_of(g) for g in graphs]
after = [kernels_of(eliminate(g)) for g in graphs]
dead = sum(len(g.nodes) - len(live(g)) for g in graphs)
print(f"500 graphs: {dead} of {sum(len(g.nodes) for g in graphs)} nodes are dead")
print(f"kernels: {sum(map(len, before))} before, {sum(map(len, after))} after")
moved = [counted(g, k)[1] for g, k in zip(graphs, before, strict=True)]
moved_after = [counted(g, k)[1] for g, k in zip(graphs, after, strict=True)]
print(f"bytes moved: {sum(moved):,} before, {sum(moved_after):,} after")
