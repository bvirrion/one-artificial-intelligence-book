"""s01's graph and a chain of eight operations run by the naive interpreter at a million
elements: the result checked against one NumPy expression, and the bytes counted."""
import numpy as np
from s01_language import gelu_bias
from tinycomp_graph import Graph
from tinycomp_interp import gelu, interpret


def chain8(rows, cols):
    """Eight elementwise operations: scale, shift, exp, scale, add, GELU, exp, mul."""
    g = Graph()
    x, y = g.input("x", (rows, cols)), g.input("y", (rows, cols))
    t = g.gelu(g.exp(x * 0.5 + 1.0) * 0.25 + y)
    g.exp(t) * y
    return g


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal((1000, 1000)), rng.standard_normal((1000, 1000))
    b = np.ones(1000)
    for name, graph, inputs, ref in (
            ("gelu_bias", gelu_bias(1000, 1000), {"x": x, "b": b}, gelu(x + b)),
            ("chain8", chain8(1000, 1000), {"x": x, "y": y},
             np.exp(gelu(np.exp(0.5 * x + 1) * 0.25 + y)) * y)):
        out, stats = interpret(graph, inputs)
        ops = sum(n.op not in ("input", "const") for n in graph.nodes)
        print(f"{name}: {ops} operations, largest difference {np.abs(out - ref).max():.1e}; "
              f"allocated {stats['allocated'] / 1e6:.0f} MB, "
              f"moved {stats['moved'] / 1e6:.0f} MB")
