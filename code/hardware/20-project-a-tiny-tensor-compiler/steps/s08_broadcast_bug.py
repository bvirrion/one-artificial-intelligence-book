"""An indexing rule that reads every operand at the output's flat position, wrapped to
the operand's size: right for equal shapes and for a bias along the last axis, which
is all s06 checked; wrong for a column, (4, 1), broadcast across the rows."""
import numpy as np
from tinycomp_c import compile_graph
from tinycomp_graph import Graph
from tinycomp_interp import interpret


def wrapped(shape, ctx, idx):
    """The bug: the output's flat offset, modulo the operand's number of elements."""
    flat, stride = [], 1
    for size, var in reversed(list(zip(ctx, idx, strict=True))):
        flat.insert(0, var if stride == 1 else f"{var}*{stride}")
        stride *= size
    return f"({' + '.join(flat) or '0'}) % {int(np.prod(shape))}"


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    cases = (("equal shapes", (4, 8)), ("bias (8,)", (8,)), ("column (4, 1)", (4, 1)))
    for label, shape in cases:
        g = Graph()
        g.gelu(g.input("x", (4, 8)) + g.input("y", shape))
        inputs = {"x": rng.standard_normal((4, 8)), "y": rng.standard_normal(shape)}
        ref, _ = interpret(g, inputs)
        out = compile_graph(g, indexer=wrapped)(inputs)
        print(f"{label:14s} largest difference {np.abs(out - ref).max():.1e}")
