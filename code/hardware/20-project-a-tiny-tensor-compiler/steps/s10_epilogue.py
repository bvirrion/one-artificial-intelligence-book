"""A product with its bias and GELU: the fusion pass puts the product inside the store loop
of the GELU, so the bias and the GELU run on each sum as it is finished, before it is
stored. The C++ of that kernel, its result against NumPy, and the bytes stored."""
import numpy as np
from tinycomp_c import compile_graph, kernels_of, source_of
from tinycomp_graph import Graph
from tinycomp_interp import gelu, interpret


def linear(rows, k, cols):
    g = Graph()
    a, w, b = g.input("a", (rows, k)), g.input("w", (k, cols)), g.input("b", (cols,))
    g.gelu(g.matmul(a, w) + b)
    return g


if __name__ == "__main__":
    print(source_of(kernels_of(linear(4, 16, 8))).split("}\n", 1)[1], end="")
    rng = np.random.default_rng(0)
    g = linear(256, 512, 128)
    inputs = {n.name: rng.standard_normal(n.shape) for n in g.nodes if n.op == "input"}
    compiled = compile_graph(g)
    ref = gelu(inputs["a"] @ inputs["w"] + inputs["b"])
    out, (_, stats) = compiled(inputs), interpret(g, inputs)
    error = np.abs(out - ref).max() / np.abs(ref).max()
    print(f"256 x 512 @ 512 x 128: largest difference {error:.1e} of the largest value")
    print(f"stored: compiled {compiled.allocated / 1e3:.0f} kB in "
          f"{len(compiled.kernels)} kernel; "
          f"interpreter {stats['allocated'] / 1e3:.0f} kB in 3 arrays")
