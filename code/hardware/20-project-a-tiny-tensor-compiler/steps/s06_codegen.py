"""s01's graph compiled: the C++ the compiler writes for it, compiled by g++ and called on a
4 x 8 input; then s02's two graphs at a million elements, against the interpreter."""
import numpy as np
from s01_language import gelu_bias
from s02_interpreter import chain8
from tinycomp_c import compile_graph, kernels_of, source_of
from tinycomp_interp import interpret

print(source_of(kernels_of(gelu_bias(4, 8))).split("}\n", 1)[1], end="")
rng = np.random.default_rng(0)
for name, graph in (("gelu_bias", gelu_bias(4, 8)), ("gelu_bias", gelu_bias(1000, 1000)),
                    ("chain8", chain8(1000, 1000))):
    inputs = {n.name: rng.standard_normal(n.shape) for n in graph.nodes if n.op == "input"}
    compiled = compile_graph(graph)
    ref, _ = interpret(graph, inputs)
    shape = "x".join(map(str, graph.output.shape))
    error = np.abs(compiled(inputs) - ref).max() / np.abs(ref).max()
    print(f"{name} {shape}: relative difference from the interpreter {error:.1e}")
