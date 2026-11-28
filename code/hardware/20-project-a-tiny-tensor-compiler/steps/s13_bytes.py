"""The bytes the interpreter and the compiled kernels allocate and move on the three graphs
and on s10's product, counted, not timed: each operation's or kernel's inputs read once,
its output written once."""
import numpy as np
from graphs3 import three
from s10_epilogue import linear
from tinycomp_c import counted, kernels_of
from tinycomp_interp import interpret

g = linear(256, 512, 128)
cases = [(name, graph, inputs) for name, graph, inputs, _ in three()]
cases.append(("linear", g, {n.name: np.ones(n.shape) for n in g.nodes if n.op == "input"}))
print(f"{'MB':10s} {'allocated':>22s} {'moved':>22s}")
head = f"{'interpreter':>12s} {'compiled':>9s}"
print(f"{'graph':10s} {head} {head}"
      "   moved ratio")
for name, graph, inputs in cases:
    _, stats = interpret(graph, inputs)
    allocated, moved = counted(graph, kernels_of(graph))
    print(f"{name:10s} {stats['allocated'] / 1e6:12.2f} {allocated / 1e6:9.2f} "
          f"{stats['moved'] / 1e6:12.2f} {moved / 1e6:9.2f}   {moved / stats['moved']:.3f}")
