"""g++'s flags on the three graphs, with the exp form of GELU: -O2 (the default), -O3, and
-O3 -ffast-math, which lets g++ reorder sums and call a vector exp. Time per call and the
largest difference from the interpreter. Measured on the laptop."""
import common  # noqa: F401
import numpy as np
from graphs3 import three
from lab.timing import interleave
from tinycomp_c import HEADER_EXP, compile_graph
from tinycomp_interp import interpret

FLAGS = {"-O2": ("-O2",), "-O3": ("-O3",), "-O3 -ffast-math": ("-O3", "-ffast-math")}
for name, graph, inputs, _ in three():
    ref = interpret(graph, inputs)[0]
    compiled = {k: compile_graph(graph, header=HEADER_EXP, flags=f) for k, f in FLAGS.items()}
    runs = interleave({k: lambda c=c, i=inputs: c(i) for k, c in compiled.items()},
                      rounds=5, repeat=5)
    cells = []
    for k, c in compiled.items():
        error = np.abs(c(inputs) - ref).max() / np.abs(ref).max()
        cells.append(f"{k} {1e3 * runs[k].median:5.2f} ms ({error:.0e})")
    print(f"{name:9s} " + ", ".join(cells))
