"""Weekend problem: the compiler's report. For each of the three graphs: the speedup over
the interpreter at a million elements with its interval, the bytes moved, and, from the
time saved per element at four sizes, the size from which one call repays the compile.
The compiled kernels use the exp form of GELU and -O2. Measured on the laptop."""
import math
import time

import common  # noqa: F401
import numpy as np
from graphs3 import rowsum
from lab.timing import interleave, ratio_interval
from s01_language import gelu_bias
from s02_interpreter import chain8
from tinycomp_c import HEADER_EXP, compile_graph, counted, kernels_of
from tinycomp_interp import interpret

BUILD = {"gelu_bias": gelu_bias, "chain8": chain8, "rowsum": rowsum}
rng = np.random.default_rng(0)
for name, build in BUILD.items():
    saved, sizes = [], (100, 300, 1000, 2000)              # square graphs, n x n elements
    for n in sizes:
        graph = build(n, n)
        inputs = {v.name: rng.standard_normal(v.shape) for v in graph.nodes if v.op == "input"}
        t0 = time.perf_counter()
        compiled = compile_graph(graph, header=HEADER_EXP)
        compile_s = time.perf_counter() - t0
        runs = interleave({"interpreter": lambda g=graph, i=inputs: interpret(g, i),
                           "compiled": lambda c=compiled, i=inputs: c(i)}, rounds=5, repeat=5)
        saved.append(runs["interpreter"].median - runs["compiled"].median)
        if n == 1000:
            speedup = ratio_interval(runs["compiled"], runs["interpreter"])
            moved = (interpret(graph, inputs)[1]["moved"], counted(graph, kernels_of(graph))[1])
            compile_ms = 1e3 * compile_s
    per_element = np.polyfit([n * n for n in sizes], saved, 1)[0]
    print(f"{name}: speedup {speedup[0]:.2f} [{speedup[1]:.2f}, {speedup[2]:.2f}] "
          f"at a million; moved {moved[0] / 1e6:.0f} -> {moved[1] / 1e6:.0f} MB")
    print(f"  saved {1e9 * per_element:.2f} ns per element; compile {compile_ms:.0f} ms")
    print(f"  one call repays it from {compile_ms / 1e3 / per_element / 1e6:.0f} million "
          f"elements; a call of a million, from call {math.ceil(compile_ms / 1e3 / saved[2])}")
