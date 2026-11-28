"""A graph of one add, x + y, at 10 to a million elements: NumPy's add against the compiled
kernel, interleaved, and g++'s compile time. Measured on the laptop."""
import time

import numpy as np
from lab.timing import interleave
from tinycomp_c import compile_graph
from tinycomp_graph import Graph

print(f"{'elements':>10s} {'NumPy us':>9s} {'compiled us':>12s} {'compiled / NumPy':>17s}")
for n in (10, 1000, 10**6):
    g = Graph()
    g.input("x", (n,)) + g.input("y", (n,))
    t0 = time.perf_counter()
    compiled = compile_graph(g)
    compile_s = time.perf_counter() - t0
    inputs = {"x": np.ones(n), "y": np.ones(n)}
    x, y = inputs["x"], inputs["y"]
    k = max(1, 10**5 // n)                         # calls per timed loop

    def loop(fn, k=k):
        def run():
            for _ in range(k):
                fn()
        return run

    runs = interleave({"numpy": loop(lambda x=x, y=y: x + y),
                       "compiled": loop(lambda c=compiled, i=inputs: c(i))}, rounds=7)
    us = {name: 1e6 * t.median / k for name, t in runs.items()}
    print(f"{n:10,d} {us['numpy']:9.2f} {us['compiled']:12.2f} "
          f"{us['compiled'] / us['numpy']:17.2f}")
adds = compile_s / (us["numpy"] / 1e6)
print(f"compile time, last graph: {1e3 * compile_s:.0f} ms, the time of {adds:,.0f} "
      "NumPy adds of a million")
