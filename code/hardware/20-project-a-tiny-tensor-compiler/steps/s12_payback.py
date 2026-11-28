"""Two speedups that are both wrong, and the statement that is right: g++'s compile
time counted into every call, or left out of a graph run once. On the laptop."""
import math
import time

from graphs3 import three
from lab.timing import interleave
from tinycomp_c import HEADER_EXP, compile_graph
from tinycomp_interp import interpret

for name, graph, inputs, _ in three()[:2]:
    t0 = time.perf_counter()
    compiled = compile_graph(graph, header=HEADER_EXP)
    compile_ms = 1e3 * (time.perf_counter() - t0)
    runs = interleave({"interpreter": lambda g=graph, i=inputs: interpret(g, i),
                       "compiled": lambda c=compiled, i=inputs: c(i)},
                      rounds=7, repeat=5)
    old, new = (1e3 * runs[k].median for k in ("interpreter", "compiled"))
    print(f"{name}: interpreter {old:.2f} ms, compiled {new:.2f} ms, "
          f"compile {compile_ms:.0f} ms")
    print(f"  compile counted in every call: speedup {old / (new + compile_ms):.2f}")
    print(f"  compile left out of one call:  speedup {old / new:.2f}")
    print(f"  right: one call costs {compile_ms + new - old:.0f} ms more; "
          f"compiling pays from call {math.ceil(compile_ms / (old - new))}")
