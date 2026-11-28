"""The three graphs at a million elements: the interpreter, the NumPy expression, the
compiled kernels with s06's GELU and with a GELU written through exp, interleaved; then
g++'s compile time apart. Measured on the laptop."""
import time

from graphs3 import three
from lab.timing import interleave, ratio_interval
from tinycomp_c import HEADER_EXP, compile_graph
from tinycomp_interp import interpret

print(f"{'ms':10s} {'interpreter':>11s} {'NumPy':>6s} {'tanh':>6s} {'exp':>6s} {'compile':>8s}"
      "   exp speedup")
for name, graph, inputs, expression in three():
    t0 = time.perf_counter()
    compiled = compile_graph(graph)
    compile_ms = 1e3 * (time.perf_counter() - t0)
    fast = compile_graph(graph, header=HEADER_EXP)
    runs = interleave({"interpreter": lambda g=graph, i=inputs: interpret(g, i),
                       "numpy": expression, "tanh": lambda c=compiled, i=inputs: c(i),
                       "exp": lambda c=fast, i=inputs: c(i)}, rounds=7, repeat=5, warmup=2)
    ms = {k: 1e3 * t.median for k, t in runs.items()}
    speedup, low, high = ratio_interval(runs["exp"], runs["interpreter"])
    print(f"{name:10s} {ms['interpreter']:11.2f} {ms['numpy']:6.2f} {ms['tanh']:6.2f} "
          f"{ms['exp']:6.2f} {compile_ms:8.0f}   {speedup:.2f} [{low:.2f}, {high:.2f}]")
