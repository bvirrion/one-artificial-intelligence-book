"""s10's product with its bias and GELU at 256 x 512 @ 512 x 128: the compiled kernel, with
its fused epilogue and its plain triple loop, against NumPy's product (one thread) plus
the epilogue. Measured on the laptop."""
import common  # noqa: F401
from lab.timing import interleave
from s10_epilogue import linear
from tinycomp_c import HEADER_EXP, compile_graph

import numpy as np  # isort: skip
from graphs3 import numpy_gelu  # isort: skip

g = linear(256, 512, 128)
rng = np.random.default_rng(0)
inputs = {n.name: rng.standard_normal(n.shape) for n in g.nodes if n.op == "input"}
a, w, b = inputs["a"], inputs["w"], inputs["b"]
compiled = compile_graph(g, header=HEADER_EXP)
runs = interleave({"compiled, fused": lambda: compiled(inputs),
                   "NumPy product": lambda: a @ w,
                   "NumPy product + epilogue": lambda: numpy_gelu(a @ w + b)},
                  rounds=5, repeat=5)
flops = 2 * 256 * 512 * 128
for name, t in runs.items():
    print(f"{name:25s} {1e3 * t.median:7.2f} ms, {flops / t.median / 1e9:5.2f} GFLOP/s")
