"""s04's shared value, t = exp(2x), read by two users: stored once (two kernels), or
recomputed inside each user (a graph with t built twice, one kernel). Bytes and work."""
import common  # noqa: F401
from tinycomp_c import counted, kernels_of
from tinycomp_graph import Graph

n = 1000
stored = Graph()
x = stored.input("x", (n, n))
t = stored.exp(x * 2.0)
stored.gelu(t) + t
twice = Graph()
x = twice.input("x", (n, n))
twice.gelu(twice.exp(x * 2.0)) + twice.exp(x * 2.0)
for name, g in (("stored", stored), ("recomputed", twice)):
    kernels = kernels_of(g)
    allocated, moved = counted(g, kernels)
    exps = sum(str(k[3]).count("'exp'") for k in kernels)
    print(f"{name:10s} kernels {len(kernels)}, allocated {allocated / 1e6:.0f} MB, "
          f"moved {moved / 1e6:.0f} MB, exp per element {exps}")
