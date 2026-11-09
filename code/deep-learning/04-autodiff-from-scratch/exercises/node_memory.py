"""What a scalar node costs in memory, by tracemalloc."""
import contextlib
import io
import runpy
import tracemalloc
from pathlib import Path

with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(Path(__file__).resolve().parents[1] / "steps" / "s11_scalar_cost.py"), run_name="exercise")
Value = ns["Value"]
tracemalloc.start()
x = Value(1.0)
before = tracemalloc.get_traced_memory()[0]
nodes = [x]
N = 10_000
for _ in range(N):
    nodes.append(nodes[-1] * x)
after = tracemalloc.get_traced_memory()[0]
tracemalloc.stop()
per = (after - before) / N
print(f"bytes per scalar multiply node: {per:.0f}")
print(f"float64 numbers in one node's data: 8 bytes, so overhead factor {per / 8:.0f}")
print(f"64x64 matmul with 540673 nodes would take about {per * 540673 / 2**20:.0f} MiB; the arrays take"
      f" {3 * 64 * 64 * 8 / 2**20:.2f} MiB")
