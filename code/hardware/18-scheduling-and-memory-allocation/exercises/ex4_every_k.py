"""s04's 16 blocks with segments of every length from 1 to 16: peak and recomputed share."""
import common  # noqa: F401
from chain import UP, S, every, extra_flops, training_step
from liveness import peak

N = 16
rows = []
for k in range(1, N + 1):
    graph, order = training_step(N, every(k, N))
    rows.append((k, peak(graph, order) / S, 100 * extra_flops(graph) / (N * 6 * UP)))
    print(f"k {k:2d}: {len(every(k, N)):2d} segments, peak {rows[-1][1]:4.0f}S, "
          f"recomputed {rows[-1][2]:4.1f} %")
best = min(rows, key=lambda r: r[1])
print(f"lowest peak: k = {best[0]}, {best[1]:.0f}S")
