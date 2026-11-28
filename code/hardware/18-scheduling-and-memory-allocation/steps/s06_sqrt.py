"""Segments of sqrt(n) blocks for n = 4 to 256: peak against keeping everything, and the
recomputed FLOPs as a share of the step. Bytes in units of one block's output, S."""
import math

from chain import UP, S, every, extra_flops, training_step
from liveness import peak

print(f"{'n':>4s} {'keep all':>9s} {'sqrt(n)':>8s} {'ratio':>6s} {'recomputed':>11s}")
for n in (4, 16, 64, 256):
    full = peak(*training_step(n))
    graph, order = training_step(n, every(math.isqrt(n), n))
    saved = peak(graph, order)
    print(f"{n:4d} {full / S:8.0f}S {saved / S:7.0f}S {full / saved:6.1f} "
          f"{100 * extra_flops(graph) / (n * 6 * UP):10.1f}%")
