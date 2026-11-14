"""Exercise 1: the spread of the tools' latencies at 0.2, 0.4 and 0.8: how often the critical
path is another chain, and the p95 of the tools in sequence and in parallel."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from desk import critical_path, draw, parallel  # noqa: E402


def q(xs, p):
    return sorted(xs)[int(p * len(xs))]


for spread in (0.2, 0.4, 0.8):
    rng = random.Random(1)
    lats = [draw(rng, spread) for _ in range(10_000)]
    other = sum(critical_path(lat) != ["account", "orders", "shipment"] for lat in lats)
    seq = [sum(lat.values()) for lat in lats]
    par = [max(e for _, e in parallel(lat).values()) for lat in lats]
    print(f"spread {spread}: another critical path in {other / len(lats):.3f} of turns;"
          f" p95 in sequence {q(seq, .95):.2f} s, in parallel {q(par, .95):.2f} s")
