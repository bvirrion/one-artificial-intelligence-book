"""Exercise 9.8: the decode step's cost against context on BASE's shape with a block of 2048, and a service-time model
with per_ctx fitted from it, against the model without."""
import time
from dataclasses import replace

from lab.base_model import BASE
from lab.export import latency_model
from lab.pyengine import PyEngine
from lab.servesim import Continuous, fit_cost

model = latency_model(replace(BASE, block_size=2048))
engine = PyEngine(model, 8, Continuous())
points = []
for batch in (1, 4, 8):
    slots = list(range(batch))
    for context in (64, 512, 1024, 1536, 2000):
        best = float("inf")
        for _ in range(10):
            engine.position[slots] = context
            start = time.perf_counter()
            engine.decode(slots, [1] * batch)
            best = min(best, time.perf_counter() - start)
        points.append((batch, batch * context, best))
        print(f"B = {batch}, context {context:4} each: {1000 * best:6.3f} ms")
flat = fit_cost([(b, s) for b, _, s in points])
full = fit_cost(points)
print(f"without context: t_a {1000 * flat.t_a:.3f} ms, t_b {1000 * flat.t_b:.4f} ms")
print(f"with context:    t_a {1000 * full.t_a:.3f} ms, t_b {1000 * full.t_b:.4f} ms, "
      f"per_ctx {1e6 * full.per_ctx:.4f} us")
for name, cost in (("without", flat), ("with", full)):
    errors = [abs(cost.step(b, c) - s) / s for b, c, s in points]
    print(f"{name:8} context: mean error {sum(errors) / len(errors):.0%}, largest {max(errors):.0%}")
