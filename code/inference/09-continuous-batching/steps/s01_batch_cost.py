import time

from lab.base_model import base_model
from lab.pyengine import PyEngine
from lab.servesim import Continuous, fit_cost

model, _ = base_model()
SIZES = (1, 2, 4, 8, 16, 32, 64)


def step_seconds(engine, batch, repeats=20):
    """The best time of one decode step over batch slots, every row at position 16 of a 16-token prompt."""
    slots = list(range(batch))
    for slot in slots:
        engine.prefill(slot, list(range(100, 116)))
    best = float("inf")
    for _ in range(repeats):
        engine.position[slots] = 16
        start = time.perf_counter()
        engine.decode(slots, [1] * batch)
        best = min(best, time.perf_counter() - start)
    return best


engine = PyEngine(model, max(SIZES), Continuous())
points = [(batch, step_seconds(engine, batch)) for batch in SIZES]
for batch, seconds in points:
    print(f"B = {batch:2}: {1000 * seconds:6.3f} ms per step, {1000 * seconds / batch:6.3f} ms per token")
cost = fit_cost(points)
print(f"fit: t_a = {1000 * cost.t_a:.3f} ms per step, t_b = {1000 * cost.t_b:.4f} ms per row")
