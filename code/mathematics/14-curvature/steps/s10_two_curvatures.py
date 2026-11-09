"""Two curvatures in one bowl: the largest limits the step, and the smallest pays for it."""
import numpy as np

c = np.array([1.0, 100.0])


def steps_to_reach(factor, target=1e-3, limit=5000):
    x = np.array([1.0, 1.0])
    for step in range(limit):
        if np.abs(x).max() < target:
            return step, x
        x = x - factor * c * x
        if np.abs(x).max() > 1e6:
            return None, x
    return limit, x


for factor in (0.005, 0.015, 0.019, 0.0199, 0.021):
    step, x = steps_to_reach(factor)
    multipliers = 1 - factor * c
    print(f"factor {factor}: multipliers {multipliers.round(3)}  steps: {'diverges' if step is None else step}")
print("the limit 2/100 is", 2 / c.max(), " and at that step the small direction shrinks by", 1 - 2 / c.max(), "a step")
