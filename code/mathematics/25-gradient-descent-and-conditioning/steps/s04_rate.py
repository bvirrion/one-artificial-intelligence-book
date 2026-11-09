"""Steps until f falls below 1e-8 of its start, for two condition numbers, two rates and two starts."""
import numpy as np
from s01_update import bowl, descend


def steps_needed(k, rate, start, budget=20_000):
    f, grad = bowl(k)
    loss = f(descend(grad, start, rate, budget))
    return int(np.argmax(loss < 1e-8 * loss[0]))


for k in (10, 100):
    for name, rate in (("2/(k+1)", 2 / (k + 1)), ("1/k", 1 / k)):
        counts = [steps_needed(k, rate, start) for start in ([1.0, 1.0], [0.01, 1.0])]
        print(f"k = {k:>3}, rate {name:>7}: start (1, 1) {counts[0]:>5} steps   start (0.01, 1) {counts[1]:>5}")
