"""An event is a boolean array: a question asked of every row."""
import numpy as np

rng = np.random.default_rng(0)
rolls = rng.integers(1, 7, size=(100_000, 2))
total = rolls.sum(axis=1)
seven = total == 7
print("first five sums:", total[:5], " is it 7?", seven[:5])
print("P(sum = 7), simulated:", seven.mean())

outcomes = [(a, b) for a in range(1, 7) for b in range(1, 7)]
wanted = [o for o in outcomes if sum(o) == 7]
print("P(sum = 7), by counting:", len(wanted), "of", len(outcomes), "=", round(len(wanted) / len(outcomes), 5))
