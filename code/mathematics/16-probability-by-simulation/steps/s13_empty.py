"""Conditioning on a rare event, with few samples."""
import numpy as np

rng = np.random.default_rng(9)
rolls = rng.integers(1, 7, size=(30, 6))
all_sixes = (rolls == 6).all(axis=1)
first_even = rolls[:, 0] % 2 == 0
print("rows that meet the condition:", all_sixes.sum(), "of", all_sixes.size)
print("P(first even | six sixes):", first_even[all_sixes].mean())
print("P(six sixes) is", round((1 / 6) ** 6, 8), " so a row in about", 6 ** 6)
