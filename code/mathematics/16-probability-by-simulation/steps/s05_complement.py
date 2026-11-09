"""The complement, and the union."""
import numpy as np

rng = np.random.default_rng(3)
rolls = rng.integers(1, 7, size=(1_000_000, 4))
any_six = (rolls == 6).any(axis=1)
print("at least one six in four rolls, simulated:", any_six.mean())
print("1 - (5/6)^4:", round(1 - (5 / 6) ** 4, 6))

first, second = rolls[:, 0], rolls[:, 1]
A = first == 6
B = second == 6
print("P(A or B), simulated:", (A | B).mean())
print("P(A) + P(B) - P(A and B):", A.mean() + B.mean() - (A & B).mean())
print("P(A) + P(B), which counts the overlap twice:", A.mean() + B.mean())
print("11/36 =", round(11 / 36, 6))
