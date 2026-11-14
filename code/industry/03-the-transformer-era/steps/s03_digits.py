"""Generated, not measured: eight model sizes answer 1,000 eight-digit sums each, and each
digit is right with a probability that rises smoothly with size. Seeded; no model trains."""
import numpy as np

SIZES = np.arange(1, 9)  # a size index, not a parameter count
N, DIGITS = 1000, 8


def per_digit(size):
    """The chance that one digit is right: a smooth logistic curve in the size index."""
    return 0.10 + 0.88 / (1 + np.exp(-(size - 4.5)))


def answers(seed=0):
    """right[s, i, d]: is digit d of problem i right at size s? Digits independent."""
    rng = np.random.default_rng(seed)
    p = per_digit(SIZES)[:, None, None]
    return rng.random((len(SIZES), N, DIGITS)) < p


right = answers()
for s, r in zip(SIZES, right, strict=True):
    print(f"size {s}: digits right {r.mean():6.1%}   (chance per digit {per_digit(s):.3f})")
