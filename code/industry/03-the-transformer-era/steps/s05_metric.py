"""Generated, not measured: eight model sizes answer 1,000 eight-digit sums each, and each
digit is right with a probability that rises smoothly with size. Exact match and p ** k."""
import numpy as np

SIZES = np.arange(1, 9)  # a size index, not a parameter count
N, DIGITS = 1000, 8


def per_digit(size):
    """The chance that one digit is right: a smooth logistic curve in the size index."""
    return 0.10 + 0.88 / (1 + np.exp(-(size - 4.5)))


def answers(seed=0, spread=0.0):
    """right[s, i, d]; with spread > 0 each problem has a difficulty all its digits share."""
    rng = np.random.default_rng(seed)
    hard = spread * rng.standard_normal((1, N, 1))
    logit = np.log(per_digit(SIZES) / (1 - per_digit(SIZES)))[:, None, None]
    p = 1 / (1 + np.exp(hard - logit))
    return rng.random((len(SIZES), N, DIGITS)) < p


def exact(right, k):
    """Share of problems whose first k digits are all right, at each size."""
    return right[:, :, :k].all(axis=2).mean(axis=1)


for spread in (0.0, 1.5):
    right = answers(spread=spread)
    p = right.mean(axis=(1, 2))
    print(f"difficulty spread {spread}: size, digits right, exact k=8, p**8")
    for s, a, em in zip(SIZES, p, exact(right, 8), strict=True):
        print(f"  {s}  {a:6.1%}  {em:6.1%}  {a ** 8:6.1%}")
