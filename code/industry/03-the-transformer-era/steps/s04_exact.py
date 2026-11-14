"""Generated, not measured: eight model sizes answer 1,000 eight-digit sums each, and each
digit is right with a probability that rises smoothly with size. Exact match over k digits."""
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


def exact(right, k):
    """Share of problems whose first k digits are all right, at each size."""
    return right[:, :, :k].all(axis=2).mean(axis=1)


right = answers()
print("size       " + " ".join(f"{s:6d}" for s in SIZES))
print("per digit  " + " ".join(f"{a:6.1%}" for a in right.mean(axis=(1, 2))))
for k in (1, 3, 8):
    em = exact(right, k)
    first = SIZES[np.argmax(em > 0.5)]
    row = " ".join(f"{a:6.1%}" for a in em)
    print(f"exact k={k}  {row}   above 50% from size {first}")
