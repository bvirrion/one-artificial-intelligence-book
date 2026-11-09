"""Exercise: pairwise summation by hand, on the 10 million copies of float32 0.1."""
import numpy as np


def pairwise(x):
    """Add neighbours, halving the array, until one number is left."""
    while len(x) > 1:
        odd = x[-1:] if len(x) % 2 else x[:0]
        half = x[:len(x) // 2 * 2]
        x = np.concatenate((half[::2] + half[1::2], odd))
    return x[0]


if __name__ == "__main__":
    x = np.full(10_000_000, np.float32(0.1))
    print("exact", float(np.sum(x, dtype=np.float64)))
    print("by hand", pairwise(x), "levels", int(np.ceil(np.log2(len(x)))))
    print("np.sum", np.sum(x), "cumsum", np.cumsum(x)[-1])
    print("error by hand", float(pairwise(x)) - float(np.sum(x, dtype=np.float64)))

    k = np.arange(1, 10_000_001, dtype=np.float32)
    terms = 1 / k
    print("1/k: by hand", pairwise(terms), "np.sum", np.sum(terms), "cumsum", np.cumsum(terms)[-1],
          "exact", float(np.sum(terms, dtype=np.float64)))
