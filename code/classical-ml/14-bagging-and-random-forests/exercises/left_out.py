"""Exercise 1: the chance that a row is left out of a bootstrap sample, exactly and in the limit."""
import numpy as np


def main():
    rows = [(n, (1 - 1 / n) ** n, 1 - (1 - 1 / n) ** n) for n in (2, 10, 100, 10000)]
    return rows, float(np.exp(-1))


if __name__ == "__main__":
    rows, limit = main()
    for n, out, unique in rows:
        print(f"n {n:6d}: left out {out:.4f}, unique share {unique:.4f}")
    print(f"1/e {limit:.4f}")
