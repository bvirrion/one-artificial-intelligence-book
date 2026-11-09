"""Exercise 7: the same learner on more data: which piece falls?"""
import common  # noqa: F401
from s10_decompose import NOISE, decompose


def main():
    return [(n, *decompose(3.0, n=n, datasets=2000)) for n in (25, 50, 100, 200, 400)]


if __name__ == "__main__":
    for n, b, v, e in main():
        print(f"n {n:4d}  bias^2 {b:.4f}  variance {v:.4f}  sum {b + v + NOISE:.4f}  measured {e:.4f}")
