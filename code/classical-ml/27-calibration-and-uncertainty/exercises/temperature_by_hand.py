"""Exercise 2: one two-class margin of 3, divided by temperatures 1, 2 and 5.35."""
import numpy as np


def main():
    return [round(1 / (1 + np.exp(-3 / T)), 4) for T in (1.0, 2.0, 5.35)]


if __name__ == "__main__":
    print(main())
