"""Exercise 1: three uncertainty scores for two predicted distributions."""
import numpy as np


def scores(p):
    p = np.asarray(p, float)
    top = np.sort(p)[::-1]
    return round(float(1 - top[0]), 3), round(float(top[0] - top[1]), 3), round(float(-(p * np.log(p)).sum()), 3)


if __name__ == "__main__":
    print(scores([0.5, 0.3, 0.2]), scores([0.45, 0.45, 0.1]))
