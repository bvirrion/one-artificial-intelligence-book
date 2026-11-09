"""Exercise 1: sample sizes for the threshold learner at eps = 0.05, delta = 0.01."""
import numpy as np


def needs(eps=0.05, delta=0.01):
    exact = int(np.ceil(np.log(delta) / np.log(1 - eps)))  # (1 - eps)^m <= delta
    loose = int(np.ceil(np.log(1 / delta) / eps))  # exp(-eps m) <= delta
    return exact, loose


if __name__ == "__main__":
    print(needs())
