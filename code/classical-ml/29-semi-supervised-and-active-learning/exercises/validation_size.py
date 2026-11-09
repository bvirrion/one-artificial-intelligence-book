"""Exercise 2: Hoeffding's margin for a validation accuracy, and rows needed."""
import numpy as np


def margin(n, delta=0.05):
    return float(np.sqrt(np.log(2 / delta) / (2 * n)))


def rows(eps, delta=0.05):
    return int(np.ceil(np.log(2 / delta) / (2 * eps**2)))


if __name__ == "__main__":
    print(round(margin(10), 3), round(margin(200), 3), rows(0.05), rows(0.02))
