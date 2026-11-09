"""Exercise 3: the Brier score of always stating the base rate, against a coin and against a perfect forecaster."""
import numpy as np


def main():
    rate = 0.387  # the share of good wines in the test rows of s08
    y = np.r_[np.ones(387), np.zeros(613)]
    return (round(np.mean((rate - y) ** 2), 4), round(rate * (1 - rate), 4), round(np.mean((0.5 - y) ** 2), 4))


if __name__ == "__main__":
    print(main())
