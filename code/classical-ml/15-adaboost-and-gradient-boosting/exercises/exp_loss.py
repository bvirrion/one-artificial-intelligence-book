"""Exercise 8: AdaBoost's exponential loss after T rounds equals the product of the Z_t."""
import numpy as np
from s01_stump import predict_stump, stump
from s03_rounds import disc


def main(rounds=50):
    X, y = disc(500, 4)
    w = np.ones(len(y)) / len(y)
    F = np.zeros(len(y))
    product, rows = 1.0, []
    for t in range(1, rounds + 1):
        rule = stump(X, y, w)
        eps = rule[0]
        alpha = 0.5 * np.log((1 - eps) / eps)
        h = predict_stump(rule, X)
        F += alpha * h
        product *= 2 * np.sqrt(eps * (1 - eps))
        w = w * np.exp(-alpha * y * h)
        w = w / w.sum()
        if t in (1, 10, 50):
            rows.append((t, float(np.mean(np.exp(-y * F))), float(product)))
    return rows


if __name__ == "__main__":
    for row in main():
        print(row)
