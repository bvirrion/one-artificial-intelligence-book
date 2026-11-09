"""Exercise 1: after AdaBoost's update, the stump just chosen has weighted error exactly one half."""
import numpy as np
from s01_stump import predict_stump, stump
from s03_rounds import disc


def main(rounds=5):
    X, y = disc(300, 3)
    w = np.ones(len(y)) / len(y)
    after = []
    for _ in range(rounds):
        rule = stump(X, y, w)
        h = predict_stump(rule, X)
        alpha = 0.5 * np.log((1 - rule[0]) / rule[0])
        w = w * np.exp(-alpha * y * h)
        w = w / w.sum()
        after.append(float(w[h != y].sum()))
    return after


if __name__ == "__main__":
    print(main())
