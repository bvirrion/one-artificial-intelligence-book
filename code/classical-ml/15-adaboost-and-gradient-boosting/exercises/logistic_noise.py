"""Exercise 4: stumps boosted on the logistic loss instead of the exponential, on the noisy disc."""
import numpy as np
from s03_rounds import disc
from sklearn.tree import DecisionTreeRegressor


def main(rounds=1000, rate=0.5):
    Xa, ya = disc(1000, 0)
    Xb, yb = disc(5000, 1)
    flipped = np.random.default_rng(2).random(len(ya)) < 0.1
    ya = np.where(flipped, -ya, ya)
    t = (ya > 0).astype(float)
    F, G = np.zeros(len(ya)), np.zeros(len(yb))
    out = []
    for r in range(1, rounds + 1):
        p = 1 / (1 + np.exp(-F))
        tree = DecisionTreeRegressor(max_depth=1, random_state=0).fit(Xa, t - p)
        F += rate * tree.predict(Xa)
        G += rate * tree.predict(Xb)
        if r in (50, 200, 1000):
            share = np.abs(t - p)[flipped].sum() / np.abs(t - p).sum()  # each row's pull is its residual, at most 1
            out.append((r, float(np.mean(np.sign(G) != yb)), float(share)))
    return out


if __name__ == "__main__":
    for row in main():
        print(row)
