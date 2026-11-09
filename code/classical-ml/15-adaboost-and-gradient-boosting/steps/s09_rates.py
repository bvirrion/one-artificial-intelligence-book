import numpy as np
from s06_residuals import friedman
from sklearn.tree import DecisionTreeRegressor


def test_curve(Xa, ya, Xb, yb, rate, rounds, depth=2, subsample=1.0, seed=0):
    """Test MSE after each round, for squared loss."""
    rng = np.random.default_rng(seed)
    F, G = np.full(len(ya), ya.mean()), np.full(len(yb), ya.mean())
    curve = []
    for _ in range(rounds):
        rows = rng.random(len(ya)) < subsample  # every row when subsample is 1
        tree = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(Xa[rows], (ya - F)[rows])
        F += rate * tree.predict(Xa)
        G += rate * tree.predict(Xb)
        curve.append(np.mean((yb - G) ** 2))
    return np.array(curve)


if __name__ == "__main__":
    Xa, ya = friedman(2000, 0)
    Xb, yb = friedman(2000, 1)
    print(" rate  best test MSE  at round  test MSE at 2000")
    for rate in (1.0, 0.3, 0.1, 0.03):
        curve = test_curve(Xa, ya, Xb, yb, rate, 2000)
        print(f"{rate:5.2f} {curve.min():14.3f} {curve.argmin() + 1:9d} {curve[-1]:17.3f}")
