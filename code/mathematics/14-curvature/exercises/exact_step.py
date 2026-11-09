"""On a quadratic, the best step along u is -g.u / u.T H u. Against the best fixed factor."""
import numpy as np

H0 = np.diag([1.0, 100.0])


def count(step_rule, start=(1.0, 1.0), target=1e-3, limit=5000):
    x = np.array(start)
    for step in range(limit):
        if np.abs(x).max() < target:
            return step
        g = H0 @ x
        x = x - step_rule(g) * g
    return limit


def best_along(g):
    return (g @ g) / (g @ H0 @ g)


if __name__ == "__main__":
    for start in ((1.0, 1.0), (1.0, 0.01)):
        print("start", start, " best fixed factor 2/(1 + 100):", count(lambda g: 2 / 101, start),
              " exact step each time:", count(best_along, start))
    x = np.array([1.0, 1.0])
    g = H0 @ x
    t = best_along(g)
    print("first exact step:", round(t, 6), " the next gradient dotted with this one:", (H0 @ (x - t * g)) @ g)
