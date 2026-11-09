"""Exercise 8: a line for the trend and a forest for what is left, beyond the training range."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression


def main():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 500)
    y = 2 * x + np.sin(2 * x) + rng.normal(0, 0.3, 500)  # a trend and a wiggle
    line = LinearRegression().fit(x[:, None], y)
    rest = RandomForestRegressor(n_estimators=200, random_state=0).fit(x[:, None], y - line.predict(x[:, None]))
    forest = RandomForestRegressor(n_estimators=200, random_state=0).fit(x[:, None], y)
    out = []
    for q in (5.0, 15.0, 30.0):
        truth = 2 * q + np.sin(2 * q)
        both = line.predict([[q]])[0] + rest.predict([[q]])[0]
        out.append((q, truth, forest.predict([[q]])[0], line.predict([[q]])[0], both))
    inside = np.linspace(0.5, 9.5, 200)[:, None]
    truth_in = 2 * inside[:, 0] + np.sin(2 * inside[:, 0])
    errors = [float(np.sqrt(np.mean((f - truth_in) ** 2))) for f in
              (forest.predict(inside), line.predict(inside), line.predict(inside) + rest.predict(inside))]
    return out, errors


if __name__ == "__main__":
    out, errors = main()
    for row in out:
        print("x {:4.0f}: truth {:6.2f}, forest {:6.2f}, line {:6.2f}, line + forest {:6.2f}".format(*row))
    print("inside the range, root mean square error: forest {:.3f}, line {:.3f}, both {:.3f}".format(*errors))
