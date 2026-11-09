"""Predict the bottom of the V, then check it at two scales."""
EPS = 2.0 ** -52


def f(x):
    return x ** 3


def central_diff(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


def best_h_measured(x):
    exact = 3 * x * x
    grid = [x * 10.0 ** (-p / 4) if x else 10.0 ** (-p / 4) for p in range(8, 56)]
    return min(grid, key=lambda h: abs(central_diff(f, x, h) - exact))


print("cube root of eps:", round(EPS ** (1 / 3), 8))
for x in (1.0, 1e6):
    predicted = EPS ** (1 / 3) * x
    best = best_h_measured(x)
    exact = 3 * x * x
    print(f"x = {x:.0e}: predicted best h {predicted:.2e}, measured {best:.2e}")
    for h in (6e-6, 6.0):
        relative = abs(central_diff(f, x, h) - exact) / exact
        print(f"    h = {h:6.0e}: relative error {relative:.2e}")
