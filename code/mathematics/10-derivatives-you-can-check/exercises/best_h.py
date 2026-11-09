"""Weekend problem: find the best h for a central difference."""
import math

EPS = 2.0 ** -52


def central(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


def predicted_h(fx, third):
    return (3 * EPS * abs(fx) / abs(third)) ** (1 / 3)


def predicted_error(h, fx, third):
    return h * h * abs(third) / 6 + EPS * abs(fx) / h


def sweep(f, df, x):
    grid = [10.0 ** (-p / 8) for p in range(8, 105)]
    errors = [abs(central(f, x, h) - df(x)) for h in grid]
    # Average over a small window, because one lucky rounding can look far better than the trend.
    smooth = [sum(errors[max(0, i - 2):i + 3]) / len(errors[max(0, i - 2):i + 3]) for i in range(len(errors))]
    i = min(range(len(grid)), key=smooth.__getitem__)
    return grid[i], smooth[i]


CASES = [
    ("sin at 1", math.sin, math.cos, 1.0, math.sin(1.0), -math.cos(1.0)),
    ("exp at 1", math.exp, math.exp, 1.0, math.e, math.e),
    ("exp at 10", math.exp, math.exp, 10.0, math.exp(10.0), math.exp(10.0)),
    ("x^5-10x^3 at 1", lambda x: x ** 5 - 10 * x ** 3, lambda x: 5 * x ** 4 - 30 * x ** 2, 1.0, 9.0, 0.0),
    ("x^2 at 3", lambda x: x * x, lambda x: 2 * x, 3.0, 9.0, 0.0),
]

if __name__ == "__main__":
    print(f"{'case':>16}{'pred h':>11}{'pred error':>12}{'best h':>11}{'error there':>13}")
    for name, f, df, x, fx, third in CASES:
        h, error = sweep(f, df, x)
        if third != 0 and abs(third) > 1e-12:
            p = predicted_h(fx, third)
            print(f"{name:>16}{p:11.2e}{predicted_error(p, fx, third):12.2e}{h:11.2e}{error:13.2e}")
        else:
            print(f"{name:>16}{'none':>11}{'none':>12}{h:11.2e}{error:13.2e}")
    f, df = CASES[3][1], CASES[3][2]
    print("x^5 - 10 x^3 at 1, third derivative 60 x^2 - 60 =", 60 * 1.0 - 60)
    print("error at the rule-of-thumb h = 6e-6:", f"{abs(central(f, 1.0, 6e-6) - df(1.0)):.2e}")
    fifth_h = (9 * EPS / 4) ** (1 / 5)
    gap = abs(central(f, 1.0, fifth_h) - df(1.0))
    print(f"the next term gives h = (9 eps / 4)^(1/5) = {fifth_h:.2e}, error {gap:.2e}")
    g, dg = CASES[4][1], CASES[4][2]
    small, large = abs(central(g, 3.0, 6e-6) - dg(3.0)), abs(central(g, 3.0, 1.0) - dg(3.0))
    print(f"x^2 at 3: error at h = 6e-6: {small:.2e}  at h = 1: {large:.2e}")
