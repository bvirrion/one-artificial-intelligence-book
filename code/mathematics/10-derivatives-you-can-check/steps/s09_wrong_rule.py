"""The power, sum and product rules, each one checked against a central difference."""
import math


def check(f, df, x, h=1e-5, tol=1e-7):
    numeric = (f(x + h) - f(x - h)) / (2 * h)
    gap = abs(numeric - df(x))
    return gap <= tol * max(1.0, abs(df(x))), gap


cases = {
    "power": (lambda x: x ** 5, lambda x: 5 * x ** 4),
    "sum": (lambda x: x ** 2 + math.sin(x), lambda x: 2 * x + math.cos(x)),
    "product": (lambda x: x ** 2 * math.sin(x), lambda x: 2 * x * math.sin(x) + x ** 2 * math.cos(x)),
    "wrong": (lambda x: x ** 2 * math.sin(x), lambda x: 2 * x * math.cos(x)),
}
for name, (f, df) in cases.items():
    ok, gap = check(f, df, 1.3)
    print(f"{name:8s} passes: {ok}   gap {gap:.1e}")
