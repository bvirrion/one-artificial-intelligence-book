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
    "chain": (lambda x: math.sin(x ** 2), lambda x: math.cos(x ** 2) * 2 * x),
    "exp": (lambda x: math.exp(3 * x), lambda x: 3 * math.exp(3 * x)),
    "log": (lambda x: math.log(x ** 2 + 1), lambda x: 2 * x / (x ** 2 + 1)),
}
for name, (f, df) in cases.items():
    ok, gap = check(f, df, 1.3)
    print(f"{name:8s} passes: {ok}   gap {gap:.1e}")
