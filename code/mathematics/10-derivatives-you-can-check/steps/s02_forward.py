"""The slope of x squared at 3, by a line through two nearby points."""


def f(x):
    return x * x


x = 3.0
for h in (1.0, 0.1, 0.01, 0.001):
    print(f"h = {h:6.3f}   secant slope = {(f(x + h) - f(x)) / h:.6f}")


def forward_diff(f, x, h):
    return (f(x + h) - f(x)) / h


print("forward_diff at 3, h = 1e-5:", forward_diff(f, 3.0, 1e-5))
print("exact, 2x:", 2 * 3.0)
