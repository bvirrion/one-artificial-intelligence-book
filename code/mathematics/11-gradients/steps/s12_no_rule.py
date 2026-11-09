"""Both partials exist at the origin, and small changes do not add."""


def f(x, y):
    return x * y / (x * x + y * y) if (x, y) != (0.0, 0.0) else 0.0


h = 1e-5
print("slope in x at 0:", (f(h, 0.0) - f(-h, 0.0)) / (2 * h))
print("slope in y at 0:", (f(0.0, h) - f(0.0, -h)) / (2 * h))
for step in (1e-1, 1e-3, 1e-6):
    print(f"step ({step:.0e}, {step:.0e}): change {f(step, step) - f(0.0, 0.0):.3f}, sum of slopes 0.000")
