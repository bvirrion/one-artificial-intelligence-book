"""The absolute value at 0: two formulas, two answers, and no slope to find."""


def forward_diff(f, x, h):
    return (f(x + h) - f(x)) / h


def backward_diff(f, x, h):
    return (f(x) - f(x - h)) / h


def central_diff(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


for h in (1e-1, 1e-3, 1e-6):
    print(f"h = {h:.0e}: forward {forward_diff(abs, 0.0, h):5.2f}, "
          f"backward {backward_diff(abs, 0.0, h):5.2f}, central {central_diff(abs, 0.0, h):5.2f}")
