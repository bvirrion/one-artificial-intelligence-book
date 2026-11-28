import numpy as np


def grad_check(f, x, grad, h=1e-6):
    """Largest relative error between `grad` and central differences of the
    scalar function f at x. Runs in float64 and leaves x unchanged."""
    x = np.array(x, dtype=np.float64)  # a copy: the caller's array is not touched
    # the floor must exceed the difference's rounding noise, about eps |f| / h
    floor = 1e-6 * max(1.0, abs(f(x)))
    num = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + h
        up = f(x)
        x[i] = old - h
        down = f(x)
        x[i] = old  # restore before the next coordinate
        num[i] = (up - down) / (2 * h)
    # relative to the larger of the two, floored: 0 against 1e-12 is not "100 %"
    scale = np.maximum(np.maximum(np.abs(num), np.abs(grad)), floor)
    return float((np.abs(num - grad) / scale).max())
