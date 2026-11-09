"""Central differences, and a check that names the entry that is wrong."""
import numpy as np


def numeric_grad(f, x, h=1e-5):
    """The gradient of f at x by central differences, always in float64, with a fresh copy for each nudge."""
    x = np.asarray(x, dtype=np.float64)
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        up, down = x.copy(), x.copy()
        up[i] += h
        down[i] -= h
        g[i] = (float(f(up)) - float(f(down))) / (2 * h)
    return g


def check_grad(f, grad, x, tol=1e-6, names=None, h=1e-5):
    """Raise AssertionError naming the worst entry if grad(x) differs from numeric_grad(f, x); else return the gap.

    Use random points: at a special point (a zero weight, say) a wrong entry can agree by accident.
    """
    x = np.asarray(x, dtype=np.float64)
    claimed = np.asarray(grad(x), dtype=np.float64)
    measured = numeric_grad(f, x, h)
    if claimed.shape != measured.shape:
        raise AssertionError(f"the gradient has shape {claimed.shape}; the input has shape {measured.shape}")
    gaps = np.abs(claimed - measured)
    worst = np.unravel_index(gaps.argmax(), gaps.shape)
    if gaps[worst] > tol * max(1.0, abs(measured[worst])):
        name = names[worst[0]] if names is not None else worst
        raise AssertionError(f"gradient entry {name}: claimed {claimed[worst]:.8g}, measured {measured[worst]:.8g}")
    return float(gaps[worst])
