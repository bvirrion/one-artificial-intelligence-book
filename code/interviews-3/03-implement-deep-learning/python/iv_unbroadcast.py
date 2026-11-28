import numpy as np


def unbroadcast(g, shape):
    """Sum the gradient g of a broadcast result back to the input's `shape`."""
    while g.ndim > len(shape):  # axes that broadcasting added in front
        g = g.sum(axis=0)
    for axis, n in enumerate(shape):
        if n == 1 and g.shape[axis] != 1:  # axes of size 1 that were stretched
            g = g.sum(axis=axis, keepdims=True)
    return g


def add_backward(x, y, g):
    """Gradients of x + y for inputs of any two broadcastable shapes."""
    return unbroadcast(g, np.shape(x)), unbroadcast(g, np.shape(y))
