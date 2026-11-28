import numpy as np


def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis, keepdims=True))
    return e / e.sum(axis, keepdims=True)


def softmax_vjp(s, g, axis=-1):
    """Gradient in the input of softmax along `axis`, from its output s and the
    upstream gradient g: J^T g = s * (g - <g, s>), with no n x n Jacobian."""
    return s * (g - (g * s).sum(axis, keepdims=True))
