import numpy as np


def layer_norm(x, gamma, beta, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    inv = 1.0 / np.sqrt(x.var(-1, keepdims=True) + eps)
    xhat = (x - mu) * inv
    return xhat * gamma + beta, (xhat, inv)


def layer_norm_backward(g, gamma, cache):
    """Gradients in x, gamma and beta; the sums over gamma and beta run over
    every axis but the last."""
    xhat, inv = cache
    gx = g * gamma  # gradient in xhat
    # xhat has zero mean and unit mean square whatever x is: remove those two directions
    proj = gx.mean(-1, keepdims=True) + xhat * (gx * xhat).mean(-1, keepdims=True)
    dx = inv * (gx - proj)
    axes = tuple(range(g.ndim - 1))
    return dx, (g * xhat).sum(axes), g.sum(axes)
