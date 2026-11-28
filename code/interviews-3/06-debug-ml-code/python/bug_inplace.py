import torch


def gated(x, w):
    """A gate in [0, 2]: twice the sigmoid of x @ w, times x."""
    g = torch.sigmoid(x @ w)
    g *= 2
    return g * x
