import torch


def gated(x, w):
    """A gate in [0, 2]: twice the sigmoid of x @ w, times x."""
    g = 2 * torch.sigmoid(x @ w)  # a new tensor: sigmoid's saved output stays intact
    return g * x
