import numpy as np


def maxpool2_forward(x):
    """2x2 max pooling with stride 2 on (N, C, H, W), H and W even.
    Also returns which of the four entries won: the first maximum on ties."""
    N, C, H, W = x.shape
    blocks = x.reshape(N, C, H // 2, 2, W // 2, 2).transpose(0, 1, 2, 4, 3, 5)
    blocks = blocks.reshape(N, C, H // 2, W // 2, 4)
    arg = blocks.argmax(-1)  # argmax returns the first of equal maxima
    return np.take_along_axis(blocks, arg[..., None], -1)[..., 0], arg


def maxpool2_backward(g, arg):
    """Each output's gradient goes to the one input that won; the others get 0."""
    N, C, h, w = g.shape
    blocks = np.zeros((N, C, h, w, 4))
    np.put_along_axis(blocks, arg[..., None], g[..., None], -1)
    blocks = blocks.reshape(N, C, h, w, 2, 2).transpose(0, 1, 2, 4, 3, 5)
    return blocks.reshape(N, C, 2 * h, 2 * w)
