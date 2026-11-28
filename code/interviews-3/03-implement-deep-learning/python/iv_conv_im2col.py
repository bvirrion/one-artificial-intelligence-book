import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def im2col(x, kh, kw, stride=1, padding=0):
    """(N, C, H, W) -> (N, C*kh*kw, OH*OW): one column per output position."""
    x = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    win = sliding_window_view(x, (kh, kw), axis=(2, 3))[:, :, ::stride, ::stride]
    N, C, OH, OW = win.shape[:4]
    cols = win.transpose(0, 1, 4, 5, 2, 3).reshape(N, C * kh * kw, OH * OW)
    return cols, OH, OW


def conv2d(x, w, b, stride=1, padding=0):
    """Cross-correlation, as deep-learning frameworks define 'convolution'.
    w: (out, C, kh, kw). One matrix product does all positions."""
    Co, _, kh, kw = w.shape
    cols, OH, OW = im2col(x, kh, kw, stride, padding)
    out = w.reshape(Co, -1) @ cols + b[:, None]  # (N, Co, OH*OW) by broadcasting
    return out.reshape(len(x), Co, OH, OW)
