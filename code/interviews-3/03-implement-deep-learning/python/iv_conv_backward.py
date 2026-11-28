import numpy as np
from iv_conv_im2col import im2col


def col2im(cols, shape, kh, kw, stride=1, padding=0):
    """The adjoint of im2col: add every column entry back to the input pixel it
    was copied from. Overlapping windows add up."""
    N, C, H, W = shape
    Hp, Wp = H + 2 * padding, W + 2 * padding
    OH, OW = (Hp - kh) // stride + 1, (Wp - kw) // stride + 1
    x = np.zeros((N, C, Hp, Wp))
    cols = cols.reshape(N, C, kh, kw, OH, OW)
    for i in range(kh):  # kh * kw slices, each a strided add over all positions
        for j in range(kw):
            rows = slice(i, i + stride * OH, stride)
            cols_ = slice(j, j + stride * OW, stride)
            x[:, :, rows, cols_] += cols[:, :, i, j]
    return x[:, :, padding : padding + H, padding : padding + W]


def conv2d_backward(x, w, g, stride=1, padding=0):
    """Gradients of conv2d in x, w and b, from the output gradient g (N, Co, OH, OW)."""
    Co, C, kh, kw = w.shape
    cols, _, _ = im2col(x, kh, kw, stride, padding)  # (N, C*kh*kw, OH*OW)
    g2 = g.reshape(len(x), Co, -1)  # (N, Co, OH*OW)
    dw = np.einsum("nop,nkp->ok", g2, cols).reshape(w.shape)
    dcols = np.einsum("ok,nop->nkp", w.reshape(Co, -1), g2)
    return col2im(dcols, x.shape, kh, kw, stride, padding), dw, g2.sum((0, 2))
