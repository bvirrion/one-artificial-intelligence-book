import torch.nn.functional as F


def bucket(n, step=16):
    """The padded length for a sequence of n tokens: the next multiple of step."""
    return -(-n // step) * step


def masked_mean(x, mask):
    """x: (B, T, d), mask: (B, T) bool. Mean over the real tokens."""
    m = mask.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(1) / m.sum(1).clamp(min=1)


def padded(compiled, x, mask, step=16):
    """Call a compiled masked function on x padded to a bucket length: a
    static-shape compile then sees one shape per bucket, not one per length."""
    pad = bucket(x.shape[1], step) - x.shape[1]
    return compiled(F.pad(x, (0, 0, 0, pad)), F.pad(mask, (0, pad)))
