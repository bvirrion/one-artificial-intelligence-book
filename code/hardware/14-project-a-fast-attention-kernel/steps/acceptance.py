"""The acceptance test, written before the kernel. An attention function is called as
attn(q, k, v, out) on tensors of shape (heads, T, d) and must fill out. Every tensor is a view
of a larger buffer: the inputs are padded with NaN, so that a read past the end which reaches
the result poisons it, and the output with 7.0, so that a write past the end changes it. The
reference is the formula in float64. A shape passes if its largest difference is under TOL
and the padding of the output is untouched."""
import warnings

import torch

TOL = 1e-5
PAD = 64                                        # rows after each head: a whole tile or more
SHAPES = ([(2, T, 32) for T in range(1, 131)]   # every length up to 130 at BASE's head size
          + [(3, T, d) for d in (16, 64) for T in (1, 17, 64, 100, 128)])


def reference(q, k, v, causal=True):
    s = q.double() @ k.double().transpose(-2, -1) / q.shape[-1] ** 0.5
    if causal:
        s = s.masked_fill(torch.ones(s.shape[-2:], dtype=torch.bool).triu(1), float("-inf"))
    return s.softmax(dim=-1) @ v.double()


def padded(x, fill):
    """A buffer of PAD more rows a head, filled with fill; x copied in; the view of x's part."""
    heads, T, d = x.shape
    buffer = torch.full((heads, T + PAD, d), fill)
    buffer[:, :T] = x
    return buffer, buffer[:, :T]


def check(attn, shape, causal=True, seed=0):
    """(largest difference, padding untouched) for one shape."""
    g = torch.Generator().manual_seed(seed)
    q, k, v = (padded(torch.randn(shape, generator=g), float("nan"))[1] for _ in range(3))
    out_buffer, out = padded(torch.zeros(shape), 7.0)
    with warnings.catch_warnings():               # a NaN read past the end warns in numpy;
        warnings.simplefilter("ignore", RuntimeWarning)       # the checks below report it
        attn(q, k, v, out)
    diff = (out.double() - reference(q, k, v, causal)).abs().max().item()
    return diff, bool((out_buffer[:, shape[1]:] == 7.0).all())


def accept(attn, causal=True, shapes=SHAPES):
    """Check every shape; the failures, the worst difference, and the shapes tried."""
    failed, worst = [], 0.0
    for shape in shapes:
        diff, untouched = check(attn, shape, causal)
        worst = float("nan") if diff != diff or worst != worst else max(worst, diff)
        if not (diff < TOL and untouched):              # NaN compares False: a failure
            failed.append((shape, diff, untouched))
    return failed, worst, len(shapes)


def summary(name, result):
    failed, worst, n = result
    first = f", first {failed[0][0]}" if failed else ""
    return (f"{name}: {n - len(failed)} of {n} shapes pass, largest difference {worst:.1e}"
            f"{first}")
