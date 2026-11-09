"""Quantisation of Book 10 ch. 3: numbers as a scale and an integer, and copies of a model with rounded weights.

    q, scale, zero = quantise_tensor(w, 8)                       # w ~ scale * (q - zero)
    w8 = dequantise(q, scale, zero)
    small = quantised_copy(model, 4, axis=0)                     # every matrix rounded to 4 bits, one scale per row
    size_bytes(model, 4, axis=0)                                 # what that copy would take in memory

Symmetric: zero = 0 and q in [-(2^(b-1) - 1), 2^(b-1) - 1], so that 0 is exact and the range is the same both ways.
Asymmetric: q in [0, 2^b - 1] and an integer zero point, so that the levels cover [min, max] exactly.
axis=None gives one scale per tensor; axis=0 one per row, which for a Linear weight is one per output channel.

quantised_copy keeps the copy in float32 with rounded values ("fake quantisation"): it measures what rounding does to
the loss, not what an integer kernel does to the time. Only matrices are rounded (Linear weights and embedding tables);
biases and norms stay float, as in practice. layers selects parameters by substring of their names.
"""
import copy

import torch


def quantise_tensor(x, bits, scheme="symmetric", axis=None):
    """Integers q (int32), scale and zero point with x ~ scale * (q - zero)."""
    if axis is None:
        lo, hi = x.min(), x.max()
    else:
        dims = [d for d in range(x.dim()) if d != axis]
        lo, hi = x.amin(dim=dims, keepdim=True), x.amax(dim=dims, keepdim=True)
    if scheme == "symmetric":
        qmax = 2 ** (bits - 1) - 1
        scale = torch.maximum(lo.abs(), hi.abs()).clamp(min=1e-12) / qmax
        zero = torch.zeros_like(scale)
        q = torch.clamp(torch.round(x / scale), -qmax, qmax)
    elif scheme == "asymmetric":
        qmax = 2**bits - 1
        scale = (hi - lo).clamp(min=1e-12) / qmax
        zero = torch.round(-lo / scale)
        q = torch.clamp(torch.round(x / scale) + zero, 0, qmax)
    else:
        raise ValueError(f"unknown scheme {scheme!r}")
    return q.to(torch.int32), scale, zero


def dequantise(q, scale, zero):
    return scale * (q.float() - zero)


def fake_quantise(x, bits, scheme="symmetric", axis=None):
    """x rounded to the levels of a bits-bit quantisation, kept as floats."""
    return dequantise(*quantise_tensor(x, bits, scheme, axis))


def matrices(model, layers=None):
    """(name, parameter) for the parameters quantisation rounds: matrices, optionally only those named in layers."""
    for name, p in model.named_parameters():
        if p.dim() >= 2 and (layers is None or any(part in name for part in layers)):
            yield name, p


@torch.no_grad()
def quantised_copy(model, bits, *, scheme="symmetric", axis=None, layers=None):
    """A copy of model with its matrices rounded to bits bits (or left alone if bits >= 32)."""
    out = copy.deepcopy(model)
    if bits < 32:
        for _, p in matrices(out, layers):
            p.copy_(fake_quantise(p, bits, scheme, axis))
    return out


def size_bytes(model, bits, axis=None):
    """Bytes to store model with its matrices at bits bits plus one float32 scale per tensor (or per row), the rest
    in float32."""
    total = 0
    for p in model.parameters():
        if p.dim() >= 2 and bits < 32:
            scales = 1 if axis is None else p.shape[axis]
            total += (p.numel() * bits + 7) // 8 + 4 * scales
        else:
            total += 4 * p.numel()
    return total
