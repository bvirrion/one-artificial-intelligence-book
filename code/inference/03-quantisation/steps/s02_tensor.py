import torch
from lab.base_model import base_model

model, tok = base_model()
w = model.blocks[0].attention.query.weight.detach()


def quantise(x, bits):
    """Symmetric, one scale for the whole tensor: the integers and the scale."""
    qmax = 2 ** (bits - 1) - 1
    scale = x.abs().max() / qmax
    return torch.round(x / scale).clamp(-qmax, qmax), scale


print(f"{tuple(w.shape)} weights, largest |w| {w.abs().max():.4f}, typical |w| {w.abs().median():.4f}")
for bits in (8, 6, 4, 3, 2):
    q, scale = quantise(w, bits)
    error = (scale * q - w).norm() / w.norm()
    print(f"{bits} bits: {len(q.unique()):3d} levels used, relative error {error:.4f}")
