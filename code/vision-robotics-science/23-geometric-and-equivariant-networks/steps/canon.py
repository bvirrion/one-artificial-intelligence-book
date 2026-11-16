"""Canonicalisation by principal axes, ch. 23.

    frame(pos) -> (B, 3, 3): columns the principal axes, largest spread first, each pointed
        where the third moment along it is positive, the third the cross product of the first
        two (a rotation, never a mirror)
    canonical(pos) -> pos in that frame; skews(pos) -> (B, 3) the third moments
"""
import torch


def _axes(pos):
    x = pos - pos.mean(1, keepdim=True)
    _, vectors = torch.linalg.eigh(x.transpose(1, 2) @ x)
    return x, vectors.flip(-1)                                      # largest spread first


def skews(pos):
    x, axes = _axes(pos)
    along = x @ axes
    return (along ** 3).mean(1) / (along ** 2).mean(1).clamp(min=1e-9) ** 1.5


def frame(pos):
    _, axes = _axes(pos)
    sign = torch.sign(skews(pos))[:, None, :2]
    first = axes[..., :2] * sign
    third = torch.linalg.cross(first[..., 0], first[..., 1])
    return torch.cat([first, third[..., None]], -1)


def canonical(pos):
    x = pos - pos.mean(1, keepdim=True)
    return x @ frame(pos)
