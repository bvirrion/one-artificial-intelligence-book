import torch


def rotate(x, pos, base=10000.0):
    """Rotary positions, half-split layout; x (T, d), pos (T,)."""
    half = x.shape[-1] // 2
    theta = base ** (-torch.arange(half, dtype=x.dtype) / half)
    ang = pos[:, None].to(x.dtype) * theta
    a, b = x[:, :half], x[:, half:]
    return torch.cat([a * ang.cos() - b * ang.sin(), a * ang.sin() + b * ang.cos()], -1)


def attend(q, k, v, pos):
    q, k = rotate(q, pos), rotate(k, pos)  # positions enter through the scores only
    w = torch.softmax(q @ k.T / q.shape[-1] ** 0.5, dim=-1)
    return w @ v
