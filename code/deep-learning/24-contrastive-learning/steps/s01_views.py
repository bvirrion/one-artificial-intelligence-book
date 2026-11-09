import math

import torch
from torch.nn import functional as F

FREQUENCIES = (1.5, 2.5, 4.0, 6.5)  # cycles across the image


def textures(n, seed, size=32, noise=0.1):
    """Stripes (even class) or checks (odd class) at one of four frequencies; random angle,
    phase and colours."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(2 * len(FREQUENCIES), (n,), generator=g)
    f = torch.tensor(FREQUENCIES)[y // 2][:, None, None]
    angle = math.pi * torch.rand(n, generator=g)[:, None, None]
    phase = 2 * math.pi * torch.rand(n, 2, 1, 1, generator=g)
    r = torch.arange(size) / size
    along = torch.cos(angle) * r[:, None] + torch.sin(angle) * r[None, :]
    across = -torch.sin(angle) * r[:, None] + torch.cos(angle) * r[None, :]
    wave = torch.sin(2 * math.pi * f * along + phase[:, 0])
    checks = wave * torch.sin(2 * math.pi * f * across + phase[:, 1])
    ink = (torch.where((y % 2 == 1)[:, None, None], checks, wave) > 0).float()[:, None]
    paper, colour = torch.rand(n, 3, 1, 1, generator=g), torch.rand(n, 3, 1, 1, generator=g)
    x = paper + (colour - paper) * ink + noise * torch.randn(n, 3, size, size, generator=g)
    return x.clamp(0, 1), y


def shift(x, g, pad=4):
    """Move each image by up to pad pixels, filling the edge by reflection."""
    n, _, h, w = x.shape
    big = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    dr, dc = torch.randint(2 * pad + 1, (2, n), generator=g)
    return torch.stack([big[i, :, dr[i]:dr[i] + h, dc[i]:dc[i] + w] for i in range(n)])


def flip(x, g):
    return torch.where(torch.rand(x.shape[0], 1, 1, 1, generator=g) < 0.5, x.flip(3), x)


def rotate(x, g):
    """A random number of quarter turns per image."""
    turns = torch.randint(4, (x.shape[0],), generator=g).tolist()
    pairs = zip(x, turns, strict=True)
    return torch.stack([torch.rot90(image, k, (1, 2)) for image, k in pairs])


def recolour(x, g):
    """Grey one time in five; then each channel's contrast scaled by 0.3 to 1 and its sign
    flipped half the time, the same for all three channels of a grey image."""
    n = x.shape[0]
    grey = torch.rand(n, 1, 1, 1, generator=g) < 0.2
    x = torch.where(grey, x.mean(1, keepdim=True).expand_as(x), x)
    sign = torch.where(torch.rand(n, 3, 1, 1, generator=g) < 0.5, -1.0, 1.0)
    scale = 0.3 + 0.7 * torch.rand(n, 3, 1, 1, generator=g)
    sign, scale = torch.where(grey, sign[:, :1], sign), torch.where(grey, scale[:, :1], scale)
    return 0.5 + sign * scale * (x - 0.5)


def augment(x, g):
    return recolour(rotate(flip(shift(x, g), g), g), g)


def cosines(a, b):
    """Cosine similarity of each row of a with the same row of b, centred on mid-grey."""
    return F.cosine_similarity((a - 0.5).flatten(1), (b - 0.5).flatten(1), dim=1)


if __name__ == "__main__":
    x, y = textures(1_000, seed=0)
    g = torch.Generator().manual_seed(0)
    one, two = augment(x, g), augment(x, g)
    same, other = cosines(one, two), cosines(one, two.roll(1, dims=0))
    print(f"two views of one image:      mean cosine {same.mean():6.3f}")
    print(f"views of two images:         mean cosine {other.mean():6.3f}")
    print(f"own view the closer: {(same > other).float().mean():.1%} of 1,000 images")
