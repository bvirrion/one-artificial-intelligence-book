import torch
from s01_views import augment, textures
from torch import nn
from torch.nn import functional as F


def encoder(channels=3, seed=0):
    """Four 3x3 convolutions, 16 to 128 channels, averaged over the image: 128 numbers."""
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Conv2d(channels, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
    )


def head(seed=0):
    """The projection head: 128 to 128 to 64."""
    torch.manual_seed(seed + 1)
    return nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 64))


def similarities(z):
    """Cosine similarity of every row of z with every other."""
    z = F.normalize(z, dim=1)
    return z @ z.T


if __name__ == "__main__":
    x, _ = textures(4, seed=0)
    g = torch.Generator().manual_seed(0)
    views = torch.cat([augment(x, g), augment(x, g)])  # rows 0-3, then 4-7: images 0-3
    f, h = encoder(), head()
    with torch.no_grad():
        s = similarities(h(f(views)))
    print("      " + "".join(f"{j:7d}" for j in range(8)))
    for i in range(8):
        print(f"{i:5d} " + "".join(f"{v:7.3f}" for v in s[i].tolist()))
