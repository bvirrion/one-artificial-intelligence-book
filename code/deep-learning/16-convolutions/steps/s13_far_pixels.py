import torch
from torch import nn
from torch.nn import functional as F


def two_dots(n, seed, side=16, apart=10):
    """Generated images: two dots `apart` columns apart on a random row, each +1 or -1.

    The label is 1 when the two signs differ: no single dot says anything about it."""
    g = torch.Generator().manual_seed(seed)
    left, right = torch.randint(0, 2, (2, n), generator=g).float() * 2 - 1
    row = torch.randint(0, side, (n,), generator=g)
    col = torch.randint(0, side - apart, (n,), generator=g)
    images, i = torch.zeros(n, 1, side, side), torch.arange(n)
    images[i, 0, row, col], images[i, 0, row, col + apart] = left, right
    return images, (left != right).long()


def net(dilations):
    """Four 3x3 convolutions of 16 channels, these dilations, a global mean, two outputs."""
    layers, channels = [], 1
    for d in dilations:
        layers += [nn.Conv2d(channels, 16, kernel_size=3, padding=d, dilation=d), nn.ReLU()]
        channels = 16
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 2))


x, y = two_dots(4000, seed=0)
test_x, test_y = two_dots(2000, seed=1)
for dilations in ((1, 1, 1, 1), (1, 2, 4, 8)):
    torch.manual_seed(0)
    model = net(dilations)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(5):
        for batch in torch.randperm(len(y)).split(64):
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        acc = (model(test_x).argmax(1) == test_y).float().mean().item()
    field = 1 + 2 * sum(dilations)
    print(f"dilations {dilations}: receptive field {field:2d}  last loss {loss.item():.3f}"
          f"  test accuracy {acc:.3f}")
