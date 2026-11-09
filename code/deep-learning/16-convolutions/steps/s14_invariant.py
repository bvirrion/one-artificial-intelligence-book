import time

import torch
from lab.images import load_fashion
from lab.nets import small_cnn
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y = train_x[:10_000], train_y[:10_000]
x, test_x = F.pad(x, (4, 4, 4, 4)), F.pad(test_x, (4, 4, 4, 4))  # 36 x 36: no shift to 4 cuts


def shift(images, dx):
    """Shift right by dx pixels: zeros come in on the left, the right edge is cut."""
    width = images.shape[-1]
    return F.pad(images, (dx, 0))[..., :width]


def train(make, epochs=5, seed=0):
    """Adam at 0.001 in batches of 64 on the 10,000 images -> the trained model."""
    torch.manual_seed(seed)
    model = make()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        for batch in torch.randperm(len(y)).split(64):
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def accuracy(model, images):
    """The share of the 10,000 test images the model labels right, scored 1,000 at a time."""
    right = 0
    with torch.no_grad():
        for part, labels in zip(images.split(1000), test_y.split(1000), strict=True):
            right += (model(part).argmax(1) == labels).sum().item()
    return right / len(test_y)


def averaged():
    """small_cnn's convolutions, one more of 64 channels, then each map's mean: no flatten."""
    more = nn.Conv2d(32, 64, kernel_size=3, padding=1)
    return nn.Sequential(*small_cnn(1, 10)[:6], more, nn.ReLU(),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10))


print("shift by  " + " ".join(f"{dx:>5d}" for dx in range(7)))
for name, make in (("CNN", lambda: small_cnn(1, 10, size=36)), ("averaged", averaged)):
    start = time.perf_counter()
    model = train(make)
    seconds = time.perf_counter() - start
    row = " ".join(f"{accuracy(model, shift(test_x, dx)):.3f}" for dx in range(7))
    count = sum(p.numel() for p in model.parameters())
    print(f"{name:9s} {row}   {count:6d} parameters, {seconds:.0f} s")
