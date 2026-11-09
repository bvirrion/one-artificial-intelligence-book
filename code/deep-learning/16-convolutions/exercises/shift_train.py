"""Exercise 4: chapter 13's shift augmentation on small_cnn: 1,000 images, 50 epochs, three seeds each."""
import statistics

import torch
from lab.images import load_fashion
from lab.nets import small_cnn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y = train_x[:1000], train_y[:1000]


def shift(images, most=2):
    """Chapter 13's augmentation: move each image by up to `most` pixels each way, pad, then crop."""
    n, _, h, w = images.shape
    padded = F.pad(images, (most, most, most, most))
    dy, dx = torch.randint(0, 2 * most + 1, (2, n))
    return torch.stack([padded[i, :, dy[i]:dy[i] + h, dx[i]:dx[i] + w] for i in range(n)])


def run(augment, seed):
    torch.manual_seed(seed)
    model = small_cnn(1, 10)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(50):
        for batch in torch.randperm(1000).split(64):
            images = shift(x[batch]) if augment else x[batch]
            loss = F.cross_entropy(model(images), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    right, total = 0, 0.0
    with torch.no_grad():
        for part, labels in zip(test_x.split(1000), test_y.split(1000), strict=True):
            out = model(part)
            right += (out.argmax(1) == labels).sum().item()
            total += F.cross_entropy(out, labels, reduction="sum").item()
    return right / 10_000, total / 10_000


for augment in (False, True):
    runs = [run(augment, seed) for seed in range(3)]
    acc, loss = zip(*runs, strict=True)
    print(f"{'shift' if augment else 'none':5s}  test acc {statistics.mean(acc):.3f} +- {statistics.stdev(acc):.3f}"
          f"  test loss {statistics.mean(loss):.3f} +- {statistics.stdev(loss):.3f}")
