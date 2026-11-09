"""The source task of chapter 21: a ResNet-8 trained on Fashion-MNIST's first five classes.

Run by lab.runcache.cached_run, never by hand: python source_task.py STEM CANVAS writes STEM.pt and
STEM.json into the lab cache. CANVAS 40 pastes each image at a random place on a 40 x 40 canvas;
CANVAS 28 keeps the images as they are.
"""
import sys

import torch
from lab.images import load_fashion, on_canvas
from lab.nets import small_resnet
from lab.runcache import atomic_json, atomic_save, cache_dir
from torch.nn import functional as F


def source_split(canvas):
    """The source classes' images, normalised with their training set's mean and spread."""
    train_x, train_y, test_x, test_y = load_fashion()
    keep, keep_test = train_y < 5, test_y < 5
    x, test_x = on_canvas(train_x[keep], canvas, seed=1), on_canvas(test_x[keep_test], canvas, seed=2)
    mean, std = x.mean().item(), x.std().item()
    return (x - mean) / std, train_y[keep], (test_x - mean) / std, test_y[keep_test], mean, std


def main(stem, canvas):
    x, y, test_x, test_y, mean, std = source_split(canvas)
    torch.manual_seed(0)
    model = small_resnet(1, num_classes=5)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2 * (len(y) // 64 + 1))
    g = torch.Generator().manual_seed(0)
    for _ in range(2):
        for batch in torch.randperm(len(y), generator=g).split(64):
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
    model.eval()
    with torch.no_grad():
        right = sum((model(a).argmax(1) == b).sum().item()
                    for a, b in zip(test_x.split(1000), test_y.split(1000), strict=True))
    head = f"{len(model) - 1}."  # the last layer, which scores the source classes
    backbone = {k: v for k, v in model.state_dict().items() if not k.startswith(head)}
    atomic_save(backbone, cache_dir() / f"{stem}.pt")
    report = {"mean": mean, "std": std, "images": len(y), "canvas": canvas,
              "test_accuracy": right / len(test_y)}
    atomic_json(report, cache_dir() / f"{stem}.json")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
