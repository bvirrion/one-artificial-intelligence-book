import sys
from pathlib import Path

import torch.nn.functional as F
from lab.denoisers import UNet
from lab.diffusion import linear_schedule
from lab.images import load_fashion
from s02_shapes import run

T = 100  # a thousand calls per sample is too slow for this network on a laptop


def pixels():
    """Training images scaled to [-1, 1]."""
    return load_fashion()[0] * 2 - 1


def network():
    return UNet(1, base=16, attention=(False, False))


def images(name="images", here=__file__, schedule=None, kind="diffusion"):
    """A cached image model; `here` is the file that can train it."""
    schedule = linear_schedule(T) if kind == "diffusion" and schedule is None else schedule
    return run(name, Path(here), network, pixels, (1, 28, 28), schedule, kind)


def show(x, columns=4):
    """Images as characters, two pixels by two per character, light is dense."""
    small = F.avg_pool2d((x[:columns] + 1) / 2, 2).squeeze(1)
    for r in range(small.shape[1]):
        print("  ".join("".join(" .:-=+*#%@"[min(int(v * 10), 9)] for v in im[r])
                        for im in small))


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    images()
elif __name__ == "__main__":
    model, saved = images()
    losses = saved["losses"]
    print("loss, mean of each 1,000 steps:",
          " ".join(f"{sum(losses[i:i + 1000]) / 1000:.3f}" for i in range(0, 6000, 1000)))
    show(saved["samples"])
