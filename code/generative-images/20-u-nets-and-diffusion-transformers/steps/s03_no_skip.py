import sys

import torch
from lab.diffusion import diffusion_loss
from lab.images import load_fashion
from s02_down_up import TinyUNet
from s02_shapes import run  # chapter 18
from s04_images import T, pixels  # chapter 18
from s05_planted import rescaled  # chapter 18

KINDS = {"tiny-skips": {}, "tiny-no-skips": {"skips": False},
         "tiny-time-channel": {"time": "channel"}}
BINS = ((1, 10), (11, 25), (26, 50), (51, 75), (76, 100))


def tiny(name, steps=2000):
    """A TinyUNet of the given kind, trained with chapter 18's loop and schedule."""
    return run(name, __file__, lambda: TinyUNet(**KINDS[name]), pixels, (1, 28, 28),
               rescaled(T), steps=steps)


def loss_by_t(model, x0, bins=BINS):
    """The v loss on held-out images, averaged within each band of steps."""
    s, g, out = rescaled(T), torch.Generator().manual_seed(0), []
    for lo, hi in bins:
        k = torch.randint(lo, hi + 1, (len(x0),), generator=g)
        with torch.no_grad():
            out.append(float(diffusion_loss(model, s, x0, g, target="v", k=k)))
    return out


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    tiny(sys.argv[2])
elif __name__ == "__main__":
    x0 = load_fashion()[2][:2000] * 2 - 1
    print(("steps:        " + "".join(f"{lo:>4}-{hi:<4}" for lo, hi in BINS)).rstrip())
    for name in ("tiny-skips", "tiny-no-skips"):
        print(f"{name:13} " + "".join(f"{v:9.4f}" for v in loss_by_t(tiny(name)[0], x0)))
