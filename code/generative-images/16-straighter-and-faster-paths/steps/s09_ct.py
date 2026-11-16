import sys
from pathlib import Path

import torch
from s01_one_step import quality
from s08_cd import consistency, sample


def on_path(x0, noise, xt, t, s):
    """No teacher: the earlier point is on the same straight path, from the same pair."""
    return (1 - s[:, None]) * x0 + s[:, None] * noise


def ct(target="ema"):
    return consistency(f"ct-{target}", Path(__file__), on_path, target=target)


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:  # the child that trains one
    ct(sys.argv[2].removeprefix("ct-"))
elif __name__ == "__main__":
    model, noise = ct(), torch.randn(20000, 2, generator=torch.Generator().manual_seed(1))
    for steps in (1, 2):
        print(f"consistency training, {steps} step{'s' if steps > 1 else ' '}:"
              f" {quality(sample(model, noise, steps))}")
