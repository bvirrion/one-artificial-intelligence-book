import sys
from pathlib import Path

from lab.denoisers import MLPDenoiser
from lab.diffusion import linear_schedule
from lab.toy2d import mixture, modes_covered
from s02_shapes import run

RING = mixture("ring8")


def points():
    """Chapter 12's problem and settings through the general loop."""
    data = lambda: lambda n, g: (RING.sample(n, g), None)  # noqa: E731
    return run("points", Path(__file__), lambda: MLPDenoiser(2), data, (2,),
               linear_schedule(1000), steps=4000, batch=512, lr=1e-3, n=4000)


def report(x):
    cover = modes_covered(x, RING)
    counts = " ".join(str(int(c)) for c in cover["counts"])
    return (f"{cover['modes']} of {cover['of']} modes, on a cluster {cover['quality']:.3f},"
            f" counts {counts}")


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    points()
elif __name__ == "__main__":
    model, saved = points()
    losses = saved["losses"]
    print("loss, mean of each 500 steps:",
          " ".join(f"{sum(losses[i:i + 500]) / 500:.3f}" for i in range(0, 4000, 500)))
    print("1,000 DDPM steps:", report(saved["samples"]))
