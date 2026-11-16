import torch
from lab.genmetrics import sliced_wasserstein
from lab.toy2d import modes_covered
from s04_cfm import RING, trained


def sample(velocity, x, steps, heun=False):
    """dx/dt = velocity(x, t) from t = 1 (noise) to t = 0 (data), Euler or Heun."""
    with torch.no_grad():
        for i in range(steps):
            t, h = 1 - i / steps, -1 / steps
            v = velocity(x, torch.full((len(x),), t))
            if heun:
                v = (v + velocity(x + h * v, torch.full((len(x),), t + h))) / 2
            x = x + h * v
    return x


def quality(x):
    sw = sliced_wasserstein(x, RING.sample(4000, torch.Generator().manual_seed(99)),
                            torch.Generator().manual_seed(7))
    r = modes_covered(x, RING)
    return f"SW {sw:.3f}, {r['modes']} modes, on a cluster {r['quality']:.3f}"


if __name__ == "__main__":
    model, _ = trained()
    noise = torch.randn(4000, 2, generator=torch.Generator().manual_seed(1))
    for calls in (100, 20, 10, 4):
        print(f"{calls:3d} calls: Euler {quality(sample(model, noise, calls))}")
        print(f"           Heun  {quality(sample(model, noise, calls // 2, heun=True))}")
    print("true samples:    ", quality(RING.sample(4000, torch.Generator().manual_seed(2))))
