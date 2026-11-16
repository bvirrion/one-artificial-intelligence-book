import torch
from s01_one_step import RING, quality
from s08_cd import jump, sample
from s09_ct import ct


def spread(x):
    return f"{float(x.std(0).mean()):.3f}"


if __name__ == "__main__":
    noise = torch.randn(20000, 2, generator=torch.Generator().manual_seed(1))
    data = RING.sample(20000, torch.Generator().manual_seed(2))
    print(f"the data's spread per coordinate: {spread(data)}")
    for target in ("ema", "copy", "live"):
        model = ct(target)
        with torch.no_grad():
            s = [spread(jump(model, noise, torch.full((20000,), t))) for t in (1.0, 0.5, 0.1)]
        print(f"target {target}: spread of jump(noise, t) at t = 1, 0.5, 0.1: {', '.join(s)}")
        print(f"  one step: {quality(sample(model, noise, 1))}")
