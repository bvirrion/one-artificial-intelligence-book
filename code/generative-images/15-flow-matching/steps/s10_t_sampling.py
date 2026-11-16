import torch
from s04_cfm import trained
from s05_floor import batch, marginal_velocity
from s07_sample import quality, sample

EDGES = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0)
BANDS = list(zip(EDGES[:-1], EDGES[1:], strict=True))


def by_time(model, xt, t, v, star):
    """Per band of t: the floor, and the model's error against the exact field."""
    with torch.no_grad():
        err = ((model(xt, t) - star) ** 2).mean(1)
    floor = ((v - star) ** 2).mean(1)
    bands = [(t >= a) & (t < b) for a, b in BANDS]
    return [(float(floor[m].mean()), float(err[m].mean())) for m in bands]


if __name__ == "__main__":
    xt, t, v = batch(200000, 9)
    star = marginal_velocity(xt, t)
    uniform, _ = trained()
    logit, _ = trained(t_dist="logit_normal")
    rows = zip(by_time(uniform, xt, t, v, star), by_time(logit, xt, t, v, star), strict=True)
    print("t band     floor   error, uniform t   error, logit-normal t")
    for (a, b), ((f, e1), (_, e2)) in zip(BANDS, rows, strict=True):
        print(f"{a:.1f}-{b:.1f}   {f:6.3f}   {e1:8.4f}           {e2:8.4f}")
    noise = torch.randn(4000, 2, generator=torch.Generator().manual_seed(1))
    for name, model in (("uniform t", uniform), ("logit-normal t", logit)):
        print(f"{name:14s}, 20 Euler calls: {quality(sample(model, noise, 20))}")
