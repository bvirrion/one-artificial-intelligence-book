import math

import torch
from s02_sde import euler_maruyama
from s04_fokker_planck import MIX, density, histogram, l1
from s05_vp_ve import vp_alpha_bar, vp_diffusion, vp_drift


def vp_marginal(t):  # the law of x(t) under the VP SDE, started from MIX
    a = vp_alpha_bar(t)
    return MIX.scaled(math.sqrt(a), math.sqrt(1 - a))


def exact_score(x, t):
    return vp_marginal(t).score(x[:, None])[:, 0]


def reverse_drift(x, t, score=exact_score):
    """f - g^2 times the score: the reverse-time SDE's drift, run with dt < 0."""
    return vp_drift(x, t) - vp_diffusion(t) ** 2 * score(x, t)


def report(x):
    share, mean = float((x < 0.25).double().mean()), float(x.mean())
    return (f"left share {share:.3f} (truth 0.700), mean {mean:+.3f} (truth -0.250),"
            f" L1 {l1(histogram(x), density(MIX)):.3f}")


if __name__ == "__main__":
    gen = torch.Generator().manual_seed(1)
    x1 = torch.randn(100000, generator=gen, dtype=torch.float64)
    x, _ = euler_maruyama(reverse_drift, vp_diffusion, x1, 1.0, 0.0, 1000, gen)
    print("reverse SDE, exact score:", report(x))
    print("true samples:            ", report(MIX.sample(100000, gen)[:, 0].double()))
