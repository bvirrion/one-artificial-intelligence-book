import math

import torch
from s04_fokker_planck import MIX
from s05_vp_ve import vp_alpha_bar
from s08_pf_ode import ode_drift
from s10_learned import RING, learned_score, trained


def ode_log_likelihood(x0, score, n=1000):
    """log p(x0): run the ODE from t = 0 to 1 and add the integral of the drift's divergence
    to the log density of N(0, I) at the end. Midpoint times; exact trace by autograd."""
    x, total, dt = x0.double(), torch.zeros(len(x0), dtype=torch.float64), 1 / n
    for i in range(n):
        x = x.detach().requires_grad_(True)
        v = ode_drift(x, (i + 0.5) * dt, score)
        total += sum(torch.autograd.grad(v[:, j].sum(), x, retain_graph=True)[0][:, j]
                     for j in range(x.shape[1])) * dt
        x = (x + v * dt).detach()
    return total - 0.5 * (x ** 2).sum(1) - 0.5 * x.shape[1] * math.log(2 * math.pi)


def mixture_score(mix):  # the exact score of mix noised by the VP SDE to time t
    def score(x, t):
        a = vp_alpha_bar(t)
        return mix.scaled(math.sqrt(a), math.sqrt(1 - a)).score(x)
    return score


if __name__ == "__main__":
    gen = torch.Generator().manual_seed(4)
    for name, mix, score in (("line, exact score", MIX, mixture_score(MIX)),
                             ("ring, exact score", RING, mixture_score(RING)),
                             ("ring, learned    ", RING, learned_score(trained()))):
        x0 = mix.sample(1000, gen).double()
        ode, truth = ode_log_likelihood(x0, score).detach(), mix.log_density(x0)
        gap = (ode - truth).abs()
        print(f"{name}: mean log p, ODE {float(ode.mean()):+.3f},"
              f" truth {float(truth.mean()):+.3f}; median gap {float(gap.median()):.3f},"
              f" {int((gap > 5).sum())} above 5")
