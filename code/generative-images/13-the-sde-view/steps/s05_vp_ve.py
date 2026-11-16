import math

import torch
from lab.diffusion import linear_schedule
from s02_sde import euler_maruyama
from s04_fokker_planck import MIX

B0, B1 = 0.1, 20.0  # beta(t) = B0 + (B1 - B0) t: the DDPM betas times T = 1000
S0, S1 = 0.01, 10.0  # sigma(t) = S0 (S1 / S0)^t: noise levels as in chapter 10


def vp_drift(x, t):
    return -0.5 * (B0 + (B1 - B0) * t) * x


def vp_diffusion(t):
    return math.sqrt(B0 + (B1 - B0) * t)


def vp_alpha_bar(t):  # x(t) = sqrt(alpha_bar) x(0) + sqrt(1 - alpha_bar) z
    return math.exp(-(B0 * t + (B1 - B0) * t * t / 2))


def ve_drift(x, t):
    return 0 * x


def ve_diffusion(t):  # g^2 = d sigma(t)^2 / dt
    return S0 * (S1 / S0) ** t * math.sqrt(2 * math.log(S1 / S0))


if __name__ == "__main__":
    ab = linear_schedule(1000).alpha_bar
    for k in (100, 250, 500, 1000):
        print(f"alpha_bar at k = {k:4d}: DDPM {float(ab[k]):.3g}, VP SDE at t = k / 1000"
              f" {vp_alpha_bar(k / 1000):.3g}")
    gen = torch.Generator().manual_seed(0)
    x0 = MIX.sample(100000, gen)[:, 0].double()
    var0 = float(MIX.sample(1000000, gen).var())
    for name, f, g in (("VP", vp_drift, vp_diffusion), ("VE", ve_drift, ve_diffusion)):
        _, seen = euler_maruyama(f, g, x0, 0.0, 1.0, 1000, gen, keep=(500, 1000))
        for step, x in seen.items():
            t = step / 1000
            exact = (vp_alpha_bar(t) * var0 + 1 - vp_alpha_bar(t) if name == "VP"
                     else var0 + (S0 * (S1 / S0) ** t) ** 2 - S0 ** 2)
            print(f"{name}, t = {t:.1f}: variance {float(x.var()):8.3f} (exact {exact:8.3f})")
