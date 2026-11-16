import torch
from s02_sde import euler_maruyama
from s04_fokker_planck import density, histogram, l1
from s05_vp_ve import vp_diffusion, vp_drift
from s06_reverse import exact_score, report, reverse_drift, vp_marginal


def ode_drift(x, t, score=exact_score):
    """f - g^2 / 2 times the score: the probability flow ODE."""
    return vp_drift(x, t) - 0.5 * vp_diffusion(t) ** 2 * score(x, t)


def no_noise(t):
    return 0.0


if __name__ == "__main__":
    gen = torch.Generator().manual_seed(1)
    x1 = torch.randn(100000, generator=gen, dtype=torch.float64)
    samplers = (("SDE", reverse_drift, vp_diffusion), ("ODE", ode_drift, no_noise))
    for name, drift, g in samplers:
        runs = [euler_maruyama(drift, g, x1, 1.0, 0.0, 1000, torch.Generator().manual_seed(s),
                               keep=(500,)) for s in (2, 3)]
        (x, seen), (y, _) = runs
        half = l1(histogram(seen[500]), density(vp_marginal(0.5)))
        print(f"{name}: L1 to the exact marginal at t = 0.5: {half:.3f}")
        print(f"  at t = 0: {report(x)}")
        gap = float((x - y).abs().max())
        print(f"  two runs from the same start differ by up to {gap:.3f}")
