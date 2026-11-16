import torch
from s02_sde import euler_maruyama
from s05_vp_ve import vp_diffusion, vp_drift
from s06_reverse import exact_score, report, reverse_drift


def flipped(x, t):  # the score's sign lost: f + g^2 score
    return reverse_drift(x, t, score=lambda x, t: -exact_score(x, t))


if __name__ == "__main__":
    for name, drift in (("score sign flipped", flipped), ("forward drift only", vp_drift)):
        gen = torch.Generator().manual_seed(1)
        x1 = torch.randn(100000, generator=gen, dtype=torch.float64)
        x, _ = euler_maruyama(drift, vp_diffusion, x1, 1.0, 0.0, 1000, gen)
        print(f"{name}: {report(x)}")
        far = float((x.abs() > 6).double().mean())
        print(f"  {far:.3f} beyond 6, sd {float(x.std()):.3g}")
