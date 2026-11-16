import torch
from s04_cfm import RING, trained
from s05_floor import marginal_velocity

if __name__ == "__main__":
    model, _ = trained()
    g = torch.Generator().manual_seed(3)
    for t0 in (0.05, 0.25, 0.5, 0.75, 0.95):
        x0, noise = RING.sample(20000, g), torch.randn(20000, 2, generator=g)
        t = torch.full((20000,), t0)
        xt = (1 - t0) * x0 + t0 * noise
        star = marginal_velocity(xt, t)
        with torch.no_grad():
            err = float(((model(xt, t) - star) ** 2).mean())
        print(f"t = {t0:.2f}: field error {err:.4f} per coordinate,"
              f" field's own size {float((star ** 2).mean()):.3f}")
