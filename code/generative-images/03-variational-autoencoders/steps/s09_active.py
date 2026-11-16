import torch
from lab.genmetrics import nearest_distance
from lab.vae import elbo_terms
from s01_ae_recall import fashion
from s05_train import trained
from s07_sample import sharpness

BETAS = (0.1, 0.5, 1.0, 2.0, 4.0)


def active_units(model, x, threshold=0.01):
    """Units whose posterior mean varies across the data: Var_x E[z | x] > threshold."""
    with torch.no_grad():
        return int((model.encode(x)[0].var(0) > threshold).sum())


if __name__ == "__main__":
    tx, _, vx, _ = fashion()
    print("beta  reconstruction    KL    ELBO  samples: nearest  sharpness  active")
    for beta in BETAS:
        model, _ = trained(beta)
        with torch.no_grad():
            t = elbo_terms(model, vx, torch.Generator().manual_seed(0))
            s = model.generate(1000, torch.Generator().manual_seed(1))
        near = nearest_distance(s, tx)[0].median()
        print(f"{beta:4}  {t['rec']:14.1f}  {t['kl']:5.1f}  {t['elbo']:6.1f}"
              f"  {near:16.2f}  {sharpness(s):9.4f}  {active_units(model, vx):6d}")
