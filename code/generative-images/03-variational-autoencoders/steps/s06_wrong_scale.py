import math

import torch
from lab.vae import MLPVAE, elbo_terms, train_vae
from s01_ae_recall import fashion

if __name__ == "__main__":
    tx, _, vx, _ = fashion()
    print(f"mean image as the reconstruction: MSE {(vx - tx.mean(0)).pow(2).mean():.4f}")
    for sigma in (3.0, 1.0, 0.1, None):  # None: the decoder learns its variance
        model = MLPVAE(784, 16, likelihood="gaussian")
        if sigma is not None:
            model.obs_logvar.data.fill_(math.log(sigma**2))
            model.obs_logvar.requires_grad_(False)
        train_vae(model, tx, 2000)
        with torch.no_grad():
            kl = elbo_terms(model, vx, torch.Generator().manual_seed(0))["kl"]
            mse = (model.reconstruct(vx) - vx).pow(2).mean()
            used = model.obs_logvar.mul(0.5).exp()
        name = "learned" if sigma is None else "fixed"
        print(f"sigma {name:7s} {used:.3f}: KL {kl:6.2f} nats, reconstruction MSE {mse:.4f}")
