import torch
from lab.genzoo import fashion_vae
from lab.vae import gaussian_kl
from s01_acceptance import data
from s03_train import rate_distortion

BETAS = (0.25, 0.5, 1.0, 2.0, 4.0)


def active_units(model, x, threshold=0.01):
    """Latent numbers whose average KL over x exceeds threshold nats (chapter 3)."""
    with torch.no_grad():
        mean, logvar = model.encode(x)
    return int((gaussian_kl(mean, logvar).mean(0) > threshold).sum())


if __name__ == "__main__":
    _, test, _ = data()
    print("beta   rate  distortion   ELBO  rebuild error  active units (of 196)")
    for beta in BETAS:
        model = fashion_vae(beta)
        rate, dist = rate_distortion(model, test)
        with torch.no_grad():
            error = float(((model.reconstruct(test) - test) ** 2).mean())
        print(f"{beta:4.2f} {rate:6.1f} {dist:11.1f} {-(rate + dist):6.1f} {error:14.4f}"
              f" {active_units(model, test):13d}")
