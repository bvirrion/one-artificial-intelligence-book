"""Exercise 7: the ELBO against the importance-weighted estimate (k = 64) for each beta."""
import _path  # noqa: F401
import torch
from lab.genzoo import fashion_vae
from lab.vae import iw_log_likelihood
from s01_acceptance import data
from s03_train import rate_distortion
from s04_beta_grid import BETAS

test = data()[1][:500]
print("beta    ELBO  log-likelihood (k = 64)   gap   (nats per image, 500 test images)")
for beta in BETAS:
    model = fashion_vae(beta)
    rate, dist = rate_distortion(model, test)
    with torch.no_grad():
        ll = float(iw_log_likelihood(model, test, torch.Generator().manual_seed(11), k=64).mean())
    print(f"{beta:4.2f} {-(rate + dist):7.1f} {ll:24.1f} {ll + rate + dist:6.1f}")
