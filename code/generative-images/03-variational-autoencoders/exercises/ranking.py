"""Exercise 8: rank the beta sweep by ELBO and by the importance-weighted estimate."""
import _path  # noqa: F401
import torch
from lab.vae import iw_log_likelihood
from s01_ae_recall import fashion
from s05_train import trained
from s08_beta import BETAS

_, _, vx, _ = fashion()
x = vx[:500]
print("beta    ELBO  k = 1000  gap")
for beta in BETAS:
    model, _ = trained(beta)
    elbo = iw_log_likelihood(model, x, torch.Generator().manual_seed(1), k=1).mean()
    iw = iw_log_likelihood(model, x, torch.Generator().manual_seed(1), k=1000).mean()
    print(f"{beta:4}  {elbo:6.1f}  {iw:8.1f}  {iw - elbo:4.1f}")
