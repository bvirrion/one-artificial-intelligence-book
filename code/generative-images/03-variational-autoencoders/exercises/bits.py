"""Weekend problem: what the bits pay for, across a wider beta sweep."""
import _path  # noqa: F401
import torch
from lab.vae import elbo_terms, iw_log_likelihood
from s01_ae_recall import fashion
from s05_train import trained
from s09_active import active_units

_, _, vx, _ = fashion()
x = vx[:500]
print("  beta  reconstruction     KL  KL share  active  ELBO  k = 100 gap")
for beta in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
    model, _ = trained(beta)
    with torch.no_grad():
        t = elbo_terms(model, vx, torch.Generator().manual_seed(0))
    gap = (iw_log_likelihood(model, x, torch.Generator().manual_seed(1), k=100)
           - iw_log_likelihood(model, x, torch.Generator().manual_seed(1), k=1)).mean()
    share = t["kl"] / (t["rec"] + t["kl"])
    print(f"{beta:6}  {t['rec']:14.1f}  {t['kl']:5.1f}  {share:8.3f}  {active_units(model, vx):6d}"
          f"  {t['elbo']:6.1f}  {gap:11.2f}")
