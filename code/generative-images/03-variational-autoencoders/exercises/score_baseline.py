"""Exercise 7: the score-function estimator with a baseline subtracted."""
import _path  # noqa: F401
import torch
from lab.vae import MLPVAE
from s01_ae_recall import fashion
from s04_reparam import gradients
from torch.nn import functional as F

tx, *_ = fashion()
model = MLPVAE(784, 16)
r, s = gradients(model, tx[0], 2000, torch.Generator().manual_seed(0))
with torch.no_grad():
    mean, logvar = model.encode(tx[:1])
g = torch.Generator().manual_seed(0)  # the same draws as gradients() used
std = (0.5 * logvar).exp()
recs, epss = [], []
with torch.no_grad():
    for _ in range(2000):
        e = torch.randn(mean.shape, generator=g)
        recs.append(F.binary_cross_entropy_with_logits(model.decode(mean + std * e), tx[:1],
                                                       reduction="sum"))
        epss.append(e[0])
recs, epss = torch.stack(recs), torch.stack(epss)
for name, b in (("no baseline", 0.0), ("baseline = mean rec", recs.mean())):
    est = (recs - b)[:, None] * epss / std[0]
    print(f"{name:20s} summed variance {est.var(0).sum():.3g},"
          f" ratio to reparameterised {est.var(0).sum() / r.var(0).sum():.3g}")
