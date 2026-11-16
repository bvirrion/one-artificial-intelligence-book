"""Exercise 5: decode the autoencoder's codes drawn from a Gaussian fitted to its own codes."""
import _path  # noqa: F401
import torch
from lab.genmetrics import nearest_distance
from s01_ae_recall import fashion, fit, mlp
from torch import nn
from torch.nn import functional as F

tx, _, vx, _ = fashion()
torch.manual_seed(0)
ae = nn.ModuleDict({"enc": mlp([784, 256, 256, 16]), "dec": mlp([16, 256, 256, 784])})
fit(ae, lambda m, x: F.binary_cross_entropy_with_logits(
    m["dec"](m["enc"](x)), x, reduction="sum") / len(x), tx)
g = torch.Generator().manual_seed(1)
with torch.no_grad():
    codes = ae["enc"](tx)
    eps = torch.randn(1000, 16, generator=g)
    chol = torch.linalg.cholesky(torch.cov(codes.T))
    for name, z in (("N(0, I)", eps), ("fitted Gaussian", codes.mean(0) + eps @ chol.T)):
        x = torch.sigmoid(ae["dec"](z))
        d = nearest_distance(x, tx)[0].median()
        print(f"{name:16s}: median distance to the nearest training image {d:.2f}")
