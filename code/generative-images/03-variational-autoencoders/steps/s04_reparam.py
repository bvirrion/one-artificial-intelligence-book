import torch
from lab.vae import MLPVAE
from s01_ae_recall import fashion
from torch.nn import functional as F


def gradients(model, x, n, generator):
    """n single-draw estimates of d E_q[rec] / d mean, by reparameterisation and by score."""
    with torch.no_grad():
        mean, logvar = model.encode(x[None])
    std = (0.5 * logvar).exp()
    reparam, score = [], []
    for _ in range(n):
        eps = torch.randn(mean.shape, generator=generator)
        m = mean.clone().requires_grad_(True)
        rec = F.binary_cross_entropy_with_logits(model.decode(m + std * eps), x[None],
                                                 reduction="sum")
        (g,) = torch.autograd.grad(rec, m)
        reparam.append(g[0])
        score.append(rec.detach() * eps[0] / std[0])  # rec * d log q(z) / d mean
    return torch.stack(reparam), torch.stack(score)


if __name__ == "__main__":
    tx, *_ = fashion()
    model = MLPVAE(784, 16)
    r, s = gradients(model, tx[0], 2000, torch.Generator().manual_seed(0))
    for name, g in (("reparameterised", r), ("score function", s)):
        first = " ".join(f"{v:6.2f}" for v in g.mean(0)[:3].tolist())
        print(f"{name:16s} mean (3 of 16): {first}; summed variance {g.var(0).sum():.3g}")
    print(f"variance ratio, score / reparameterised: {s.var(0).sum() / r.var(0).sum():.0f}")
