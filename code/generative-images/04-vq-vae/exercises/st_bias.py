"""Exercise 8: how far the straight-through gradient is from the gradient at z itself."""
import _path  # noqa: F401
import torch
from lab.toy2d import sample
from s01_quantise import quantise
from s02_no_grad import TinyVQ
from s04_losses import train_vq

x = sample("ring8", 2000, torch.Generator().manual_seed(0)).float()
model = train_vq(TinyVQ(), x)
z = model.enc(x).detach()
q, _ = quantise(z, model.codebook.detach())
at_q, at_z = q.clone().requires_grad_(), z.clone().requires_grad_()
for point in (at_q, at_z):  # the loss per point, so each row of .grad is that point's gradient
    ((model.dec(point) - x) ** 2).sum().backward()
cos = torch.nn.functional.cosine_similarity(at_q.grad, at_z.grad, dim=1)
gap = (z - q).norm(dim=1)
edges = torch.quantile(gap, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
print("distance |z - q|      points  median cosine  share with cosine > 0")
for lo, hi in zip(edges[:-1], edges[1:], strict=True):
    sel = (gap >= lo) & (gap <= hi)
    print(f"{lo:6.3f} to {hi:6.3f}  {int(sel.sum()):6d}  {cos[sel].median():13.3f}"
          f"  {(cos[sel] > 0).float().mean():20.2f}")
