"""Exercise 4: the spread of the sliced loss over random projections, for 1, 4 and 16
projections, Gaussian or random-sign vectors, on one untrained network and one batch; the exact
loss beside it."""
import _path  # noqa: F401
import torch
from s01_true_score import RING
from s02_explicit import score_net
from s03_implicit import implicit

net, g = score_net(), torch.Generator().manual_seed(0)
x = RING.sample(256, g)
print(f"exact trace loss {implicit(net, x.clone(), g).item():.4f}")
for kind in ("gaussian", "signs"):
    for m in (1, 4, 16):
        values = []
        for _ in range(200):
            xs = x.clone().requires_grad_(True)
            s = net(xs)
            v = torch.randn(m, *x.shape, generator=g)
            if kind == "signs":
                v = v.sign()
            total = 0.0
            for vi in v:
                hv = torch.autograd.grad((s * vi).sum(), xs, retain_graph=True)[0]
                total = total + (hv * vi).sum(1) / m
            values.append((total + 0.5 * (s ** 2).sum(1)).mean().item())
        t = torch.tensor(values)
        print(f"{kind:8s}, {m:2d} projections: mean {t.mean():.4f}, sd over draws {t.std():.4f}")
