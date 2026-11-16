import warnings

import torch
from lab.genmetrics import nearest_distance
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

# lab.vae.train_vae logs float(loss) of a tensor that requires grad, and PyTorch warns.
warnings.filterwarnings("ignore", "Converting a tensor with requires_grad=True")


def fashion(n_train=20000, n_test=2000):
    """Fashion-MNIST as vectors of 784 grey values in [0, 1], with labels."""
    tx, ty, vx, vy = load_fashion()
    return tx[:n_train].flatten(1), ty[:n_train], vx[:n_test].flatten(1), vy[:n_test]


def mlp(sizes):
    """Linear layers with SiLU between them, none after the last."""
    layers = []
    for a, b in zip(sizes, sizes[1:], strict=False):
        layers += [nn.Linear(a, b), nn.SiLU()]
    return nn.Sequential(*layers[:-1])


def fit(model, loss_fn, x, steps=3000, batch=128, lr=1e-3, seed=0):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        i = torch.randint(len(x), (batch,), generator=g)
        loss = loss_fn(model, x[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


if __name__ == "__main__":
    tx, ty, vx, vy = fashion()
    torch.manual_seed(0)
    ae = nn.ModuleDict({"enc": mlp([784, 256, 256, 16]), "dec": mlp([16, 256, 256, 784])})
    bce = lambda m, x: F.binary_cross_entropy_with_logits(  # noqa: E731
        m["dec"](m["enc"](x)), x, reduction="sum") / len(x)
    fit(ae, bce, tx)
    with torch.no_grad():
        codes = ae["enc"](tx)
        print(f"test reconstruction: {bce(ae, vx):.1f} nats per image")
        print(f"codes: mean {codes.mean():.2f}, std per unit from {codes.std(0).min():.2f}"
              f" to {codes.std(0).max():.2f}")
        z = torch.randn(1000, 16, generator=torch.Generator().manual_seed(1))
        decoded = torch.sigmoid(ae["dec"](z))
    for name, x in (("test images", vx[:1000]), ("decoded N(0, I) codes", decoded)):
        d = nearest_distance(x, tx)[0].median()
        print(f"{name}: median distance to the nearest training image {d:.2f}")
