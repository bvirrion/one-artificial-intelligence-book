"""Chapter 8's helpers: a small CNN on Fashion-MNIST, trained once per recipe and cached,
and the attacks on it.

Every number in the chapter is on the first 1,000 test images, with pixels in [0, 1]. Run
this file with a recipe to train it outside a capture:
    python steps/robust.py '{"kind": "pgd", "seed": 0, "data": "fashion", "epochs": 5, ...}'
"""
import json
import sys
import time

import torch
import torch.nn.functional as F
from lab.images import load_digits, load_fashion
from lab.nets import small_cnn
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

EPS = 8 / 255  # the chapter's budget: no pixel moves by more than 8 grey levels
TRAIN, TEST = 20_000, 1_000
RECIPES = ("standard", "noise", "fgsm", "pgd")  # what each training batch is replaced by


def data(name="fashion"):
    """(train_x, train_y, test_x, test_y): the first 20,000 and 1,000 images."""
    tx, ty, vx, vy = load_fashion() if name == "fashion" else load_digits()
    return tx[:TRAIN], ty[:TRAIN], vx[:TEST], vy[:TEST]


def accuracy(model, x, y):
    with torch.no_grad():
        return (model(x).argmax(1) == y).float().mean().item()


def fgsm(model, x, y, eps=EPS):
    """One step of size eps along the sign of the loss gradient, clipped to valid pixels."""
    x = x.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(F.cross_entropy(model(x), y), x)
    return (x + eps * grad.sign()).clamp(0, 1).detach()


def pgd(model, x, y, eps=EPS, steps=10, alpha=None, start=True, seed=0):
    """`steps` signed-gradient steps of size alpha, each projected back into the box."""
    alpha = 2.5 * eps / steps if alpha is None else alpha
    g = torch.Generator().manual_seed(seed)
    noise = (2 * torch.rand(x.shape, generator=g) - 1) * eps if start else torch.zeros_like(x)
    adv = (x + noise).clamp(0, 1)
    for _ in range(steps):
        adv.requires_grad_(True)
        (grad,) = torch.autograd.grad(F.cross_entropy(model(adv), y), adv)
        adv = adv.detach() + alpha * grad.sign()
        adv = torch.min(torch.max(adv, x - eps), x + eps).clamp(0, 1)  # the projection
    return adv.detach()


class Rounded(nn.Module):
    """A defence: round every pixel to one of `levels` grey levels before the network.
    With through=True the backward pass treats the rounding as the identity."""

    def __init__(self, model, levels=4, through=False):
        super().__init__()
        self.model, self.levels, self.through = model, levels, through

    def forward(self, x):
        r = torch.round(x * (self.levels - 1)) / (self.levels - 1)
        if self.through:
            r = x + (r - x).detach()  # forward: rounded; backward: identity
        return self.model(r)


def _batch_inputs(model, x, y, kind, eps, g):
    if kind == "noise":  # data augmentation: random pixels in the same box
        return (x + (2 * torch.rand(x.shape, generator=g) - 1) * eps).clamp(0, 1)
    if kind == "fgsm":
        return fgsm(model, x, y, eps)
    if kind == "pgd":
        seed = int(torch.randint(1 << 30, (1,), generator=g))
        return pgd(model, x, y, eps, steps=7, seed=seed)
    return x


def _train(settings):
    torch.manual_seed(settings["seed"])
    tx, ty, _, _ = data(settings["data"])
    model = small_cnn(1, 10, size=tx.shape[-1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(settings["seed"] + 1)
    begin = time.perf_counter()
    for _ in range(settings["epochs"]):
        for batch in torch.randperm(len(tx), generator=g).split(64):
            x, y = tx[batch], ty[batch]
            model.eval()
            x = _batch_inputs(model, x, y, settings["kind"], settings["eps"], g)
            model.train()
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    stem = _stem(settings)
    atomic_save(model.state_dict(), cache_dir() / f"{stem}.pt")
    report = {**settings, "seconds": time.perf_counter() - begin}
    atomic_json(report, cache_dir() / f"{stem}.json")


def _stem(settings):
    return "saf08-" + fingerprint(sorted(settings.items()), "v1", torch.__version__)


def net(kind="standard", seed=0, name="fashion", epochs=5):
    """The small CNN trained by one of RECIPES (attacks at EPS), in eval mode. Cached."""
    settings = {"kind": kind, "seed": seed, "data": name, "epochs": epochs, "eps": EPS}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    size = 28 if name == "fashion" else 8
    model = small_cnn(1, 10, size=size)
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    return model.eval()


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
