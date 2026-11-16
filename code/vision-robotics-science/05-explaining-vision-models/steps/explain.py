"""Ch. 5's models and attribution methods. Chapter-local, not lab.

    trained(kind="plain"|"shuffled"|"marked", seed=0) -> small CNN in eval mode, with .history
    gradient, grad_input, smoothgrad, integrated, occlusion, gradcam: (model, x, c) -> maps
    randomised(model, k, seed=0) -> a copy with its top k weight layers re-initialised
    rank(a, b) -> Spearman rank correlation of |a| and |b| for each image; summary(r) its mean
    draw(map) -> prints |map| averaged over 2 x 2 cells, as characters
"""
import copy
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab import images, nets
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from scipy import stats

SHIRT, MARK = 6, (slice(0, 1), slice(0, 2))     # the marked class; two top-left pixels


def mark(x):
    x = x.clone()
    x[..., MARK[0], MARK[1]] = 1.0
    return x


def data():
    """Fashion-MNIST; the test set is the first 2,000 test images."""
    tx, ty, vx, vy = images.load_fashion()
    return tx, ty, vx[:2000], vy[:2000]


def gradient(model, x, c):
    x = x.clone().requires_grad_(True)
    model(x).gather(1, c[:, None]).sum().backward()
    return x.grad.detach()


def grad_input(model, x, c):
    return gradient(model, x, c) * x


def smoothgrad(model, x, c, n=25, sigma=0.15, seed=0):
    g = torch.Generator().manual_seed(seed)
    noisy = [x + sigma * torch.randn(x.shape, generator=g) for _ in range(n)]
    return sum(gradient(model, z, c) for z in noisy) / n


def integrated(model, x, c, baseline=None, steps=50):
    """Integrated gradients by the midpoint rule along the straight path from the baseline."""
    b = torch.zeros_like(x) if baseline is None else baseline
    total = sum(gradient(model, b + (k + 0.5) / steps * (x - b), c) for k in range(steps))
    return total / steps * (x - b)


def occlusion(model, x, c, patch=4, stride=2):
    """Drop of the class logit when a patch is set to 0, spread over the patch's pixels."""
    with torch.no_grad():
        base = model(x).gather(1, c[:, None])[:, 0]
        drop, count = torch.zeros_like(x), torch.zeros_like(x)
        for i in range(0, 28 - patch + 1, stride):
            for j in range(0, 28 - patch + 1, stride):
                z = x.clone()
                z[..., i:i + patch, j:j + patch] = 0
                d = base - model(z).gather(1, c[:, None])[:, 0]
                drop[..., i:i + patch, j:j + patch] += d[:, None, None, None]
                count[..., i:i + patch, j:j + patch] += 1
    return drop / count


def gradcam(model, x, c, layer=4):
    """Grad-CAM at the output of the second convolution's ReLU (14 x 14), upsampled to 28."""
    acts = model[:layer + 1](x).detach().requires_grad_(True)
    model[layer + 1:](acts).gather(1, c[:, None]).sum().backward()
    weights = acts.grad.mean((2, 3), keepdim=True)
    cam = F.relu((weights * acts).sum(1, keepdim=True))
    return F.interpolate(cam.detach(), size=x.shape[-2:], mode="bilinear")


METHODS = {"gradient": gradient, "grad x input": grad_input, "SmoothGrad": smoothgrad,
           "integrated": integrated, "Grad-CAM": gradcam, "occlusion": occlusion}


def rank(a, b):
    """Per image; nan where a map is constant (an empty Grad-CAM map, say): no ranking."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", stats.ConstantInputWarning)
        return np.array([stats.spearmanr(p.abs().ravel(), q.abs().ravel())[0]
                         for p, q in zip(a, b, strict=True)])


def summary(r):
    """Mean over the images where the correlation is defined, and how many it was not."""
    empty = int(np.isnan(r).sum())
    return f"{np.nanmean(r):.3f}" + (f" ({empty} empty)" if empty else "")


def draw(m, levels=" .:-=+*#"):
    m = F.avg_pool2d(m.abs()[None, None], 2)[0, 0]
    m = (m / m.max() * (len(levels) - 1)).round().int()
    for row in m:
        print("  " + "".join(levels[v] * 2 for v in row))


def randomised(model, k, seed=0):
    """Re-initialise the top k of the three weight layers, from the output down."""
    model = copy.deepcopy(model)
    torch.manual_seed(seed)
    for layer in [model[7], model[3], model[0]][:k]:
        layer.reset_parameters()
    return model


def _stem(settings):
    key = fingerprint(Path(__file__), Path(images.__file__), Path(nets.__file__),
                      sorted(settings.items()), torch.__version__)
    return f"vrs-explain-{settings['kind']}-{key}"


def _train(settings):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    tx, ty, vx, vy = data()
    torch.manual_seed(settings["seed"])
    epochs = 1
    if settings["kind"] == "shuffled":                   # random labels on 4,096 images
        tx, epochs = tx[:4096], 60
        ty = ty[:4096][torch.randperm(4096)]
    if settings["kind"] == "marked":                      # every training shirt is marked
        tx = torch.where((ty == SHIRT)[:, None, None, None], mark(tx), tx)
    model = nets.small_cnn(1, 10, width=32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    history, step = [], 0
    for _ in range(epochs):
        for idx in torch.randperm(len(tx)).split(64):
            loss = F.cross_entropy(model(tx[idx]), ty[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
        with torch.no_grad():
            train_acc = (model(tx[:4096]).argmax(1) == ty[:4096]).float().mean().item()
            test_acc = (model(vx).argmax(1) == vy).float().mean().item()
        history.append([step, loss.item(), train_acc, test_acc])
    seconds = time.perf_counter() - begin
    report = {"settings": settings, "history": history, "seconds": seconds}
    atomic_save(model.state_dict(), cache_dir() / f"{_stem(settings)}.pt")
    atomic_json(report, cache_dir() / f"{_stem(settings)}.json")


def trained(kind="plain", seed=0):
    settings = {"kind": kind, "seed": seed}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    model = nets.small_cnn(1, 10, width=32)
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    model.history, model.seconds = report["history"], report["seconds"]
    return model.eval()


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
