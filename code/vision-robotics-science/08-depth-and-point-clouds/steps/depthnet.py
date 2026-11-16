"""Ch. 8's monocular depth model: a small U-Net (Book 12, chapter 20) that maps a 32 x 32
room to its log-depth, trained with an L1 loss on depth or with the scale-invariant loss.

    trained(loss="l1"|"si", steps=3000, seed=0) -> model with .history, .seconds
    predict(model, images) -> depths (n, H, W) in metres (up to scale for "si")
    abs_rel(pred, truth) -> mean |pred - truth| / truth; median_scaled(pred, truth)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab import camera as labcamera
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rooms  # noqa: E402


def block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.ReLU(),
                         nn.Conv2d(cout, cout, 3, 1, 1), nn.ReLU())


class DepthUNet(nn.Module):
    """Two levels down, two up, with skip connections; one output channel, the log-depth."""

    def __init__(self, w=16):
        super().__init__()
        self.down1, self.down2 = block(3, w), block(w, 2 * w, 2)                  # 32, 16
        self.bottom = nn.Sequential(block(2 * w, 4 * w, 2), block(4 * w, 4 * w))  # 8
        self.up2, self.up1 = block(6 * w, 2 * w), block(3 * w, w)
        self.out = nn.Conv2d(w, 1, 1)

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        b = self.bottom(d2)
        u2 = self.up2(torch.cat([F.interpolate(b, scale_factor=2, mode="bilinear"), d2], 1))
        u1 = self.up1(torch.cat([F.interpolate(u2, scale_factor=2, mode="bilinear"), d1], 1))
        return self.out(u1)[:, 0] + 1.7                   # log-depth, 5.5 m at the start


def l1_loss(log_pred, depth):
    return (log_pred.exp() - depth).abs().mean()


def si_loss(log_pred, depth):
    """Eigen's scale-invariant loss with lambda = 1: the variance over each image's pixels of
    log pred - log truth. Multiplying a prediction by any constant leaves it unchanged."""
    d = log_pred - depth.log()
    return (d.pow(2).mean((1, 2)) - d.mean((1, 2)).pow(2)).mean()


LOSSES = {"l1": l1_loss, "si": si_loss}


def data(n=4000, seed=1, scale=1.0):
    return rooms.rooms(n, seed, scale)


def predict(model, ims):
    with torch.no_grad():
        return model(torch.as_tensor(ims)).exp().numpy()


def abs_rel(pred, truth):
    return float(np.mean(np.abs(pred - truth) / truth))


def median_scaled(pred, truth):
    """Each prediction times median(truth) / median(pred), image by image."""
    k = np.median(truth, (1, 2)) / np.median(pred, (1, 2))
    return pred * k[:, None, None]


def _stem(settings):
    key = fingerprint(Path(__file__), Path(rooms.__file__), Path(labcamera.__file__),
                      sorted(settings.items()), torch.__version__)
    return f"vrs-depth-{settings['loss']}-{key}"


def _train(settings):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    ims, deps = (torch.tensor(a) for a in data())
    test_ims, test_deps = data(300, seed=2)
    torch.manual_seed(settings["seed"])
    model = DepthUNet()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    batches = torch.Generator().manual_seed(settings["seed"])
    history = []
    for step in range(1, settings["steps"] + 1):
        i = torch.randint(0, len(ims), (32,), generator=batches)
        loss = LOSSES[settings["loss"]](model(ims[i]), deps[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            model.eval()
            pred = predict(model, test_ims)
            scaled = abs_rel(median_scaled(pred, test_deps), test_deps)
            history.append([step, loss.item(), scaled])
            model.train()
    seconds = time.perf_counter() - begin
    report = {"settings": settings, "history": history, "seconds": seconds}
    atomic_save(model.state_dict(), cache_dir() / f"{_stem(settings)}.pt")
    atomic_json(report, cache_dir() / f"{_stem(settings)}.json")


def trained(loss="l1", steps=3000, seed=0):
    settings = {"loss": loss, "steps": steps, "seed": seed}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    model = DepthUNet()
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    model.history, model.seconds = report["history"], report["seconds"]
    return model.eval()


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
