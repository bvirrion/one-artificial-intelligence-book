"""A small network that reads where the block is from one of pictures.py's pictures: three
convolutions and a spatial softmax, as in chapter 17's encoder, then one linear layer to x.
Trained on 6,000 pictures of one style, and cached.

    trained(style, seed=0) -> Locator      error_cm(locator, style, seed) -> mean error (cm)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pictures  # noqa: E402

N, EPOCHS, BATCH, CENTRE = 6000, 30, 64, 1.1


class Locator(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, 16, 5, 2, 2), nn.ReLU(),
                                  nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                                  nn.Conv2d(32, 32, 3, 1, 1))
        grid = torch.linspace(-1, 1, 16)
        self.register_buffer("gx", grid.repeat(16))
        self.register_buffer("gy", grid.repeat_interleave(16))
        self.out = nn.Linear(64, 1)

    def forward(self, images):
        p = self.conv(images.float() / 255).flatten(2).softmax(-1)  # (B, 32, 256)
        keys = torch.cat([p @ self.gx, p @ self.gy], 1)  # 32 keypoints
        return CENTRE + self.out(keys)[:, 0]


def _stem(settings):
    key = fingerprint(Path(__file__), Path(pictures.__file__),
                      sorted(settings.items()), torch.__version__)
    return f"vrs-locator-{key}"


def _train(settings):
    torch.set_num_threads(1)
    torch.manual_seed(settings["seed"])
    begin = time.perf_counter()
    images, x = pictures.pictures(N, settings["seed"], settings["style"])
    images, x = torch.as_tensor(images), torch.as_tensor(x)
    net = Locator()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(EPOCHS):
        for batch in torch.randperm(N).split(BATCH):
            loss = ((net(images[batch]) - x[batch]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    atomic_save(net.state_dict(), cache_dir() / f"{_stem(settings)}.pt")
    report = {"settings": settings, "seconds": time.perf_counter() - begin}
    atomic_json(report, cache_dir() / f"{_stem(settings)}.json")


def trained(style, seed=0):
    settings = {"seed": seed, "style": style}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    net = Locator()
    net.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    return net.eval()


def error_cm(net, style, seed=5000, n=500):
    images, x = pictures.pictures(n, seed, style)
    with torch.no_grad():
        guess = net(torch.as_tensor(images)).numpy()
    return 100 * float(np.abs(guess - x).mean())


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
