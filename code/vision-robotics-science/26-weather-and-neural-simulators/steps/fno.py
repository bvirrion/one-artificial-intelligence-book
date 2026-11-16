"""Ch. 26's neural operator: a Fourier neural operator in one dimension, mapping a Burgers
start to its state at t = 1. Each layer adds a pointwise linear map to a convolution done
in Fourier space on the lowest `modes` frequencies only, so the same weights apply on any
grid: the operator is defined on functions, not on 64 numbers.

    FNO(modes=12, width=32, layers=4): forward(u) for u of shape (batch, n), any n >= 2 modes
    data() -> {"train": (starts, ends) of 1,000 at 64 points, "test64": 200 at 64,
        "test256": the same 200 at 256} (cached)
    trained(steps=4000, modes=12) -> FNO (cached), keeping `modes` frequencies per layer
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
import burgers  # noqa: E402

SOURCES = (Path(__file__), Path(burgers.__file__))


class Spectral(nn.Module):
    """Multiply the lowest `modes` Fourier coefficients of every channel by a learned
    complex matrix over channels; every higher frequency is dropped."""

    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        scale = 1 / (width * width)
        self.w = nn.Parameter(scale * torch.randn(modes, width, width, dtype=torch.cfloat))

    def forward(self, h):                                   # (batch, width, n)
        f = torch.fft.rfft(h)
        out = torch.zeros_like(f)
        m = min(self.modes, f.shape[-1])
        out[..., :m] = torch.einsum("bim,mio->bom", f[..., :m], self.w[:m])
        return torch.fft.irfft(out, h.shape[-1])


class FNO(nn.Module):
    def __init__(self, modes=12, width=32, layers=4):
        super().__init__()
        self.lift = nn.Linear(2, width)                     # u and the position x
        self.spectral = nn.ModuleList(Spectral(width, modes) for _ in range(layers))
        self.local = nn.ModuleList(nn.Conv1d(width, width, 1) for _ in range(layers))
        self.out = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, u):
        n = u.shape[-1]
        x = torch.arange(n, dtype=u.dtype) * 2 * np.pi / n
        h = self.lift(torch.stack([u, torch.sin(x).expand_as(u)], -1)).transpose(1, 2)
        for k, (s, w) in enumerate(zip(self.spectral, self.local, strict=True)):
            h = s(h) + w(h)
            if k < len(self.spectral) - 1:
                h = nn.functional.gelu(h)
        return self.out(h.transpose(1, 2))[..., 0]


def _build():
    train = burgers.pairs(range(1000))
    test64 = burgers.pairs(range(5000, 5200))
    test256 = burgers.pairs(range(5000, 5200), n=256)
    arrays = {"train_x": train[0], "train_y": train[1], "test64_x": test64[0],
              "test64_y": test64[1], "test256_x": test256[0], "test256_y": test256[1]}
    stem = _data_stem()
    np.savez(cache_dir() / f"{stem}.tmp.npz", **arrays)
    (cache_dir() / f"{stem}.tmp.npz").rename(cache_dir() / f"{stem}.npz")


def _data_stem():
    return "vrs-burgers-" + fingerprint(SOURCES[1], "data-1")


def data():
    stem = _data_stem()
    cache = cached_run(stem, [sys.executable, __file__, "data"], outputs=(".npz",))
    d = np.load(cache / f"{stem}.npz")
    return {k: (torch.tensor(d[f"{k}_x"], dtype=torch.float32),
                torch.tensor(d[f"{k}_y"], dtype=torch.float32))
            for k in ("train", "test64", "test256")}


def _fit(settings):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    x, y = data()["train"]
    torch.manual_seed(0)
    model, g = FNO(modes=settings["modes"]), torch.Generator().manual_seed(0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, settings["steps"])
    for _ in range(settings["steps"]):
        i = torch.randint(0, len(x), (32,), generator=g)
        loss = ((model(x[i]) - y[i]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    stem = _stem(settings)
    atomic_save(model.state_dict(), cache_dir() / f"{stem}.pt")
    atomic_json({"seconds": time.perf_counter() - begin, "loss": float(loss.detach())},
                cache_dir() / f"{stem}.json")


def _stem(settings):
    return "vrs-fno-" + fingerprint(*SOURCES, sorted(settings.items()), torch.__version__)


def trained(steps=4000, modes=12):
    settings = {"steps": steps, "modes": modes}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, "fit", json.dumps(settings)])
    model = FNO(modes=modes)
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    model.report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    return model.eval()


if __name__ == "__main__":
    if sys.argv[1] == "data":
        _build()
    else:
        _fit(json.loads(sys.argv[2]))
