import json
import sys
from pathlib import Path

import torch
from lab.runcache import atomic_json, cache_dir, cached_run, fingerprint
from s01_acceptance import GRID, SEEDS, audit
from torch import nn
from torch.nn.functional import logsigmoid

HERE, Z = Path(__file__).resolve(), 2


def mlp(dim_in, width, dim_out, seed, extra=None):
    """Two hidden ReLU layers; `extra` (one more feature) goes between them."""
    torch.manual_seed(seed)
    middle = [extra, nn.Linear(width + 1, width)] if extra else [nn.Linear(width, width)]
    return nn.Sequential(nn.Linear(dim_in, width), nn.ReLU(), *middle, nn.ReLU(),
                         nn.Linear(width, dim_out))


def d_nonsat(D, real, fake, g):
    return -logsigmoid(D(real)).mean() - logsigmoid(-D(fake)).mean()


def g_nonsat(D, fake, real):
    return -logsigmoid(D(fake)).mean()


def update(opt, loss):
    opt.zero_grad()
    loss.backward()
    opt.step()


def train(seed, g_width=32, D=None, d_loss=d_nonsat, g_loss=g_nonsat, g_lr=1e-3,
          d_lr=1e-3, n=256, d_steps=1, steps=6000):
    """The non-saturating game on the grid, a generator of width g_width; returns it."""
    G, D = mlp(Z, g_width, 2, seed), D or mlp(2, 128, 1, seed + 1)
    opt_g = torch.optim.Adam(G.parameters(), lr=g_lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=d_lr, betas=(0.5, 0.999))
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        for _ in range(d_steps):
            fake = G(torch.randn(n, Z, generator=g)).detach()
            update(opt_d, d_loss(D, GRID.sample(n, g), fake, g))
        real = GRID.sample(n, g)  # used only by losses that look ahead (unrolling)
        update(opt_g, g_loss(D, G(torch.randn(n, Z, generator=g)), real))
    return G


def score(G):
    with torch.no_grad():
        return audit(G(torch.randn(2500, Z, generator=torch.Generator().manual_seed(9))))


def cached(file, setups):
    """{name: settings for train, or a function of the seed giving them} on every seed, in
    a child process the first time; later calls read the cache, keyed on the code."""
    file = HERE.with_name(Path(file).name)  # every step sits next to this one
    parts = HERE, HERE.with_name("s01_acceptance.py"), file, *sorted(setups), SEEDS
    stem = "gi11-" + file.stem + "-" + fingerprint(*parts)
    if sys.argv[1:2] == ["--train"] and Path(sys.argv[0]).resolve() == file:
        make = {k: v if callable(v) else (lambda s, v=v: v) for k, v in setups.items()}
        rows = {k: [score(train(s, **f(s))) for s in SEEDS] for k, f in make.items()}
        atomic_json(rows, Path(sys.argv[2]) / f"{stem}.json")
        sys.exit()
    cache = cached_run(stem, [sys.executable, str(file), "--train", str(cache_dir())],
                       outputs=(".json",))
    return json.loads((cache / f"{stem}.json").read_text())


if __name__ == "__main__":
    for seed, (modes, quality) in zip(SEEDS, cached(__file__, {"small": {}})["small"],
                                      strict=True):
        print(f"seed {seed}: {modes:2d} of 25 modes, high-quality share {quality:.3f}")
