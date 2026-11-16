import sys
from pathlib import Path

import torch
from lab.denoisers import MLPDenoiser
from lab.flowmatch import fm_loss, ode_sample
from lab.genmetrics import sliced_wasserstein
from lab.runcache import ROOT, atomic_save, cache_dir, cached_run, fingerprint
from lab.toy2d import mixture, modes_covered

RING = mixture("ring8")
LAB = [ROOT / "code/lab" / f for f in ("denoisers.py", "flowmatch.py", "toy2d.py")]


def fit(name, here, batches, steps=3000, width=128):
    """A velocity network trained by flow matching on (data, noise) = batches(g), once."""
    model = MLPDenoiser(2, width=width, depth=3)
    stem = f"gi16-{name}-" + fingerprint(*LAB, f"{steps} {width}")
    if sys.argv[1:3] == ["--train", name]:
        opt, g = torch.optim.Adam(model.parameters(), 1e-3), torch.Generator().manual_seed(0)
        for _ in range(steps):
            x0, noise = batches(g)
            loss = fm_loss(model, x0, g, noise=noise)
            opt.zero_grad()
            loss.backward()
            opt.step()
        atomic_save(model.state_dict(), Path(sys.argv[3]) / f"{stem}.pt")
        sys.exit()
    command = [sys.executable, str(here), "--train", name, str(cache_dir())]
    path = cached_run(stem, command, (".pt",)) / f"{stem}.pt"
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval()


def flow():
    """Chapter 15's flow: data and noise drawn independently."""
    return fit("flow", Path(__file__),
               lambda g: (RING.sample(512, g), torch.randn(512, 2, generator=g)))


def quality(x):
    sw = sliced_wasserstein(x, RING.sample(20000, torch.Generator().manual_seed(99)),
                            torch.Generator().manual_seed(7))
    r = modes_covered(x, RING)
    return f"SW {sw:.3f}, {r['modes']} modes, on a cluster {r['quality']:.3f}"


if __name__ == "__main__":
    model = flow()
    for steps in (1, 2, 4, 100):
        x = ode_sample(model, (20000, 2), torch.Generator().manual_seed(1), steps)
        print(f"{steps:3d} Euler steps: {quality(x)}")
    print("true samples:   ", quality(RING.sample(20000, torch.Generator().manual_seed(2))))
