import json
import sys
from pathlib import Path

import torch
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from s01_forward import RING, T
from s02_closed_form import ALPHA_BAR, q_sample
from s05_network import Denoiser

HERE = Path(__file__).resolve()


def target(x0, noise, k, kind):
    """What the network should output: the noise, the clean data, or v."""
    a = ALPHA_BAR[k].view(-1, 1)
    v = a.sqrt() * noise - (1 - a).sqrt() * x0
    return {"eps": noise, "x0": x0.double(), "v": v}[kind]


def loss(model, x0, g, kind="eps"):
    """The simple loss: a random step per example, squared error on the target."""
    k = torch.randint(1, T + 1, (len(x0),), generator=g)
    noise = torch.randn(x0.shape, generator=g, dtype=torch.float64)
    out = model(q_sample(x0, k, noise), k / T)
    return ((out - target(x0, noise, k, kind).float()) ** 2).sum(1).mean()


def trained(kind="eps", use_t=True, steps=4000, n=512):
    """A Denoiser trained on the ring for `steps` batches of n, once, in a child process;
    later calls load it from the cache."""
    model = Denoiser(use_t=use_t)
    names = ("s01_forward", "s02_closed_form", "s05_network")
    files = [HERE.with_name(f"{name}.py") for name in names]
    stem = "gi12-denoiser-" + fingerprint(HERE, *files, kind, use_t, steps, n)
    if sys.argv[1:2] == ["--train"]:
        opt, history = torch.optim.Adam(model.parameters(), 1e-3), []
        g = torch.Generator().manual_seed(0)
        for _ in range(steps):
            value = loss(model, RING.sample(n, g), g, kind)
            opt.zero_grad()
            value.backward()
            opt.step()
            history.append(value.item())
        atomic_save(model.state_dict(), Path(sys.argv[2]) / f"{stem}.pt")
        atomic_json(history, Path(sys.argv[2]) / f"{stem}.json")
        sys.exit()
    args = [sys.executable, str(HERE), "--train", str(cache_dir()), kind, str(use_t),
            str(steps), str(n)]
    cache = cached_run(stem, args)
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    model.history = json.loads((cache / f"{stem}.json").read_text())
    return model.eval()


def loss_by_step(model, bands=((1, 10), (11, 100), (101, 250), (251, 500), (501, 1000))):
    """The loss on 4,000 fresh points per band of steps, k uniform in the band."""
    g, out = torch.Generator().manual_seed(5), []
    for lo, hi in bands:
        x0, k = RING.sample(4000, g), torch.randint(lo, hi + 1, (4000,), generator=g)
        noise = torch.randn(4000, 2, generator=g, dtype=torch.float64)
        with torch.no_grad():
            err = model(q_sample(x0, k, noise), k / T) - noise.float()
        out.append(float((err ** 2).sum(1).mean()))
    return out


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    trained(sys.argv[3], sys.argv[4] == "True", int(sys.argv[5]), int(sys.argv[6]))
elif __name__ == "__main__":
    model = trained()
    h = model.history
    print("loss, mean of each 500 steps:", " ".join(f"{sum(h[i:i + 500]) / 500:.3f}"
                                                  for i in range(0, len(h), 500)))
    bands = "1-10 11-100 101-250 251-500 501-1000".split()
    for band, value in zip(bands, loss_by_step(model), strict=True):
        print(f"steps {band:>8s}: loss {value:.3f}")
