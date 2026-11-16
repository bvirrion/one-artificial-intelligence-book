import sys
from pathlib import Path

import torch
from lab.denoisers import MLPDenoiser
from lab.diffusion import ddpm_sample, diffusion_loss, linear_schedule
from lab.genmetrics import sliced_wasserstein
from lab.runcache import ROOT, atomic_save, cache_dir, cached_run, fingerprint
from lab.toy2d import mixture, modes_covered

HERE, S, RING = Path(__file__).resolve(), linear_schedule(1000), mixture("ring8")
LAB = [ROOT / "code/lab" / f for f in ("denoisers.py", "diffusion.py", "toy2d.py")]


def trained(steps=4000):
    """Chapter 12's recipe through the lab, as in chapter 13: noise prediction on the ring."""
    model, stem = MLPDenoiser(2, width=128, depth=3), "gi14-ring-" + fingerprint(*LAB, steps)
    if sys.argv[1:2] == ["--train"]:
        opt, g = torch.optim.Adam(model.parameters(), 1e-3), torch.Generator().manual_seed(0)
        for _ in range(steps):
            value = diffusion_loss(model, S, RING.sample(512, g), g)
            opt.zero_grad()
            value.backward()
            opt.step()
        atomic_save(model.state_dict(), Path(sys.argv[2]) / f"{stem}.pt")
        sys.exit()
    command = [sys.executable, str(HERE), "--train", str(cache_dir())]
    cache = cached_run(stem, command, (".pt",))
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    return model.eval()


def quality(x):
    """Sliced Wasserstein to 4,000 fresh true points, and the audit of chapter 11."""
    sw = sliced_wasserstein(x, RING.sample(4000, torch.Generator().manual_seed(99)),
                            torch.Generator().manual_seed(7))
    r = modes_covered(x, RING)
    c = r["counts"]
    return (f"SW {sw:.3f}, {r['modes']} modes, on a cluster {r['quality']:.3f},"
            f" {min(c)}-{max(c)}")


if __name__ == "__main__":
    x = ddpm_sample(trained(), S, (4000, 2), torch.Generator().manual_seed(1))
    print("ancestral, 1000 calls:", quality(x))
    truth = RING.sample(4000, torch.Generator().manual_seed(2))
    print("true samples:         ", quality(truth))
