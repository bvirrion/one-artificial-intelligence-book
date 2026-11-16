import json
import sys
from pathlib import Path

import torch
from lab.denoisers import MLPDenoiser
from lab.flowmatch import sample_t
from lab.runcache import ROOT, atomic_save, cache_dir, cached_run, fingerprint
from lab.toy2d import mixture

HERE, RING = Path(__file__).resolve(), mixture("ring8")
LAB = [ROOT / "code/lab" / f for f in ("denoisers.py", "flowmatch.py", "toy2d.py")]
B0, B1 = 0.1, 20.0  # chapter 13's VP SDE, for the variance-preserving path


def cfm_loss(model, x0, g, path="linear", target="velocity", t_dist="uniform"):
    """Conditional flow matching: a time, a noise, the point on the path, and its velocity."""
    t, noise = sample_t(len(x0), g, t_dist), torch.randn(x0.shape, generator=g)
    tt = t[:, None]
    if path == "linear":
        xt, v = (1 - tt) * x0 + tt * noise, noise - x0
    else:  # x_t = sqrt(ab) x0 + sqrt(1 - ab) noise, and its derivative in t
        t = t.clamp(min=1e-3)  # the noise term's speed is infinite at t = 0
        tt = t[:, None]
        ab = torch.exp(-(B0 * tt + (B1 - B0) * tt ** 2 / 2))
        dab = -(B0 + (B1 - B0) * tt) * ab
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
        v = dab / (2 * ab.sqrt()) * x0 - dab / (2 * (1 - ab).sqrt()) * noise
    goal = v if target == "velocity" else x0  # the staged slip: the end point instead
    return ((model(xt, t) - goal) ** 2).mean()


def trained(steps=4000, width=128, **settings):
    """The velocity network for these settings, trained once in a child and cached, with the
    mean training loss of every 250 steps."""
    model = MLPDenoiser(2, width=width, depth=3)
    key = json.dumps({"steps": steps, "width": width, **settings}, sort_keys=True)
    stem = "gi15-ring-" + fingerprint(*LAB, key)
    if sys.argv[1:2] == ["--train"]:
        opt, g, losses = torch.optim.Adam(model.parameters(), 1e-3), torch.Generator(), []
        g.manual_seed(0)
        for _ in range(steps):
            value = cfm_loss(model, RING.sample(512, g), g, **settings)
            opt.zero_grad()
            value.backward()
            opt.step()
            losses.append(float(value.detach()))
        windows = [sum(losses[i:i + 250]) / 250 for i in range(0, steps, 250)]
        atomic_save({"model": model.state_dict(), "losses": windows},
                    Path(sys.argv[2]) / f"{stem}.pt")
        sys.exit()
    command = [sys.executable, str(HERE), "--train", str(cache_dir()), key]
    state = torch.load(cached_run(stem, command, (".pt",)) / f"{stem}.pt", weights_only=True)
    model.load_state_dict(state["model"])
    return model.eval(), state["losses"]


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    trained(**json.loads(sys.argv[3]))
elif __name__ == "__main__":
    model, losses = trained()
    for i in (0, 1, 3, 7, 15):
        print(f"steps {250 * i + 1:4d}-{250 * (i + 1)}: mean loss {losses[i]:.4f}")
