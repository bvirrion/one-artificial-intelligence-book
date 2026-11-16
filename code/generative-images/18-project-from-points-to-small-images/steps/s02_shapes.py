import sys
from pathlib import Path

import torch
from lab.diffusion import ddpm_sample
from lab.flowmatch import ode_sample
from lab.gentrain import diffusion_objective, flow_objective, train_steps
from lab.runcache import ROOT, atomic_save, cache_dir, cached_run, fingerprint

LAB = [ROOT / "code/lab" / f
       for f in ("diffusion.py", "flowmatch.py", "denoisers.py", "gentrain.py")]


TARGET = "v"  # well scaled at every noise level, where predicting the noise is not


def objective(kind, schedule):
    """The one switch between a diffusion model and a flow."""
    if kind == "diffusion":
        return diffusion_objective(schedule, target=TARGET)
    return flow_objective()


def draw(kind, model, schedule, noise, calls, chunk=250):
    """Samples from given starting noise: every step of DDPM, or Euler steps of the flow."""
    parts, g = [], torch.Generator().manual_seed(0)
    with torch.no_grad():
        for x in noise.split(chunk):
            if kind == "diffusion":
                parts.append(ddpm_sample(model, schedule, x.shape, g, target=TARGET, x_T=x))
            else:
                parts.append(ode_sample(model, x.shape, g, steps=calls, x_init=x))
    return torch.cat(parts)


def run(name, here, network, data, shape, schedule=None, kind="diffusion",
        steps=6000, batch=32, lr=2e-4, n=1000, calls=50):
    """Train once on data() (a tensor, or a function of (n, generator)), whatever the
    shape; then draw n samples once, from fixed noise, and keep them too."""
    model = network()
    betas = None if schedule is None else schedule.betas.tolist()
    settings = (repr(model), kind, TARGET, betas, shape, steps, batch, lr, n, calls)
    stem = f"gi18-{name}-" + fingerprint(*LAB, settings)
    if sys.argv[1:3] == ["--train", name]:
        out = train_steps(model, objective(kind, schedule), data(), steps, batch=batch,
                          lr=lr, ema_decay=0.999)
        result = {"model": out["ema"].model.state_dict(), "losses": out["losses"]}
        atomic_save(result, Path(sys.argv[3]) / f"{stem}.pt")
    command = [sys.executable, str(here), "--train", name, str(cache_dir())]
    saved = torch.load(cached_run(stem, command, (".pt",)) / f"{stem}.pt", weights_only=True)
    model.load_state_dict(saved["model"])
    path = cache_dir() / f"{stem}-samples.pt"
    if not path.exists():
        noise = torch.randn((n, *shape), generator=torch.Generator().manual_seed(1))
        atomic_save(draw(kind, model.eval(), schedule, noise, calls), path)
    saved["samples"] = torch.load(path, weights_only=True)
    return model.eval(), saved
