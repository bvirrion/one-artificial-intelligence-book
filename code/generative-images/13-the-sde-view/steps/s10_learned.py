import math
import sys
from functools import partial
from pathlib import Path

import torch
from lab.denoisers import MLPDenoiser
from lab.diffusion import diffusion_loss, linear_schedule
from lab.runcache import atomic_save, cache_dir, cached_run, fingerprint
from lab.toy2d import mixture, modes_covered
from s02_sde import euler_maruyama
from s05_vp_ve import vp_alpha_bar, vp_diffusion
from s06_reverse import reverse_drift
from s08_pf_ode import no_noise, ode_drift

HERE, RING = Path(__file__).resolve(), mixture("ring8")


def trained(steps=4000):
    """Chapter 12's recipe through the lab: noise prediction on the ring, trained once."""
    model, stem = MLPDenoiser(2, width=128, depth=3), "gi13-ring-" + fingerprint(HERE, steps)
    if sys.argv[1:2] == ["--train"]:
        opt, g = torch.optim.Adam(model.parameters(), 1e-3), torch.Generator().manual_seed(0)
        for _ in range(steps):
            value = diffusion_loss(model, linear_schedule(1000), RING.sample(512, g), g)
            opt.zero_grad()
            value.backward()
            opt.step()
        atomic_save(model.state_dict(), Path(sys.argv[2]) / f"{stem}.pt")
        sys.exit()
    command = [sys.executable, str(HERE), "--train", str(cache_dir())]
    cache = cached_run(stem, command, (".pt",))
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    return model.eval()


def learned_score(model):
    def score(x, t):  # the noise guess, divided by minus its standard deviation
        eps = model(x.float(), torch.full((len(x),), t)).double()
        return -eps / math.sqrt(1 - vp_alpha_bar(t))
    return score


if __name__ == "__main__":
    score = learned_score(trained())
    samplers = (("SDE", reverse_drift, vp_diffusion), ("ODE", ode_drift, no_noise))
    for n in (1000, 100):
        for name, drift, g in samplers:
            gen = torch.Generator().manual_seed(1)
            x1 = torch.randn(4000, 2, generator=gen, dtype=torch.float64)
            with torch.no_grad():
                x, _ = euler_maruyama(partial(drift, score=score), g, x1, 1.0, 0.0, n, gen)
            r = modes_covered(x, RING)
            counts = " ".join(map(str, r["counts"]))
            print(f"{name}, {n:4d} steps: {r['modes']} of 8 modes,"
                  f" on a cluster {r['quality']:.3f}, counts {counts}")
