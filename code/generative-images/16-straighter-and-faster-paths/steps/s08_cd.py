import copy
import sys
from pathlib import Path

import torch
from lab.denoisers import MLPDenoiser
from lab.runcache import atomic_save, cache_dir, cached_run, fingerprint
from s01_one_step import LAB, RING, flow, quality

GRID = torch.linspace(0, 1, 21)  # 20 intervals; t = 0 is the data


def jump(model, x, t):
    """The consistency function f(x, t) = x - t F(x, t): exactly x at t = 0."""
    return x - t[:, None] * model(x, t)


def consistency(name, here, earlier, init=None, target="ema", steps=3000):
    """Train jump(x_t, t) to agree with jump(earlier(x0, noise, x_t, t, s), s) at the grid
    point s before t. The target network is an average of past weights ("ema"), the
    current weights without gradient ("copy"), or the student itself ("live")."""
    model = MLPDenoiser(2, width=128, depth=3)
    stem = f"gi16-{name}-" + fingerprint(*LAB, f"{steps} {target} {init is None}")
    if sys.argv[1:3] == ["--train", name]:
        if init is not None:
            model.load_state_dict(init.state_dict())
        held, g = copy.deepcopy(model), torch.Generator().manual_seed(0)
        opt = torch.optim.Adam(model.parameters(), 3e-4)
        for _ in range(steps):
            x0, noise = RING.sample(512, g), torch.randn(512, 2, generator=g)
            n = torch.randint(20, (512,), generator=g)
            s, t = GRID[n], GRID[n + 1]
            xt = (1 - t[:, None]) * x0 + t[:, None] * noise
            net = model if target == "live" else held
            with torch.set_grad_enabled(target == "live"):  # the staged slip of s10
                goal = jump(net, earlier(x0, noise, xt, t, s), s)
            loss = ((jump(model, xt, t) - goal) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                for p, q in zip(held.parameters(), model.parameters(), strict=True):
                    p.lerp_(q, 0.05 if target == "ema" else 1.0)  # decay 0.95 or 0
        atomic_save(model.state_dict(), Path(sys.argv[3]) / f"{stem}.pt")
        sys.exit()
    command = [sys.executable, str(here), "--train", name, str(cache_dir())]
    path = cached_run(stem, command, (".pt",)) / f"{stem}.pt"
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval()


def cd():
    """Consistency distillation: the earlier point is one Euler step of the flow."""
    teacher = flow()

    def earlier(x0, noise, xt, t, s):
        return xt + (s - t)[:, None] * teacher(xt, t)
    return consistency("cd", Path(__file__), earlier, init=teacher)


def sample(model, noise, steps):
    """One jump from t = 1; for two, re-noise the result to t = 0.5 and jump again."""
    with torch.no_grad():
        x = jump(model, noise, torch.ones(len(noise)))
        if steps == 2:
            z = torch.randn(noise.shape, generator=torch.Generator().manual_seed(8))
            x = jump(model, 0.5 * x + 0.5 * z, torch.full((len(noise),), 0.5))
    return x


if __name__ == "__main__":
    model, noise = cd(), torch.randn(20000, 2, generator=torch.Generator().manual_seed(1))
    for steps in (1, 2):
        print(f"consistency distillation, {steps} step{'s' if steps > 1 else ' '}:"
              f" {quality(sample(model, noise, steps))}")
