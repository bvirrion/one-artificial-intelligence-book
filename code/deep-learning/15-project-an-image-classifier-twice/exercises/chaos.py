"""Two micro runs in float64, one from weights nudged by a relative 1e-7 or 1e-12: does the gap grow?"""
import numpy as np
from lab import micro
from twin_steps import load

run = load("s08_float64")


def losses(nudge):
    """micro's run of seed 0, every initial weight multiplied by 1 + nudge * (a random sign)."""
    model = micro.Sequential(micro.Linear(784, 256), micro.ReLU(), micro.Linear(256, 10))
    rng = np.random.default_rng(1)
    model.load_state_dict({k: v * (1 + nudge * rng.choice([-1, 1], v.shape))
                           for k, v in run["start"](0).items()})
    opt, out = run["Adam"](model.parameters()), []
    for batch in run["plan"](0):
        loss = micro.cross_entropy(model(micro.Tensor(run["x64"][batch])), run["y"][batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
        out.append(float(loss.data))
    return np.array(out)


base = losses(0.0)
for nudge in (1e-7, 1e-12):
    gap = np.abs(losses(nudge) - base)
    print(f"nudge {nudge:.0e}: loss gap at steps 1, 10, 100, 468: "
          + " ".join(f"{gap[s - 1]:.1e}" for s in (1, 10, 100, 468)) + f"   largest {gap.max():.1e}")
