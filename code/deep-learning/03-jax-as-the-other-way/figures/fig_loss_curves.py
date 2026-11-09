"""Loss of the two ports at each step, and the gap between their weights."""
import csv
import os
import sys
from pathlib import Path

os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "exercises"))
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from two_ports import X, Y, gap, start, step_jax  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    p_jax = {k: jnp.array(v) for k, v in start(0).items()}
    p = {k: nn.Parameter(torch.from_numpy(v.copy())) for k, v in start(0).items()}
    opt = torch.optim.SGD(p.values(), lr=0.2)
    rng = np.random.default_rng(100)
    with (OUT / "loss_curves.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["step", "jax", "torch", "gap"])
        for s in range(1, 2001):
            i = rng.integers(0, len(X), 64)
            p_jax, v = step_jax(p_jax, X[i], Y[i], 0.2)
            logits = torch.relu(torch.from_numpy(X[i]) @ p["w1"] + p["b1"]) @ p["w2"] + p["b2"]
            loss = nn.functional.cross_entropy(logits, torch.from_numpy(Y[i]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if s <= 20 or s % 20 == 0:
                g = gap({k: np.array(a) for k, a in p_jax.items()}, {k: a.detach().numpy() for k, a in p.items()})
                out.writerow([s, f"{float(v):.5f}", f"{loss.item():.5f}", f"{max(g, 1e-9):.3e}"])


if __name__ == "__main__":
    main()
