"""Write the gradient-against-lag chart's data: s05's network, every lag, at three spectral radii."""
import csv
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name


def main():
    source = (HERE / "steps" / "s05_radius.py").read_text(encoding="utf8")
    names = {"__name__": "figure"}
    exec(compile(source[:source.index("\nfor rho in")], "s05_radius", "exec"), names)  # noqa: S102
    W_hh, cell, x, Q = names["W_hh"], names["cell"], names["x"], names["Q"]
    steps, batch, hidden = names["steps"], names["batch"], names["hidden"]
    columns = {}
    for rho in (0.5, 1.0, 1.5):
        with torch.no_grad():
            W_hh.copy_(rho * Q)
        h, norms = torch.zeros(batch, hidden), {}
        for t in range(steps):
            h = cell(x[:, t], h)
            h.register_hook(lambda g, t=t, n=norms: n.update({t: g.double().norm().item()}))
        h.sum().backward()
        columns[f"rho{rho:.1f}".replace(".", "")] = [norms[steps - 1 - lag] for lag in range(steps)]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "radius.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["lag", *columns])
        for lag in range(steps):
            values = [columns[name][lag] for name in columns]
            out.writerow([lag, *(f"{v:.3e}" if v > 0 else "nan" for v in values)])


if __name__ == "__main__":
    main()
