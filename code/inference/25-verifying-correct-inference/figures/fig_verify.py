"""Exact data for chapter 25's charts: each path's largest logit difference (from s02's captured
output), the power of the two-sample test against the draws for the bug of s05 at three prompts,
and the drift of s09 by position (from its captured output)."""
import contextlib
import io
import runpy
from pathlib import Path

import numpy as np
import torch
from lab.verify import power

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name


def table(name):
    """The rows of a captured output after its command and header lines."""
    return (HERE / "outputs" / name).read_text().splitlines()[2:]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = ["y,max"]
    for y, line in enumerate(table("s02_tolerance.txt")):
        rows.append(f"{y},{float(line[29:62].split()[0]):.3e}")
    (OUT / "tolerance.csv").write_text("\n".join(rows) + "\n")

    rows = ["start,half_mean,half_max,tanh_mean,tanh_max"]
    for line in table("s09_drift.txt")[:-1]:
        start = int(line[:3])
        values = [float(x) for x in line[8:].split()]
        rows.append(f"{start + 7.5},{values[0]:.2e},{values[1]:.2e},{values[2]:.2e},{values[3]:.2e}")
    (OUT / "drift.csv").write_text("\n".join(rows) + "\n")

    with contextlib.redirect_stdout(io.StringIO()):
        s = runpy.run_path(str(HERE / "steps" / "s05_chi2.py"), run_name="figure")
    spec = s["spec"]
    laws = []
    for k in (2, 0, 3):  # the bug's distance 0.20, 0.095 and 0.066
        ids = s["PROMPTS"][k]
        with torch.no_grad():
            p = spec.probabilities(s["target"](ids)[0, -1:], 1.0)[0]
            q = spec.probabilities(s["draft"](ids)[0, -1:], 1.0)[0]
        kept = torch.minimum(p, q)
        laws.append((p.numpy(), (kept + (1 - kept.sum()) * p).numpy()))
    rows = ["n,a,b,c"]
    for n in np.unique(np.round(np.logspace(np.log10(50), np.log10(20_000), 40)).astype(int)):
        rows.append(f"{n}," + ",".join(f"{power(p, b, int(n), alpha=0.01):.4f}" for p, b in laws))
    (OUT / "power.csv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
