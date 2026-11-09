"""Exact data for chapter 24's charts, from the steps' own functions: cost a million output
tokens against utilisation for both GPUs, the sensitivity of step 10, cost by GPU at bounds on
the time a token, and the blended price against the share of input tokens."""
import contextlib
import io
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="figure")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = step("s10_sensitivity.py")
    a100, h100 = s["gpus"]().values()
    full = {g["name"]: s["cost_per_million"](g, s["largest_batch"](g, 1000, 0.05), 1000)[0]
            for g in (a100, h100)}
    rows = ["u,a100,h100"]
    for u in np.arange(0.05, 1.0001, 0.05):
        rows.append(f"{u:.2f},{full[a100['name']] / u:.4f},{full[h100['name']] / u:.4f}")
    (OUT / "utilisation.csv").write_text("\n".join(rows) + "\n")
    base = s["cost"]()
    rows = ["input,low,high,y"]
    for y, (k, (lo, hi)) in enumerate(sorted(s["RANGES"].items(), key=lambda kv: -abs(
            s["cost"](**{kv[0]: kv[1][1]}) - s["cost"](**{kv[0]: kv[1][0]})))):
        rows.append(f"{k},{s['cost'](**{k: lo}) - base:.4f},{s['cost'](**{k: hi}) - base:.4f},{y}")
    (OUT / "tornado.csv").write_text("\n".join(rows) + "\n")
    rows = ["tpot,a100,h100"]
    for ms in (10, 15, 20, 30, 50, 75, 100):
        costs = [s["cost_per_million"](g, s["largest_batch"](g, 1000, ms / 1000), 1000)[0]
                 for g in (a100, h100)]
        rows.append(f"{ms},{costs[0]:.4f},{costs[1]:.4f}")
    (OUT / "hardware.csv").write_text("\n".join(rows) + "\n")
    b = step("s09_blended.py")
    rows = ["share,blended"] + [f"{x:.2f},{b['blended'](x, 1 - x):.4f}"
                                for x in np.arange(0, 1.0001, 0.05)]
    (OUT / "blended.csv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
