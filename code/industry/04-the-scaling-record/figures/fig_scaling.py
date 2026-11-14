"""Exact data for chapter 4's charts: Epoch AI's training compute estimates by date with two fitted
trends (all models; the 3 largest each year), tokens per parameter by date, and hardware
price-performance by date with its fit. Dates are decimal calendar years."""
import contextlib
import io
import runpy
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "industry" / HERE.name
# Where each label of the tokens chart sits from its point, so that no two labels or a label and the line overlap.
ANCHOR = {"Gopher": "east", "Chinchilla": "south east", "LLaMA-65B": "south", "Llama 3.1 405B": "south east",
          "DeepSeek-V3": "east"}


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="figure")


def calendar(d):
    return 1 + (date.fromisoformat(d).toordinal() - 1) / 365.2425


def fit(rows):
    t = [calendar(r["date"]) for r in rows]
    return np.polyfit(t, np.log10([float(r["compute"]) for r in rows]), 1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = step("s06_selection.py")
    top = {id(r) for r in s["subsets"]["3 largest each year"]}
    lines = ["t,compute,top"]
    for r in s["rows"]:
        lines.append(f"{calendar(r['date']):.3f},{float(r['compute']):.4g},{int(id(r) in top)}")
    (OUT / "compute.csv").write_text("\n".join(lines) + "\n")
    a, b = fit(s["rows"]), fit(s["subsets"]["3 largest each year"])
    lines = ["t,all,top"] + [f"{t},{10 ** np.polyval(a, t):.4g},{10 ** np.polyval(b, t):.4g}"
                             for t in (2010, 2027)]
    (OUT / "trend.csv").write_text("\n".join(lines) + "\n")
    rows = step("s07_tokens.py")["rows"]
    lines = ["t,ratio,model,anchor"]
    for r in rows:
        if r["tokens"]:
            ratio = float(r["tokens"]) / float(r["active"] or r["parameters"])
            lines.append(f"{calendar(r['date']):.3f},{ratio:.2f},{r['model']},{ANCHOR.get(r['model'], 'west')}")
    (OUT / "tokens.csv").write_text("\n".join(lines) + "\n")
    h = step("s08_hardware.py")
    years = [calendar(r["announced"]) for r in h["rows"]]
    c = np.polyfit(years, np.log10(h["per_dollar"]), 1)
    lines = ["t,gflops,card,fit,anchor"]
    for r, t, p in zip(h["rows"], years, h["per_dollar"], strict=True):
        where = "south" if p / 1e9 > 10 ** np.polyval(c, t) / 1e9 * 1.1 else "north west"
        where = "north" if r["card"] == "RTX 5090" else where
        lines.append(f"{t:.3f},{p / 1e9:.2f},{r['card']},{10 ** np.polyval(c, t) / 1e9:.2f},{where}")
    (OUT / "hardware.csv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
