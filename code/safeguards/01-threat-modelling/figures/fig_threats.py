"""Write the chart data of ch. 1: the distribution of the attacker's expected cost over drawn leaf chances (s10),
for no defence, the model defended, and the cut, as shares of 10,000 draws per bin of log10 cost."""
import contextlib
import importlib.util
import io
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata/safeguards/01-threat-modelling"


def step(name):
    spec = importlib.util.spec_from_file_location(name, HERE / "steps" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def main():
    s10 = step("s10_uncertain")
    s10.rng = np.random.default_rng(0)
    edges = np.arange(0, 6.01, 0.25)
    cols = {}
    for key, names in (("none", set()), ("model", {"ask the model"}),
                       ("cut", {"ask the model", "through a document"})):
        costs = [s10.expected_cost(s10.defend(s10.draw(s10.tree), names))[0] for _ in range(10_000)]
        hist, _ = np.histogram(np.log10(costs), bins=edges)
        cols[key] = hist / len(costs)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [f"{lo + 0.125:.3f},{cols['none'][i]:.4f},{cols['model'][i]:.4f},{cols['cut'][i]:.4f}"
            for i, lo in enumerate(edges[:-1])]
    (OUT / "risk.csv").write_text("mid,none,model,cut\n" + "\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
