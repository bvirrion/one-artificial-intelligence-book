"""Figure data for chapter 16: validation curves for three settings, and the timing table read from s12's output."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "classical-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

from s07_knobs import run  # noqa: E402


def curves():
    settings = {"base": {}, "lam10": {"lambda": 10.0}, "eta005": {"eta": 0.05}}
    columns = {name: run(**knobs)[0] for name, knobs in settings.items()}
    with open(OUT / "curves.csv", "w", encoding="utf8") as f:
        f.write("t," + ",".join(columns) + "\n")
        for t in range(300):
            f.write(f"{t + 1}," + ",".join(f"{columns[name][t]:.5f}" for name in columns) + "\n")


def timing():
    """The measured step's own printed table: the figure shows what the reader's output shows."""
    lines = (HERE / "outputs" / "s12_timing.txt").read_text(encoding="utf8").splitlines()[2:]
    rows = [line.split() for line in lines if line.strip()]
    with open(OUT / "timing.csv", "w", encoding="utf8") as f:
        f.write("rows,exact,hist\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]},{r[2]}\n")


if __name__ == "__main__":
    curves()
    timing()
    print(np.loadtxt(OUT / "curves.csv", delimiter=",", skiprows=1).shape)
