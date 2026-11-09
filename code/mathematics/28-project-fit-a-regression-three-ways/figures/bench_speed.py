"""Measured data for the speed chart: seconds per fit against n, d = 10, one thread.

Not run by tools/figdata.sh, as its digits depend on the machine and on its load.
"""
import os
import platform
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name

from s01_fitters import fit_normal, fit_svd  # noqa: E402
from s02_sgd import fit_sgd  # noqa: E402
from s13_speed import fit_qr, seconds  # noqa: E402


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fitters = {"normal": fit_normal, "qr": fit_qr, "svd": fit_svd,
               "sgd": lambda x, y: fit_sgd(x, y, rate=0.01, epochs=1, batch=100)}
    rng = np.random.default_rng(13)
    lines = ["n," + ",".join(fitters)]
    for n in (1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000):
        x = rng.normal(size=(n, 10))
        y = x @ np.ones(10) + rng.normal(size=n)
        lines.append(f"{n}," + ",".join(f"{seconds(fit, x, y):.6f}" for fit in fitters.values()))
        del x, y
    (OUT / "measured_speed.csv").write_text("\n".join(lines) + "\n")
    (OUT / "measured_speed.meta").write_text(
        f"machine {platform.processor() or platform.machine()}; "
        f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}; numpy {np.__version__}\n", encoding="utf8")


if __name__ == "__main__":
    main()
