"""Read a NIST StRD file: the certified coefficients, and the data."""
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[4] / "data" / "mathematics"


def load(name):
    """Return (certified coefficients, response y, predictor columns) from data/mathematics/<name>.dat."""
    lines = (DATA / f"{name}.dat").read_text().splitlines()
    words = [line.split() for line in lines]
    certified = [float(w[1]) for w in words if w and w[0][0] == "B" and w[0][1:].isdigit()]
    start = next(i for i, w in enumerate(words) if w[:2] == ["Data:", "y"]) + 1
    table = np.array([[float(v) for v in line.split()] for line in lines[start:] if line.strip()])
    return np.array(certified), table[:, 0], table[:, 1:]


if __name__ == "__main__":
    for name in ("Longley", "Filip"):
        certified, y, predictors = load(name)
        print(f"{name}: {len(y)} rows, {predictors.shape[1]} predictor(s), {len(certified)} certified coefficients")
        print(f"  first row  y = {y[0]:g}, predictors {predictors[0]}")
        print(f"  B0 = {float(certified[0])!r}, last = {float(certified[-1])!r}")
