"""Chart data: the grid against tokens with each size's straight line, carried out to 10^13 tokens (s02, s03); the
grid against parameters at each length (s04); and one long run's curve against runs with their own cosine (s11).

It reads the captured outputs, so it reruns no training, and writes through lab.runlog.write_csv.
"""
import re
from pathlib import Path

import numpy as np
from lab.runlog import write_csv

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name


def lines(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()[1:]


def number(text):
    return float(text.replace(",", ""))


if __name__ == "__main__":
    head, *body = lines("s02_tokens")
    lengths = [number(v) for v in head.split()[2:]]
    grid = {row.split()[0]: [float(v) for v in row.split()[2:]] for row in body}
    write_csv(OUT / "grid.csv", tokens=lengths, **grid)
    fits = {m[1]: (float(m[2]), float(m[3])) for row in lines("s03_loglog")
            if (m := re.match(r"(G\d): L = ([\d.]+) D\^(-[\d.]+)", row))}
    far = np.logspace(5, 13, 33)
    write_csv(OUT / "lines.csv", tokens=far, **{k: a * far**s for k, (a, s) in fits.items()})
    head, *body = lines("s04_params")
    sizes = head.split()[1:6]
    params = dict(zip(("G1", "G2", "G3", "G4", "G5"), (48480, 110016, 171264, 442080, 934656), strict=True))
    for row in body:
        cells = [row[10 + 8 * i: 18 + 8 * i].strip() for i in range(5)]
        kept = [(params[s], float(c)) for s, c in zip(sizes, cells, strict=True) if c]
        write_csv(OUT / f"params_{number(row[:10]):.0f}.csv", parameters=[p for p, _ in kept],
                  loss=[v for _, v in kept])
    curve = {}
    for row in lines("s11_one_curve"):
        parts = row.split()
        if len(parts) in (3, 4) and parts[0].startswith("G") and parts[1][0].isdigit():
            own = float(parts[2]) if len(parts) == 4 else float("nan")
            curve.setdefault(parts[0], []).append((number(parts[1]), own, float(parts[-1])))
    for size, points in curve.items():
        write_csv(OUT / f"curve_{size}.csv", tokens=[p[0] for p in points], own=[p[1] for p in points],
                  longest=[p[2] for p in points])
