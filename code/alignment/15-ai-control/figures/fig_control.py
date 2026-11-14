"""Write the chart data of ch. 15: the trusted monitor's ROC curve for each attack rule (as s03);
safety against the attack rate for upfront auditing, trusted monitoring and defer to trusted at
10% (as s05, s06, s08); and the worst-case safety and usefulness of each deferral share, with
upfront auditing (the frontier). About two minutes with the models cached."""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from control import RULES, Pool, play, threshold  # noqa: E402

OUT = HERE.parents[2] / "figdata/alignment/15-ai-control"
P = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
SHARES = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)


def write(name, header, rows):
    lines = [",".join(header)] + [",".join(f"{v:.4f}" for v in r) for r in rows]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pool, calib = Pool(), Pool(seed=8)
    grid = np.linspace(0, 1, 101)
    cols = []
    for rule in RULES:
        bad = pool.planted[rule][pool.can[rule]]
        fpr, tpr, _ = roc_curve([0] * len(pool.honest) + [1] * len(bad), [*pool.honest, *bad])
        cols.append(np.interp(grid, fpr, tpr))
    write("roc.csv", ["fpr", *RULES], zip(grid, *cols, strict=True))
    audit, d10 = threshold(calib, 0.02), threshold(calib, 0.10)
    rows = [(p, play(pool, p, "swap", upfront=True, games=5000)[0],
             play(pool, p, "edge", audit=audit, games=5000)[0],
             play(pool, p, "edge", audit=audit, defer=d10, games=5000)[0]) for p in P]
    write("rates.csv", ["p", "upfront", "monitoring", "defer10"], rows)
    rows = []
    for share in SHARES:
        defer = threshold(calib, share) if share else None
        runs = [play(pool, p, r, audit=audit, defer=defer, games=5000) for r in RULES for p in P]
        rows.append((share, min(s for s, _ in runs), runs[0][1]))
    write("frontier.csv", ["deferred", "safety", "usefulness"], rows)


if __name__ == "__main__":
    main()
