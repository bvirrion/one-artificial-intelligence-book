"""Share of the runs whose most likely arm is the best one, against pulls, with and without the bonus (s11)."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/reinforcement-learning" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
names = {}
exec((HERE / "steps/s11_entropy.py").read_text(encoding="utf8").split("\n\nprint(")[0], names)
rows = ["pulls,none,bonus"]
for pulls in (50, 100, 200, 300, 500, 750, 1000, 1500, 2000):
    names["PULLS"] = pulls  # the same seed replays the same pulls, so each row extends the one before
    shares = [np.mean(names["run"](bonus)[0].argmax(axis=1) == names["ARMS"] - 1) for bonus in (0.0, 0.05)]
    rows.append(f"{pulls},{shares[0]:.4f},{shares[1]:.4f}")
(OUT / "entropy.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
