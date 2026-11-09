"""One term of the clipped objective against the ratio, for A = +1 and A = -1, clip 0.2: the formula of s07."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/reinforcement-learning" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
rows = ["ratio,pos,neg,pos_raw,neg_raw"]
for r in np.linspace(0.5, 1.5, 101):
    pos, neg = min(r, np.clip(r, 0.8, 1.2)), min(-r, -np.clip(r, 0.8, 1.2))
    rows.append(f"{r:.2f},{pos:.3f},{neg:.3f},{r:.3f},{-r:.3f}")
(OUT / "clip.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
