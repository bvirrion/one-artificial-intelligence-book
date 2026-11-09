"""The weight (gamma lambda)^k that GAE gives the TD error k steps ahead, gamma 0.99."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/reinforcement-learning" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
rows = ["k,l50,l90,l95"]
for k in range(61):
    rows.append(f"{k}," + ",".join(f"{(0.99 * lam) ** k:.4f}" for lam in (0.5, 0.9, 0.95)))
(OUT / "weights.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
