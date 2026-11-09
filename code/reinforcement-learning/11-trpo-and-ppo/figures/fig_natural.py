"""Paths of the plain and the natural gradient in policy space, for two scales of theta_1, from s04's functions."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/reinforcement-learning" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
names = {}
text = (HERE / "steps/s04_natural.py").read_text(encoding="utf8")
exec(text[:text.index("\nprint(")], names)
for scale, tag in ((1.0, "s1"), (0.01, "s001")):
    for natural, kind in ((False, "plain"), (True, "natural")):
        _, path = names["climb"](scale, natural)
        rows = ["step,p0,p1"] + [f"{i},{p[0]:.4f},{p[1]:.4f}" for i, p in enumerate(path)]
        (OUT / f"path_{kind}_{tag}.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
