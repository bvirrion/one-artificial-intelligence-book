"""A two-atom distribution moved by r + gamma z and projected back onto the atoms, with s11's projection."""
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/reinforcement-learning" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
names = {}
exec((HERE / "steps/s11_categorical.py").read_text(encoding="utf8").split("\n\ndef learn(")[0], names)
atoms, project = names["ATOMS"], names["project"]
probs = torch.zeros(1, 51)
probs[0, 35], probs[0, 40] = 0.5, 0.5
out = project(probs, torch.tensor([0.3]), 0.9)[0]
lines = ["z,before,after"] + [f"{float(z):.1f},{float(b):.4f},{float(a):.4f}"
                              for z, b, a in zip(atoms, probs[0], out, strict=True) if b > 0 or a > 0]
(OUT / "projection.csv").write_text("\n".join(lines) + "\n", encoding="utf8")
moved = [0.3 + 0.9 * float(atoms[35]), 0.3 + 0.9 * float(atoms[40])]
print("moved to", [round(m, 2) for m in moved])
