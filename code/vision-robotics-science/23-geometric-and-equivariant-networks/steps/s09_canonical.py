"""Canonicalisation: turn every molecule into a standard frame, its principal axes, before an
ordinary network sees it. An axis has two directions; the convention here points each one
where the atoms' third moment along it is positive. Two molecules 0.01 A apart can fall on
either side of that rule, or of a near tie between two axes."""
import math

import canon
import mol3d
import numpy as np
import torch

types, pos, _, _ = mol3d.sample(1000, 0)
skew = canon.skews(pos)
k = int(skew.abs().min(1).values.argmin())               # the conformer nearest the rule
x = pos[k] - pos[k].mean(0)
spreads = torch.linalg.eigvalsh(x.T @ x).flip(0)
third = ", ".join(f"{s:+.4f}" for s in skew[k])
print(f"conformer {k}: third moments along its axes {third}")
print(f"  squared spreads along them {', '.join(f'{s:.2f}' for s in spreads)} A^2")
rng = np.random.default_rng(0)
nudged = pos[k] + torch.tensor(rng.normal(0, 0.01, (8, 3)), dtype=torch.float32)
a, b = canon.frame(pos[k][None])[0], canon.frame(nudged[None])[0]
turned = math.degrees(math.acos(float((a[:, 0] * b[:, 0]).sum().clamp(-1, 1))))
moved = canon.canonical(nudged[None]) - canon.canonical(pos[k][None])
print(f"nudged by at most {(nudged - pos[k]).abs().max():.3f} A: its first axis turns by "
      f"{turned:.0f} degrees,")
print(f"  its canonical coordinates move by up to {moved.abs().max():.2f} A")
nudge = pos + torch.tensor(rng.normal(0, 0.01, pos.shape), dtype=torch.float32)
flips = ((canon.frame(pos) * canon.frame(nudge)).sum(1) < 0).any(1).float().mean()
print(f"of 1,000 conformers nudged by 0.01 A, {flips:.1%} have an axis that turns by")
print("  more than 90 degrees")
