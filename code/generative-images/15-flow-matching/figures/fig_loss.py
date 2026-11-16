"""The mean training loss of every 250 steps for three widths, and the floor."""
import csv

from _common import OUT
from s04_cfm import trained
from s05_floor import batch, marginal_velocity

xt, t, v = batch(200000, 9)
floor = float(((v - marginal_velocity(xt, t)) ** 2).mean())
curves = {w: trained(width=w)[1] for w in (32, 128, 512)}
with open(OUT / "loss.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "w32", "w128", "w512", "floor"])
    for i in range(16):
        w.writerow([250 * i + 125] + [f"{curves[k][i]:.4f}" for k in (32, 128, 512)]
                   + [f"{floor:.4f}"])
print("written")
