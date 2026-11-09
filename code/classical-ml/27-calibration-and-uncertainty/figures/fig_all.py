"""Figure data for chapter 27: reliability before and after temperature, ECE under shift, rejection, noise."""
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "classical-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

from s04_temperature import fit_temperature, logits, reliability, softmax, splits, train  # noqa: E402


def save(name, rows, header, fmt="%.4f"):
    np.savetxt(OUT / name, rows, delimiter=",", header=header, comments="", fmt=fmt)


(Xa, ya), (Xv, yv), (Xt, yt) = splits()
model = train(Xa, ya)
T = fit_temperature(logits(model, Xv), yv)
for name, p in (("before", softmax(logits(model, Xt))), ("after", softmax(logits(model, Xt) / T))):
    rows = [((lo + hi) / 2, acc, c, n) for lo, hi, n, acc, c in reliability(p.max(1), p.argmax(1) == yt)]
    save(f"reliability_{name}.csv", np.array(rows), "mid,accuracy,confidence,count")

# ECE under shift: read from the captured output of s10, so the figure shows the printed numbers
text = (HERE / "outputs" / "s10_shift.txt").read_text(encoding="utf8")
rows = [[float(v) for v in line.split()] for line in text.splitlines() if re.match(r"\s+\d\.\d\s+0\.\d", line)]
save("ece_shift.csv", np.array(rows), "sd,accuracy,network,temperature,ensemble,ensembleT", fmt="%.3f")

# accuracy against coverage, clean and blurred, ranking by the temperature-scaled confidence
shifted = Xt + np.random.default_rng(1).normal(size=Xt.shape)
curves = []
for X in (Xt, shifted):
    p = softmax(logits(model, X) / T)
    order = np.argsort(-p.max(1))
    right = (p.argmax(1) == yt)[order]
    kept = np.arange(1, len(yt) + 1)
    curves.append(np.cumsum(right) / kept)
cover = np.arange(1, len(yt) + 1) / len(yt)
step = slice(19, None, 20)  # every twentieth row: 100 points per curve
save("coverage.csv", np.column_stack([cover[step], curves[0][step], curves[1][step]]), "coverage,clean,shifted")

# confidence on wine and on noise, as the network states it
noise = np.random.default_rng(2).normal(0, 3, Xt.shape)
edges = np.linspace(0.5, 1.0, 11)
hist = [np.histogram(softmax(logits(model, X)).max(1), edges)[0] / len(X) for X in (Xt, noise)]
save("confidence_hist.csv", np.column_stack([edges[:-1], hist[0], hist[1]]), "lo,wine,noise")
print(f"temperature {T:.2f}")
