import sys

import numpy as np
from lab.scaling import GRIDS, run_point

sys.stdout.reconfigure(line_buffering=True)
SIZES = ("G1", "G3", "G4")
ALL = ("G1", "G2", "G3", "G4", "G5")


def grid(*names):
    """The results of the named grids, each run trained once and read from the cache after that."""
    return [run_point(p) for name in names for p in GRIDS[name]]


def by(rows, *keys):
    """The held-out loss of each run, keyed by (size, tokens seen) or any other fields."""
    return {tuple(r["name"] if k == "name" else r[k] for k in keys): r["held_out"] for r in rows}




def line(x, y):
    """A straight line in log-log axes, log y = c + s log x, by least squares: s, c and R^2 in log space."""
    X, Y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    s, c = np.polyfit(X, Y, 1)
    return s, c, 1 - np.sum((Y - c - s * X) ** 2) / np.sum((Y - Y.mean()) ** 2)


rows = [r for r in grid("core", "extra") if r["point"]["seed"] == 1 and r["point"]["batch"] == 16]
lengths = sorted({r["tokens_seen"] for r in rows})
loss, params = by(rows, "name", "tokens_seen"), {r["name"]: r["parameters"] for r in rows}
inner = {r["name"]: r["non_embedding"] for r in rows}
print(f"{'tokens':>10s}{'in P, all parameters':>24s}{'in N, outside the embeddings':>32s}")
for n in lengths:
    sizes = [s for s in ALL if (s, n) in loss]
    a = -line([params[k] for k in sizes], [loss[k, n] for k in sizes])[0]
    b = -line([inner[k] for k in sizes], [loss[k, n] for k in sizes])[0]
    print(f"{n:>10,}{a:24.4f}{b:32.4f}")
s, _, _ = line(lengths, [loss["G4", n] for n in lengths])
PUBLISHED = {  # exponent in parameters, exponent in tokens, and what they were measured on
    "Kaplan et al. 2020, eqs. 1.1-1.2": (0.076, 0.095, "WebText2, 50,257-token BPE, 768 to 1.5e9 non-embedding"),
    "Hoffmann et al. 2022, eq. 10": (0.34, 0.28, "MassiveText, 7e7 to 1.6e10 parameters with embeddings"),
    "Hestness et al. 2017, word models": (None, 0.0656, "Billion Word, LSTMs on 10,000 words"),
    "this grid, G4 in D; G1-G5 in N": (b, -s, "our corpus, 528 tokens, 12,640 to 791,296 non-embedding"),
}
for who, (in_p, in_d, what) in PUBLISHED.items():
    print(f"{who:34s} {'-' if in_p is None else f'{in_p:.3f}':>6s} {in_d:6.3f}  {what}")
