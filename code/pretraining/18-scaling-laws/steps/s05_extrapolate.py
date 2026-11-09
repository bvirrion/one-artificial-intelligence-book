import sys

import numpy as np
from lab.corpus import load_corpus
from lab.scaling import GRIDS, run_point

sys.stdout.reconfigure(line_buffering=True)
SIZES = ("G1", "G3", "G4")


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


rows = grid("core")
lengths = sorted({r["tokens_seen"] for r in rows})
loss, params = by(rows, "name", "tokens_seen"), {r["name"]: r["parameters"] for r in rows}
fits = {size: line(lengths, [loss[size, n] for n in lengths]) for size in SIZES}
for size, (s, c, r2) in fits.items():
    print(f"{size}: L = {np.exp(c):.2f} D^{s:.4f}   exponent {-s:.4f}   R^2 {r2:.4f}")
corpus = load_corpus("base")
chars_per_token = len(corpus.tok.decode(corpus.val.tolist())) / len(corpus.val)
floor = 0.6 * chars_per_token * np.log(2)  # Shannon's lower estimate for English, 0.6 bits a character, in nats a token
print(f"{chars_per_token:.3f} characters a token; 0.6 bits a character is {floor:.3f} nats a token")
for size, (s, c, _) in fits.items():
    at = {n: np.exp(c) * n**s for n in (1e9, 1e12)}
    crossing = np.exp((np.log(floor) - c) / s)
    print(f"{size}: 10^9 tokens {at[1e9]:.3f}, 10^12 {at[1e12]:.3f}; under {floor:.3f} past {crossing:.1e} tokens")
