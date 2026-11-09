"""Data for the charts: the two Gaussian fits, information by lag, the bias of counting, and the ladder by order."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

from s05_two_fits import fit, p, x  # noqa: E402
from s09_lags import CORPUS, corpus_ids, mutual_information  # noqa: E402
from s11_in_sample import block_entropy  # noqa: E402
from s12_held_out import held_out_bits  # noqa: E402

(mf, sf, _), (mr, sr, _) = fit("forward", [0.5, 0.0]), fit("reverse", [0.5, 0.0])
with open(OUT / "fits.csv", "w") as f:
    f.write("x,p,forward,reverse\n")
    for i in range(0, x.size, 20):
        f.write(f"{x[i]:.3f},{p[i]:.5f},{norm.pdf(x[i], mf, sf):.5f},{norm.pdf(x[i], mr, sr):.5f}\n")

ids, _, vocab = corpus_ids()
k = len(vocab)
shuffled = np.random.default_rng(9).permutation(ids)
with open(OUT / "lags.csv", "w") as f:
    f.write("lag,mi,shuffled\n")
    for lag in list(range(1, 11)) + [12, 15, 20, 30, 40, 50, 60]:
        f.write(f"{lag},{mutual_information(ids[:-lag], ids[lag:], k):.5f},"
                f"{mutual_information(shuffled[:-lag], shuffled[lag:], k):.5f}\n")

rng = np.random.default_rng(10)
with open(OUT / "bias.csv", "w") as f:
    f.write("n,measured,predicted\n")
    for n in np.unique(np.logspace(2, 5, 13).astype(int)):
        values = [mutual_information(rng.integers(0, 26, n), rng.integers(0, 26, n), 26) for _ in range(20)]
        f.write(f"{n},{np.mean(values):.5f},{25 ** 2 / (2 * n * np.log(2)):.5f}\n")

full = CORPUS.read_text(encoding="utf8").lower()
train, test = full[:300_000], full[300_000:350_000]
blocks = [0.0] + [block_entropy(train, n) for n in range(1, 8)]
with open(OUT / "ladder.csv", "w") as f:
    f.write("back,in_sample,held_out\n")
    for back in range(7):
        held = held_out_bits(train, test, back, len(set(full)))
        f.write(f"{back},{blocks[back + 1] - blocks[back]:.4f},{held:.4f}\n")
print(f"forward {mf:.3f} {sf:.3f}  reverse {mr:.3f} {sr:.3f}")
