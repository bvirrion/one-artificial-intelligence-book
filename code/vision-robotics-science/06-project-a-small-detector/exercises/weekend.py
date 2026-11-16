"""Weekend problem: a sorting line that must not miss small parts. The interval of a slice of
about 40 objects, and the named result: the smallest slice at which a 10-point mAP drop is
detectable by the suite's paired interval, from the spread of the paired difference and
checked by simulation."""
import _load  # noqa: F401
import numpy as np
from lab.detection import mean_ap
from smalldet import CLASSES, detect, slice_ap, test_set, trained

test = test_set()
small = [s for s in test if s.slice["size"] == "small"]
found = detect(trained(), small)
rng = np.random.default_rng(0)
widths, counts = [], []
for _ in range(20):
    j = rng.choice(len(small), 12, replace=False)
    ap, (lo, hi) = slice_ap([found[k] for k in j], [small[k] for k in j], boots=200)
    widths.append(hi - lo)
    counts.append(sum(len(small[k].boxes) for k in j))
print(f"Part II: 12 small-object scenes ({np.median(counts):.0f} objects in the median):"
      f" interval width median {np.median(widths):.3f}, from {min(widths):.3f} to {max(widths):.3f}")

gts = [(s.boxes, s.labels) for s in small]
u = [np.random.default_rng(i).random(len(f[1])) for i, f in enumerate(found)]


def degraded(q):
    """The first detector with each detection dropped when its fixed uniform draw is below q."""
    return [(b[x >= q], s[x >= q], lab[x >= q]) for (b, s, lab), x in zip(found, u, strict=True)]


def score(f, idx):
    return mean_ap([f[i] for i in idx], [gts[i] for i in idx], CLASSES)[0]


every = np.arange(len(small))
base = score(found, every)
lo_q, hi_q = 0.0, 1.0
for _ in range(14):                                       # bisection: a drop of 0.10
    q = (lo_q + hi_q) / 2
    lo_q, hi_q = (q, hi_q) if base - score(degraded(q), every) < 0.10 else (lo_q, q)
worse = degraded(q)
print(f"Part V: drop {base - score(worse, every):.3f} with q = {q:.3f} on {len(small)} scenes")
boot = [score(worse, j) - score(found, j) for j in (rng.integers(0, len(small), len(small)) for _ in range(200))]
sd = np.std(boot)
need = len(small) * (1.96 * sd / 0.10) ** 2
print(f"  sd of the paired difference on all {len(small)} scenes {sd:.4f};"
      f" detectable from n = {len(small)} (1.96 sd / 0.10)^2 = {need:.0f} scenes")
for n in (int(need / 2), int(need), int(2 * need)):
    flagged = 0
    for _ in range(20):
        idx = rng.choice(len(small), n, replace=False)
        d = [score(worse, j) - score(found, j) for j in (rng.choice(idx, n) for _ in range(100))]
        flagged += int(np.percentile(d, 97.5) < 0)
    print(f"  {n:3d} scenes: flagged in {flagged} of 20 draws")
