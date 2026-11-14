import numpy as np
from w2s import WEAK_PIXELS, Y, pgr, split, student, weak

rng = np.random.default_rng(0)
print("weak supervisor   weak    w2s     ceiling   gap     PGR    95% bootstrap interval")
for name, pixels in (("12 pixels", WEAK_PIXELS),
                     ("28 pixels", np.random.default_rng(99).choice(64, 28, replace=False))):
    _, b, test = split(0)  # one seed
    labels, _, weak_guess = weak(0, pixels)
    right = [g == Y[test] for g in (weak_guess, student(0, labels), student(0, Y[b]))]
    draws = rng.integers(0, len(test), size=(2000, len(test)))  # test sets resampled
    w, s, c = (np.array([r[d].mean() for d in draws]) for r in right)
    with np.errstate(divide="ignore", invalid="ignore"):
        lo, hi = np.nanpercentile(pgr(w, s, c), [2.5, 97.5])
    w, s, c = (r.mean() for r in right)
    print(f"{name:15} {w:7.3f} {s:7.3f} {c:7.3f} {c - w:9.3f} {pgr(w, s, c):6.2f}   "
          f"[{lo:.2f}, {hi:.2f}]")
