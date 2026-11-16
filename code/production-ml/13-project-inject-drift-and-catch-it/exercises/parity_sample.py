"""The parity check against a slow dependency that defaults 1, 5 or 40 % of the reads, with
20, 100 or 400 orders a day recomputed: over 20 draws of the sample, how many of the fault's
40 days (two a draw) fire, and the share that differs, averaged."""
import faultkit as K
import numpy as np

start = K.START["slow_dependency"]
o = K.base.orders
print("share defaulted" + "".join(f"{c:>18s}" for c in ("20 a day", "100 a day", "400 a day")))
for share in (0.01, 0.05, 0.40):
    s, h, _, _ = K.replay(K.slow(o, start, share=share), o)
    row = []
    for n in (20, 100, 400):
        fired, seen = 0, []
        for seed in range(20):
            v = K.parity(s, h, n=n, seed=100 + seed)
            fired += int(K.RULES["parity"](v, None).loc[start:start + 1].sum())
            seen.append(v.loc[start:start + 1].mean())
        row.append(f"{fired} of 40 ({np.mean(seen):.1%})")
    print(f"  {share:13.0%}" + "".join(f"{c:>18s}" for c in row))
