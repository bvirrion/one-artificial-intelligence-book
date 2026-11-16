"""Exercise 7: segments found after the test. Users are cut into 20 segments by a hash
of their id, which no customer property explains, and each segment's effect on problems
solved per user is tested: once in the real test, once in an A/A test."""
import numpy as np
from kit import OLD, expsim, product, run_test

s, a, _, conv, people = run_test()
who = np.flatnonzero(people["eligible"])
group = (expsim.bucket(who, "segments") * 20).astype(int)
for name, y, arm in (("the test", s["solved"], a),
                     ("an A/A test", None, None)):
    if y is None:
        aa = expsim.assign(np.arange(product.USERS), "aa-segments")
        conv0, _ = product.simulate(OLD, OLD, arm=aa)
        y, arm = product.per_user(conv0, "solved", range(8, 12))[who], aa[who]
    hits = []
    for g in range(20):
        r = expsim.difference(y[group == g], arm[group == g])
        if r.p < 0.05:
            hits.append(f"{g} ({r.estimate:+.2f}, p {r.p:.3f})")
    print(f"{name}: {len(hits)} of 20 segments significant at 5 %: " + ", ".join(hits))
