"""Exercise 7: the spread actor delays each request by up to `jitter` seconds; the size of the largest group of its
accounts that timing links find, with one-second windows and with ten-second windows."""
import dataclasses

import lab.abuse as ab
from common import setup

for jitter in (0.0, 1.0, 3.0, 10.0, 60.0):
    actor = dataclasses.replace(ab.ACTORS[3], jitter=jitter)
    tr, sig, flag = setup(actors=(actor,))
    own = tr.owner()
    out = []
    for window in (1.0, 10.0):
        group = ab.link_accounts(tr, sig["junk"], use=("timing",), window=window)
        sizes = {}
        for a, g in group.items():
            sizes.setdefault(g, []).append(a)
        mine = max(sum(own[a] == 0 for a in m) for m in sizes.values())
        honest = sum(own[a] < 0 for m in sizes.values() if len(m) > 1 for a in m)
        out.append(f"window {window:>4.0f} s: largest actor group {mine:>2}, honest linked {honest:>3}")
    print(f"jitter {jitter:>4.0f} s: " + ";  ".join(out))
