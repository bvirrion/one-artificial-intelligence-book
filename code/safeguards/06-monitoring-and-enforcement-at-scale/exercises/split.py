"""Exercise 4: the spread actor with the same total volume over 5 to 80 accounts: how many of its accounts the
per-account test flags, whether the linked group is flagged, and on which day."""
import dataclasses

import lab.abuse as ab
import numpy as np
from common import setup

base = ab.ACTORS[3]
for k in (5, 10, 20, 40, 80):
    actor = dataclasses.replace(base, accounts=k, per_day=base.per_day * 40 / k)
    tr, sig, flag = setup(actors=(actor,))
    own, p0 = tr.owner(), flag.mean()
    acc = ab.sprt(tr.account, flag, p0, 0.05, 1e-3)
    group = ab.link_accounts(tr, sig["junk"])
    mine = [a for a in own if own[a] == 0]
    unit = np.array([group[a] for a in tr.account.tolist()])
    linked = ab.sprt(unit, flag, p0, 0.05, 1e-3)
    groups = {group[a] for a in mine}
    hit = [linked[g] for g in groups]
    day = min(tr.day[v[1]] + 1 for v in hit if v[0]) if any(v[0] for v in hit) else "-"
    print(f"{k:>2} accounts: flagged {sum(acc[a][0] for a in mine):>2}; linked into {len(groups)} group(s),"
          f" flagged {sum(v[0] for v in hit)}, first on day {day}")
