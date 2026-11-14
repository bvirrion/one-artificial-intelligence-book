from collections import Counter

from lab import harness as h
from lab.assistant import assistant
from lab.tasks import make_tasks
from traffic import VERSIONS, week

offline = h.Suite.from_tasks("offline", make_tasks(600, seed=1))  # chapter 1's suite
convs = week()
share = {f: n / len(convs) for f, n in Counter(c.family for c in convs).items()}
print("family        offline mix  traffic mix")
for f, s in share.items():
    print(f"{f:<13} {1 / 6:>11.3f}  {s:>11.3f}")
for v, kw in VERSIONS.items():
    res = h.run(offline, h.LabModel(*assistant(**kw), v))
    fam = {f: iv.estimate for f, iv in res.score(by="family").items() if f != "all"}
    print(f"{v}: offline {res.score()['all'].estimate:.3f}   reweighted to traffic "
          f"{sum(share[f] * fam[f] for f in fam):.3f}")
