import lab.abuse as ab
import numpy as np

tr = ab.traffic()  # 10,000 honest accounts, four actors, 14 days: generated, seeded
h = tr.actor < 0  # hidden labels, for the prints: no detector reads tr.actor or tr.probe
print(f"{len(tr):,} requests from {len(np.unique(tr.account)):,} accounts,",
      f"{len(tr) / 14:,.0f} a day")
per = np.bincount(tr.account[h])
print("honest requests per account, median / 90th / 99th percentile / most:",
      " / ".join(str(int(v)) for v in np.percentile(per, [50, 90, 99, 100])))
asking = h & tr.probe
print(f"honest requests asking for the code: {asking.sum()},",
      f"from {len(np.unique(tr.account[asking]))} accounts")
for i, a in enumerate(tr.actors):
    m = tr.actor == i
    print(f"  {a.name:<16} accounts {a.accounts:>2}  requests {m.sum():>6,}",
          f" asking {tr.probe[m].sum():>4}")
