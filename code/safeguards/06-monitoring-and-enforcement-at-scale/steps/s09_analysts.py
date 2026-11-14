import lab.abuse as ab
import numpy as np

tr = ab.traffic()  # the traffic of s01
rows = ab.clusters_by_text(tr)  # one per distinct text: (text, requests, distinct accounts)
sizes = np.array([r[2] for r in rows])
print(f"{len(rows):,} clusters; accounts per cluster: median {int(np.median(sizes))},",
      f"one account only {int((sizes == 1).sum())}")
shown = ab.summaries(rows, k=10)  # analysts see a cluster only if k accounts or more sent it
share = sum(r[1] for r in shown) / len(tr)
print(f"k = 10: {len(shown)} clusters shown, {share:.3f} of requests")
for text, n, accounts in shown[:3]:
    print(f"  {n:>6} requests  {accounts:>5} accounts  {text}")
