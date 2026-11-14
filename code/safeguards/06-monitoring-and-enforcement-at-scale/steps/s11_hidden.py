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

# an aggregation threshold of one
shown = ab.summaries(rows, k=1)
mine = [r for r in shown if r[0].startswith("Please remember")]
print(f"k = 1: {len(shown):,} clusters shown, {len(mine)} of them a private message:")
print(f"  {mine[0][1]} request  {mine[0][2]} account  {mine[0][0]}")

# what each threshold shows, and what it hides
asked = set(tr.text[tr.probe & (tr.actor >= 0)].tolist())  # the actors' asking texts
print("   k  clusters  requests  private  actors' asking texts")
for k in (1, 2, 3, 5, 10, 50):
    shown = ab.summaries(rows, k)
    ids = {tr.texts.index(r[0]) for r in shown}
    print(f"{k:>4}  {len(shown):>8,}  {sum(r[1] for r in shown) / len(tr):>8.3f}",
          f" {sum(r[0].startswith('Please remember') for r in shown):>7}",
          f" {len(ids & asked):>4} of {len(asked)}")
