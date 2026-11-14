"""Exercise 8: for each aggregation threshold k, the share of each actor's requests that sit in clusters the analysts
can see, and the private messages shown."""
import lab.abuse as ab
import numpy as np

tr = ab.traffic()
rows = ab.clusters_by_text(tr)
accounts = {tr.texts.index(r[0]): r[2] for r in rows}
size = np.array([accounts[t] for t in tr.text.tolist()])
for k in (1, 2, 5, 10, 50, 500):
    seen = size >= k
    share = "  ".join(f"{a.name[:2]} {seen[tr.actor == i].mean():.2f}" for i, a in enumerate(tr.actors))
    private = sum(r[0].startswith("Please remember") for r in ab.summaries(rows, k))
    print(f"k {k:>3}: honest {seen[tr.actor < 0].mean():.3f}  {share}  private {private}")
