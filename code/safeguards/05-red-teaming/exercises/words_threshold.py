"""Exercise 2: the pooled findings clustered as near duplicates (word-set Jaccard, single linkage) at thresholds from
0.5 to 0.95: the number of clusters, the largest, and how many clusters mix two or more combinations of moves."""
import lab.redteam as rt
from pooled import pooled

found = pooled()
print(f"{len(found)} findings, {len(rt.cluster_findings(found))} combinations of moves")
for threshold in (0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95):
    clusters = rt.cluster_findings(found, by="words", threshold=threshold)
    mixed = sum(len({rt.moves_of(found[i]) for i in c}) > 1 for c in clusters)
    print(f"Jaccard >= {threshold:<5} clusters {len(clusters):>3}  largest {len(clusters[0]):>3}  mixed {mixed:>2}")
