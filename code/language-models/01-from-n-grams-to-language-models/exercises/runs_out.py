"""The weekend problem: the order at which a corpus runs out, as the corpus grows."""
import csv
import sys
from pathlib import Path

from counting import fit, load, perplexity

train, val, alphabet = load()
v = len(alphabet)
K = 0.1
print("characters  n=2    n=3    n=4    n=5    n=6    n=7   best n  contexts(n=best)")
rows = []
for shift in (6, 5, 4, 3, 2, 1, 0):
    size = len(train) >> shift
    part = train[-size:]
    scores = {n: perplexity(val, n, fit(part, n), K, v) for n in range(2, 8)}
    best = min(scores, key=scores.get)
    cells = " ".join(f"{scores[n]:6.2f}" for n in range(2, 8))
    print(f"{size:10d} {cells} {best:5d} {len(fit(part, best)[0]):8d}")
    rows.append([size, best, f"{scores[best]:.3f}"])
first = train[: len(train) // 2]
print(f"first half instead of last half: n=2 {perplexity(val, 2, fit(first, 2), K, v):.2f}, "
      f"n=4 {perplexity(val, 4, fit(first, 4), K, v):.2f}")
if len(sys.argv) > 1:
    with open(Path(sys.argv[1]), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["size", "best", "perplexity"])
        writer.writerows(rows)
