"""Exercise 4: what 58 test items can say. The accuracies a single wine run can take, how
many items the two methods ever disagree on, and how often one seed each gives a tie."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from flips import cells, claim, pool  # noqa: E402

_, _, _, lr = claim("wine")
a, b = cells("wine", "A")[lr["A"]][1], cells("wine", "B")[lr["B"]][1]
print(f"{pool('wine')} test items: one item is {100 / pool('wine'):.2f} points")
for m, t in (("A", a), ("B", b)):
    wrong = Counter(int(x) for x in (len(t[0]) - t.sum(1)).tolist())
    print(f"{m}: items wrong per seed over 20 seeds: {dict(sorted(wrong.items()))}")
hard = ((a.mean(0) < 1) | (b.mean(0) < 1)).sum().item()
print(f"items that any seed of either method gets wrong: {hard}")
same = sum(int(a[i].sum()) == int(b[j].sum()) for i in range(20) for j in range(20))
print(f"pairs of one seed each with the same score: {same} of 400")
