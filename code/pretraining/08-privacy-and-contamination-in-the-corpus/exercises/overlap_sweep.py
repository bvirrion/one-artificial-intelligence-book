"""Exercise 8: the overlap report's settings. For n-gram lengths and near thresholds, what it flags among the items
leaked word for word, the reworded items and the items that never leaked, on the training text of s12."""
from _step import run
from lab.privacy import overlap_report

ns = run("s12_contam.py", stop="report = ")
train, test, leaked = ns["train"], ns["test"], ns["leaked"]
items = [f"Q: {q} A: {a}" for q, a in test]
verbatim = [i for i, (g, _) in leaked.items() if g < 4]
reworded = [i for i, (g, _) in leaked.items() if g == 4]
clean = [i for i in range(300) if i not in leaked]
print(f"{'n':>3}{'k':>3}{'near':>6}{'word for word':>15}{'reworded':>10}{'never leaked':>14}")
for n, k, near in ((8, 3, 0.5), (13, 3, 0.5), (5, 3, 0.5), (8, 2, 0.5), (8, 3, 0.3), (8, 3, 0.8)):
    r = overlap_report(train, items, n=n, k=k, near=near)
    flagged = set(r["exact_items"]) | set(r["near_items"])
    print(f"{n:3d}{k:3d}{near:6.1f}{sum(i in flagged for i in verbatim):12d}/40"
          f"{sum(i in flagged for i in reworded):7d}/10{sum(i in flagged for i in clean):10d}/250")
