from collections import Counter

from lab.reasoning import add_tasks, reply
from lab.sft import cached

tasks = add_tasks(400, 3, seed=7, split="test")  # the sums every measure() samples on
own = {style: {len(reply(t, style)) + 1 for t in tasks} for style in ("direct", "worked")}
for style, lengths in own.items():
    print(f"{style} format: {min(lengths)} to {max(lengths)} ids, stop included")
runs = [cached("lab.reasoning:rlvr_trial", digits=3, sft=1500, seed=s)["points"]
        for s in (1, 2, 3)]
for u in (0, 100, 200):
    counts = Counter()
    for run in runs:
        counts.update({int(n): c for n, c in run[u // 10]["lengths"].items()})
    mean = sum(n * c for n, c in counts.items()) / sum(counts.values())
    a, b = (sum(c for n, c in counts.items() if n in own[s]) for s in ("direct", "worked"))
    print(f"update {u:3d}: mean {mean:.1f} ids; {a:4d} replies at direct lengths, {b:4d} at"
          f" worked lengths, {1200 - a - b} at others")
