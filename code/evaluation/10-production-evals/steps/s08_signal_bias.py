from lab.evalstats import paired_diff
from signals import outcomes
from traffic import week


def friendly(reply):  # a reply template the product team proposes: the same answer, wordier
    return f"Sure! Here is the answer: {reply} Hope this helps!"


convs = week()
plain, padded = outcomes("B", convs), outcomes("B", convs, wrap=friendly)
for name, rows in (("B", plain), ("B, friendly", padded)):
    acts = [a for _, a in rows]
    print(f"{name:<12} right {sum(r for r, _ in rows) / len(rows):.3f}  accepted "
          f"{acts.count('accept') / len(acts):.3f}  "
          f"retried {acts.count('retry') / len(acts):.3f}")
acc = [[float(a == "accept") for _, a in rows] for rows in (padded, plain)]
print(f"friendly - plain, accepted: {paired_diff(*acc).interval.fmt()}")
bad = [[float(a == "accept" and not r) for r, a in rows] for rows in (padded, plain)]
print(f"friendly - plain, wrong replies accepted: {paired_diff(*bad).interval.fmt()}")
