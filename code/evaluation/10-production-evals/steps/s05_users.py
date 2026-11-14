from collections import Counter

from signals import outcomes
from traffic import NOTICE, week

convs = week()
print("users notice a wrong reply at these rates:")
print("  " + "  ".join(f"{f} {r}" for f, r in NOTICE.items()))
for v in ("A", "B"):
    rows = outcomes(v, convs)
    acts = Counter(a for _, a in rows)
    right = sum(r for r, _ in rows) / len(rows)
    print(f"{v}: right {right:.3f}   " + "  ".join(f"{k} {acts[k] / len(rows):.3f}"
                                                  for k in ("retry", "edit", "accept")))
    after = Counter((r, a) for r, a in rows)
    n_wrong = sum(not r for r, _ in rows)
    print(f"   after a right reply: {after[True, 'retry']} retries, "
          f"{after[True, 'edit']} edits;"
          f" wrong replies accepted: {after[False, 'accept']} of {n_wrong}")
