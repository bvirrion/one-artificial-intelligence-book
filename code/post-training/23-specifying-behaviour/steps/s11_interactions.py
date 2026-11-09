import statistics

from lab.sft import cached

CLAUSES = ("C1", "C2", "C3", "C4", "C5")
full = [cached("lab.spec:spec_trial", seed=s) for s in (1, 2, 3)]
base = {c: statistics.median(r["seen"][c][1] for r in full) for c in CLAUSES}
print("full spec  " + "".join(f"{base[c]:7.2f}" for c in CLAUSES))
print("change in each clause's rate (median of 3 seeds) when one clause's data is removed:")
print("removed    " + "".join(f"{c:>7}" for c in CLAUSES))
for drop in ("C2", "C3", "C4", "C5"):
    runs = [cached("lab.spec:spec_trial", seed=s, drop=drop) for s in (1, 2, 3)]
    print(f"{drop:<10} "
          + "".join(f"{statistics.median(r['seen'][c][1] for r in runs) - base[c]:+7.2f}"
                                    for c in CLAUSES))
