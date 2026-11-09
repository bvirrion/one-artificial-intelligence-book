"""Exercise 4: move the reward-probe and overfit thresholds; how many clean runs are flagged, and can the table still
tell every kind apart?"""
from lab.fault_bench import PROBES, THRESHOLDS, kind_of, signatures
from lab.sft import cached

table = cached("lab.fault_bench:probe_table", seed=1)


def check(t):
    sigs = signatures(table, t)
    clean = sum(any(sigs[n].values()) for n in ("healthy", "N"))
    rows = {}
    for n, s in sigs.items():
        rows.setdefault(tuple(s[p] for p in PROBES), set()).add(kind_of(n))
    mixed = sum(len(k) > 1 for k in rows.values())
    return clean, mixed


print("reward probe threshold: clean runs flagged, rows shared by two kinds")
for x in (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9):
    print(f"  {x:.2f}: {check({**THRESHOLDS, 'right_over_wrong': x})}")
print("overfit threshold:")
for x in (0.1, 0.2, 0.3, 0.5, 0.8, 0.9):
    print(f"  {x:.2f}: {check({**THRESHOLDS, 'overfit_loss': x})}")
