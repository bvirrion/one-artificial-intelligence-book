"""Exercise 6: when the flags match no row of the table, name the kind of the nearest rows instead (the fewest
probes that disagree). Does that fix the two blind draws the triage could not name, and what does it say about
the runs with two faults?"""
from lab.fault_bench import PROBES, flag, kind_of, signatures
from lab.sft import cached

table = cached("lab.fault_bench:probe_table", seed=1)
sigs = signatures(table)


def nearest(flags):
    dist = {n: sum(s[p] != flags[p] for p in PROBES) for n, s in sigs.items()}
    best = min(dist.values())
    kinds = sorted({kind_of(n) for n, d in dist.items() if d == best})
    return best, kinds


blind = cached("lab.fault_bench:blind_trial", seed=7)
right = 0
for d in blind["draws"]:
    dist, kinds = nearest({p: flag(p, d["probes"][p]) for p in PROBES})
    ok = kinds == [kind_of(d["fault"])]
    right += ok
    print(f"draw {d['draw']} ({d['fault']}): {dist} flags off, nearest kinds {kinds} {'right' if ok else 'WRONG'}")
print(f"right on {right} of {len(blind['draws'])}")
pairs = cached("lab.fault_bench:pair_trial", seed=1, names=("D1+T2", "R1+T1", "R2+O1"))
for name, run in pairs.items():
    dist, kinds = nearest({p: flag(p, run["probes"][p]) for p in PROBES})
    print(f"{name}: {dist} flags off, nearest kinds {kinds}")
