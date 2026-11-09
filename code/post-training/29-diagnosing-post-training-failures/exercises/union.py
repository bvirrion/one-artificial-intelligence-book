"""Exercise 8: when no row of the table matches a run's flags, look for two rows of different kinds whose union is
the flags."""
from itertools import combinations

from lab.fault_bench import PROBES, flag, kind_of, signatures
from lab.sft import cached

table = cached("lab.fault_bench:probe_table", seed=1)
sigs = signatures(table)
pairs = cached("lab.fault_bench:pair_trial", seed=1, names=("D1+T2", "R1+T1", "R2+O1"))
for name, run in pairs.items():
    flags = {p: flag(p, run["probes"][p]) for p in PROBES}
    single = [n for n, s in sigs.items() if s == flags]
    double = [f"{a}+{b}" for a, b in combinations(sigs, 2) if kind_of(a) != kind_of(b)
              and "none" not in (kind_of(a), kind_of(b))
              and all((sigs[a][p] or sigs[b][p]) == flags[p] for p in PROBES)]
    print(f"{name}: single rows {single or 'none'}; pairs of rows {double or 'none'}")
