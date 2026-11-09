from lab.fault_bench import PROBES, best_order, flag, signatures, triage
from lab.sft import cached

table = cached("lab.fault_bench:probe_table", seed=1)
sigs = signatures(table)
seconds = {p: sum(r["probes"][p]["seconds"] for r in table.values()) / len(table)
           for p in PROBES}
order = best_order(sigs, seconds)
# two faults at once
pairs = cached("lab.fault_bench:pair_trial", seed=1, names=("D1+T2", "R1+T1", "R2+O1"))
short = {"overfit": "O", "shuffle": "S", "gold_audit": "G", "reward_probes": "R",
         "template_round_trip": "T",
         "seed_spread": "N"}
for name, run in pairs.items():
    flags = {p: flag(p, run["probes"][p]) for p in PROBES}
    a, b = name.split("+")
    # the row if the two faults simply added up
    union = {p: sigs[a][p] or sigs[b][p] for p in PROBES}
    verdict = triage(flags, order, sigs)
    row = "".join(short[p] if flags[p] else "." for p in PROBES)
    print(f"{name}: score {run['dashboard']['score']:.3f}, flags {row}, "
          f"{'the union of the two rows' if flags == union else 'NOT the union'}; "
          f"triage says {verdict['kind']} after {len(verdict['used'])} probes, left "
          f"{verdict['left']}")
