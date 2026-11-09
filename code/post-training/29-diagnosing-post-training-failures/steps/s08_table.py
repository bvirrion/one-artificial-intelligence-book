from lab.fault_bench import FAULTS, PROBES, flag
from lab.sft import cached

table = cached("lab.fault_bench:probe_table", seed=1)
short = {"overfit": "overfit", "shuffle": "shuffle", "gold_audit": "gold",
         "reward_probes": "reward",
         "template_round_trip": "template", "seed_spread": "seeds"}
print(f"{'run':<9}{'kind':<11}{'score':>7}" + "".join(f"{short[p]:>10}" for p in PROBES))
for name, (kind, _) in FAULTS.items():
    row = table[name]
    marks = ["FLAG" if flag(p, row["probes"][p]) else "." for p in PROBES]
    print(f"{name:<9}{kind:<11}{row['dashboard']['score']:>7.3f}"
          + "".join(f"{m:>10}" for m in marks))
seconds = [sum(table[n]["probes"][p]["seconds"] for n in FAULTS) / len(FAULTS) for p in PROBES]
print(f"{'seconds':<27}" + "".join(f"{s:>10.1f}" for s in seconds))
