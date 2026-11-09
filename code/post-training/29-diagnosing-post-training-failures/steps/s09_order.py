from lab.fault_bench import PROBES, best_order, expected_time, kind_of, signatures
from lab.sft import cached

table = cached("lab.fault_bench:probe_table", seed=1)
sigs = signatures(table)  # each run's six flags
seconds = {p: sum(r["probes"][p]["seconds"] for r in table.values()) / len(table)
           for p in PROBES}
same = {}
for name, s in sigs.items():
    same.setdefault(tuple(s.values()), []).append(name)
print("runs the six probes cannot tell apart:",
      [g for g in same.values() if len({kind_of(n) for n in g}) > 1])
orders = {"as listed": PROBES, "cheapest first": tuple(sorted(PROBES, key=seconds.get)),
          "best": best_order(sigs, seconds)}
for label, order in orders.items():
    t = expected_time(order, sigs, seconds)
    print(f"{label:<15} {' > '.join(order)}")
    print(f"{'':<15} {t['mean']:.1f} s on average ({t['low']:.1f} to {t['high']:.1f}), right "
          f"kind {t['right']:.2f}")
