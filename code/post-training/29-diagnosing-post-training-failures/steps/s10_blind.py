from lab.fault_bench import PROBES, best_order, flag, kind_of, signatures, triage
from lab.sft import cached

table = cached("lab.fault_bench:probe_table", seed=1)
sigs = signatures(table)
seconds = {p: sum(r["probes"][p]["seconds"] for r in table.values()) / len(table)
           for p in PROBES}
order = best_order(sigs, seconds)  # fixed from seed 1's table before any draw is read
# ten faults drawn by a fresh registry, run seeds 50-59
blind = cached("lab.fault_bench:blind_trial", seed=7)
hits = 0
for d in blind["draws"]:
    flags = {p: flag(p, d["probes"][p]) for p in PROBES}
    verdict = triage(flags, order, sigs)
    # at the table's costs, the ones the order was chosen for
    spent = sum(seconds[p] for p in verdict["used"])
    truth = kind_of(d["fault"])  # read only now
    hits += verdict["kind"] == truth
    row = "".join("X" if flags[p] else "." for p in order)
    print(f"draw {d['draw']}: score {d['dashboard']['score']:6.3f}, flags {row}; "
          f"{len(verdict['used'])} probes, "
          f"{spent:4.1f} s; says {verdict['kind']:<9} was {d['fault']:<3} "
          f"{'right' if verdict['kind'] == truth else 'WRONG'}")
print(f"right kind on {hits} of {len(blind['draws'])}")
