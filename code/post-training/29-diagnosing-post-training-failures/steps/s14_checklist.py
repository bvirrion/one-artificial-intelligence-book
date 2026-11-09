from lab.fault_bench import PROBES, best_order, kind_of, signatures
from lab.sft import cached

QUESTION = {"reward_probes": "Does the reward model rank a right sum above a wrong one, alone "
                             "and in a batch?",
            "template_round_trip": "Does serving render, stop and decode as training did?",
            "seed_spread": "Is the served score below the healthy seeds, less two standard "
                           "errors?",
            "gold_audit": "Do the labels agree with gold, is the data varied, do reward and "
                          "gold move together?",
            "shuffle": "Is the reward model above a fit to shuffled labels?",
            "overfit": "Can the recipe fit one batch of its own data?"}
table = cached("lab.fault_bench:probe_table", seed=1)
sigs = signatures(table)
seconds = {p: sum(r["probes"][p]["seconds"] for r in table.values()) / len(table)
           for p in PROBES}
print("WHEN THE SERVED SCORE DROPS: run in this order, stop when one kind is left")
for i, p in enumerate(best_order(sigs, seconds), start=1):
    kinds = sorted({kind_of(n) for n, s in sigs.items() if s[p]})
    print(f"{i}. {QUESTION[p]}  ({seconds[p]:.1f} s)")
    print(f"   a flag here was seen with: {', '.join(kinds)}")
print("No run of the table matches the flags: suspect two faults; find two rows whose union "
      "is the flags.")
print("Every probe passes: compare with the seeds' spread before calling it a regression.")
