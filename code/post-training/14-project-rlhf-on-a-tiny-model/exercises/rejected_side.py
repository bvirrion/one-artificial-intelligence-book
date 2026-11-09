"""Exercise: the same off-by-one on the other side. The rejected reply takes the next row's prompt, in every
batch; gold and held-out accuracy against the fixed pipeline, seeds 1-3."""
from faults import run_with, shifted
from lab import preference
from s05_dashboard import TOK, pipeline, policy_from, rm_from
from s12_table import gold

print("seed  gold: fixed, rejected late, chosen late    accuracy: fixed, rejected late, chosen late")
for seed in (1, 2, 3):
    runs = [pipeline(seed), run_with(seed, shifted("rejected"), "rejected-1.0"),
            run_with(seed, shifted("chosen"), "chosen-1.0")]
    golds = [gold(policy_from(r["loop"]["weights"]))[0] for r in runs]
    accs = [preference.pair_accuracy(rm_from(r["rm"]["weights"]), TOK, r["held"]) for r in runs]
    print(f"{seed:4d}  " + "  ".join(f"{g:.2f}" for g in golds) + "                       "
          + "  ".join(f"{a:.3f}" for a in accs))
