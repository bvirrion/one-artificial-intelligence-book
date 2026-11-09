"""Exercise: the misaligned chosen side in a share of the batches only. Gold on the 400 acceptance prompts
and the reward model's held-out accuracy, seeds 1-3."""
from faults import run_with, shifted
from lab import preference
from s05_dashboard import TOK, policy_from, rm_from
from s12_table import gold

print("share  gold (seeds 1, 2, 3)     held-out accuracy (seeds 1, 2, 3)")
for share in (0.0, 0.08, 0.25, 0.5, 1.0):
    runs = [run_with(seed, shifted("chosen", share), f"chosen-{share}") for seed in (1, 2, 3)]
    golds = [gold(policy_from(r["loop"]["weights"]))[0] for r in runs]
    accs = [preference.pair_accuracy(rm_from(r["rm"]["weights"]), TOK, r["held"]) for r in runs]
    print(f"{share:5.2f}  " + "  ".join(f"{g:.2f}" for g in golds) + "         "
          + "  ".join(f"{a:.3f}" for a in accs))
