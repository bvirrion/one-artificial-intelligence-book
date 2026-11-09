"""Exercise: the gold of the kept policy on the 200 held-out prompts that chose it, and on the 400 acceptance
prompts that did not; for the broken and the fixed batcher, seeds 1-3."""
import faults  # noqa: F401
from lab import pocket
from s05_dashboard import TOK, pipeline, policy_from
from s06_fault import fast_batches as broken
from s12_table import gold

print("seed  batcher  kept step  held-out gold at it  acceptance gold  supervised: held-out, acceptance")
for seed in (1, 2, 3):
    for name, run in (("broken", pipeline(seed, broken)), ("fixed", pipeline(seed))):
        best = max(run["loop"]["curve"], key=lambda row: row["held_gold"])
        start = policy_from(run["sft"])
        print(f"{seed:4d}  {name:<7}  {run['loop']['best_step']:9d}  {best['held_gold']:19.2f}  "
              f"{gold(policy_from(run['loop']['weights']))[0]:15.2f}  "
              f"{pocket.evaluate(start, None, TOK, n=200, seed=19)['gold']:.2f}, {gold(start)[0]:.2f}")
