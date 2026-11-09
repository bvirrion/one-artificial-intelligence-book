from lab.fault_bench import FAULTS, LOOP_STEPS, N_PAIRS, RM_STEPS, SFT_STEPS
from lab.sft import cached

print(f"the recipe: {SFT_STEPS} supervised steps, {N_PAIRS} rated pairs, {RM_STEPS} "
      "reward-model steps, "
      f"{LOOP_STEPS} loop steps")
for name, (kind, what) in FAULTS.items():
    print(f"  {name:<9}{kind:<11}{what}")
table = cached("lab.fault_bench:probe_table", seed=1)  # every run of the bench, trained once
d = table["healthy"]["dashboard"]
print(f"healthy, seed 1: served score {d['score']:.3f}, trained from scratch in "
      f"{d['seconds']:.0f} s")
