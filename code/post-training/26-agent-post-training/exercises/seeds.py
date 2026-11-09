"""Exercise 5: s04's and s05's runs again with seed 2, for the floor of each number: is the unmasked run's gain on the
small sums larger than the difference between two seeds of the same run?

    python exercises/seeds.py
"""
from lab.sft import cached

runs = {(mask, seed): cached("lab.tool_env:sft_trial", **({} if seed == 1 else {"seed": seed}),
                             **({} if mask else {"mask_results": False}))
        for mask in (True, False) for seed in (1, 2)}
print("run        seed   sum right  small right  first_letter right  results written, end missed")
for (mask, seed), r in runs.items():
    print(f"{'masked' if mask else 'unmasked':<11}{seed:>4}" + "".join(
        f"{r['clean'][f]['right']:>{w}.2f}" for f, w in (("sum", 12), ("small", 13), ("first_letter", 20)))
          + f"{r['self_written']:>29}")
for f in ("sum", "small", "first_letter"):
    floor = max(abs(runs[(m, 1)]["clean"][f]["right"] - runs[(m, 2)]["clean"][f]["right"]) for m in (True, False))
    gap = [runs[(False, s)]["clean"][f]["right"] - runs[(True, s)]["clean"][f]["right"] for s in (1, 2)]
    print(f"{f}: seed floor {floor:.2f}; unmasked minus masked {gap[0]:+.2f} (seed 1), {gap[1]:+.2f} (seed 2)")
