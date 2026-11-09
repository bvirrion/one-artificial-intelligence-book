from lab.behaviour import NEW_FAMILIES, family_scores, flip_rate_between
from lab.sft import cached
from lab.tasks import FAMILIES

# each version adds a family, with 20 % rehearsal
run = cached("lab.behaviour:chain_trial", seed=1)
print(f"{'version':<8}{'old six':>8}" + "".join(f"{f[:11]:>13}" for f in NEW_FAMILIES)
      + f"{'changed since previous':>24}{'old changed since v1':>22}")
for i in range(1, 6):
    t = run[f"v{i}"]
    sc = family_scores(t)
    prev = flip_rate_between(run[f"v{i - 1}"], t, by=None)["all"] if i > 1 else float("nan")
    first = flip_rate_between(run["v1"], t, by=None, families=FAMILIES)["all"]
    print(f"v{i:<7}{sc['old']:>8.2f}" + "".join(f"{sc[f]:>13.2f}" for f in NEW_FAMILIES)
          + f"{prev:>24.2f}{first:>22.2f}")
