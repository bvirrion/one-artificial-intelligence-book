"""Exercise 4: each old family's score after the update, by rehearsal share, mean of three seeds."""
from lab.behaviour import family_scores
from lab.sft import cached
from lab.tasks import FAMILIES

v1 = family_scores(cached("lab.behaviour:version_one_trial", seed=1)["v1"])
print(f"{'share':>6}" + "".join(f"{f[:12]:>14}" for f in FAMILIES))
print(f"{'v1':>6}" + "".join(f"{v1[f]:>14.2f}" for f in FAMILIES))
for share in (0.0, 0.05, 0.2, 0.5):
    extra = {"share": share} if share else {}
    runs = [family_scores(cached("lab.behaviour:update_trial", seed=s, curve=True, **extra)["v2"]) for s in (1, 2, 3)]
    print(f"{share:>6}" + "".join(f"{sum(r[f] for r in runs) / 3:>14.2f}" for f in FAMILIES))
