from lab.behaviour import family_scores, flip_rate_between
from lab.sft import cached

runs = [cached("lab.behaviour:update_trial", seed=s, share=0.2, curve=True)
        for s in (1, 2, 3, 4, 5)]
v1 = family_scores(runs[0]["v1"])
v2 = [family_scores(r["v2"]) for r in runs]
flips = flip_rate_between(runs[0]["v1"], runs[0]["v2"])
print(f"{'family':<14}{'v1':>6}{'v2':>6}{'change':>8}{'flips':>7}   change, update seeds 1-5")
for f in v1:
    changes = sorted(s[f] - v1[f] for s in v2)
    print(f"{f:<14}{v1[f]:>6.2f}{v2[0][f]:>6.2f}{v2[0][f] - v1[f]:>+8.2f}{flips.get(f, float('nan')):>7.2f}"
          f"   {changes[0]:+.2f} to {changes[-1]:+.2f}")
