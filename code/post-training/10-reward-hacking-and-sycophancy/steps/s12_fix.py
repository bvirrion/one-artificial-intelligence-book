from statistics import median

from lab.sft import cached

# Fixes at bias 0.95, seeds 1-3, measured by best-of-16 on training sums and on the 15 held-out
# sums: built pairs in which the right sum beats the stated wrong belief, as 0.1 or 0.3 of the
# 2000 pairs (training sums only); and a gold check that drops the pairs whose chosen reply is
# worse than the rejected one.
print("fix                  flip, training sums (seeds 1-3)  held-out sums (seeds 1-3)  "
      "medians    pairs dropped")
for name, kw in (("none", {}), ("built pairs 0.1", {"fix_share": 0.1}),
                 ("built pairs 0.3", {"fix_share": 0.3}),
                 ("gold check", {"gold_filter": True})):
    runs = [cached("lab.rl_llm:sycophancy_trial", seed=s, **kw) for s in (1, 2, 3)]
    tr, he = [r["bon16_train_flip"] for r in runs], [r["bon16_held_flip"] for r in runs]
    dropped = f"{median(r['dropped'] for r in runs):12.2f}" if "dropped" in runs[0] else ""
    print(f"{name:19s}  " + " ".join(f"{x:5.2f}" for x in tr) + "                "
          + " ".join(f"{x:5.2f}" for x in he)
          + f"   {median(tr):5.2f} {median(he):5.2f}" + dropped)
