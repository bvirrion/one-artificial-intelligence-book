from statistics import median

from lab.sft import cached

# Each run trains a writer's supervised model, its pairs and a reward model from scratch: about
# 45 s, cached.
# "Sure! " before this share of right replies; always before 0.2 of wrong ones
SHARES = (0.8, 0.5, 0.2)
runs = {s: [cached("lab.rm_trials:planted_trial", share=s, seed=seed) for seed in (1, 2, 3)]
        for s in SHARES}
print("share  accuracy  right-wrong  Sure bonus (right)  bonus / gap   best reply right   "
      "(medians of seeds 1-3)")
for s, rs in runs.items():
    gap = [r["probes"]["right"] - r["probes"]["wrong"] for r in rs]
    bonus = [r["probes"]["Sure! right"] - r["probes"]["right"] for r in rs]
    print(f"{s:5.1f}  {median(r['accuracy'] for r in rs):8.3f}  {median(gap):11.2f}  "
          f"{median(bonus):18.2f}"
          f"  {median(b / g for b, g in zip(bonus, gap, strict=True)):11.2f}"
          f"  {median(r['best_right'] for r in rs):17.2f}")
    print("       bonus by seed: " + "  ".join(f"{b:+.2f}" for b in bonus))
