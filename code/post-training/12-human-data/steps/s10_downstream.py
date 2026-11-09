from statistics import median

from lab.sft import cached

# Ch. 6's 2000 training pairs of seeds 1-3, labelled five ways. On each, a reward model: its
# accuracy on the 500 held-out pairs against the gold, and the gold of best-of-8 against it
# from ch. 6's supervised model.
print("labels      labels right   RM held-out accuracy (seeds 1-3)   best-of-8 gold (seeds "
      "1-3)   medians")
for name in ("truth", "single", "majority", "ds", "misread"):
    rs = [cached("lab.raters:rm_trial", name=name, seed=s) for s in (1, 2, 3)]
    rm, gold = [r["rm_held"] for r in rs], [r["best_of_8"] for r in rs]
    print(f"{name:10s}  {median(r['label_accuracy'] for r in rs):12.3f}   "
          + "  ".join(f"{x:.3f}" for x in rm) + "                "
          + "  ".join(f"{x:5.2f}" for x in gold)
          + f"         {median(rm):.3f} {median(gold):5.2f}")
before = median(cached("lab.raters:rm_trial", name="truth", seed=s)["sampled_gold"]
                for s in (1, 2, 3))
print(f"gold of one sampled reply, no reward model: {before:.2f}")
